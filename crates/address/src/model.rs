//! A shared character n-gram encoder for typed queries and full BAN labels.
use crate::{corpus::fingerprint, normalize_query};
use burn::{
    nn::{Linear, LinearConfig},
    prelude::*,
    store::{BurnpackStore, ModuleSnapshot, burn_pack::Reader},
    tensor::TensorData,
};
use std::{collections::BTreeSet, error::Error, fs, path::Path};

pub const DIM: usize = 48;
const TEXT_BUCKETS: usize = 512;
const POSTCODE_START: usize = TEXT_BUCKETS + 128;
const POSTCODE_DIGITS: usize = 5;
const POSTCODE_POSITIONS: usize = POSTCODE_DIGITS * 10;
const FEATURES: usize = POSTCODE_START + POSTCODE_POSITIONS + 128;
const ARCH: &str = "ban-char-ngram-encoder-v2";

pub struct Vocabulary {
    characters: Vec<char>,
}

impl Vocabulary {
    pub fn new(chars: BTreeSet<char>) -> Self {
        Self {
            characters: chars.into_iter().collect(),
        }
    }

    /// Count ordered character windows, with separate features for a leading
    /// house number and a complete postcode.
    pub fn features(&self, text: &str) -> Vec<f32> {
        let text = normalize_query(text);
        let token = |ch| {
            self.characters
                .binary_search(&ch)
                .map_or(1, |i| i as u32 + 2)
        };
        let chars: Vec<_> = std::iter::once(0)
            .chain(text.chars().map(token))
            .chain([0])
            .collect();
        let mut features = vec![0.0; FEATURES];
        for length in 2..=4 {
            for gram in chars.windows(length) {
                add_gram(&mut features[..TEXT_BUCKETS], gram, 1.0);
            }
        }
        normalize(&mut features[..TEXT_BUCKETS]);
        if let Some(number) = text
            .split_whitespace()
            .next()
            .filter(|s| s.bytes().all(|b| b.is_ascii_digit()) && s.len() < 5)
        {
            let digits: Vec<_> = std::iter::once(0)
                .chain(number.chars().map(token))
                .chain([0])
                .collect();
            let buckets = &mut features[TEXT_BUCKETS..POSTCODE_START];
            add_gram(buckets, &digits, 2.0);
            for gram in digits.windows(2) {
                add_gram(buckets, gram, 1.0);
            }
            normalize(buckets);
        }
        let mut postcodes = text.split_whitespace().filter(|word| {
            word.len() == POSTCODE_DIGITS && word.bytes().all(|b| b.is_ascii_digit())
        });
        if let Some(postcode) = postcodes.next()
            && postcodes.next().is_none()
        {
            let block = &mut features[POSTCODE_START..];
            let (positions, whole_code) = block.split_at_mut(POSTCODE_POSITIONS);
            let digits: Vec<_> = postcode.bytes().map(|b| u32::from(b - b'0')).collect();
            for (position, &digit) in digits.iter().enumerate() {
                positions[position * 10 + digit as usize] = 1.0;
            }
            // Positional features distinguish codes even if the whole-code hash collides.
            add_gram(whole_code, &digits, 2.0);
            normalize(block);
        }
        features
    }
}

fn add_gram(buckets: &mut [f32], gram: &[u32], weight: f32) {
    let hash = gram
        .iter()
        .fold(2166136261u32, |h, &id| (h ^ id).wrapping_mul(16777619));
    let index = hash as usize % buckets.len();
    buckets[index] += if hash & 0x80000000 == 0 {
        weight
    } else {
        -weight
    };
}

fn normalize(values: &mut [f32]) {
    let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for value in values {
        *value /= norm;
    }
}

#[derive(Module, Debug)]
pub struct Encoder {
    projection: Linear,
}

impl Encoder {
    pub fn new(device: &Device) -> Self {
        Self {
            projection: LinearConfig::new(FEATURES, DIM)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn batch(rows: &[Vec<f32>], device: &Device) -> Tensor<2> {
        Tensor::from_data(
            TensorData::new(rows.concat(), [rows.len(), FEATURES]),
            device,
        )
    }

    pub fn forward(&self, features: Tensor<2>) -> Tensor<2> {
        let projected = self.projection.forward(features);
        let norm = projected
            .clone()
            .square()
            .sum_dim(1)
            .clamp_min(1e-12)
            .sqrt();
        projected / norm
    }

    pub fn save(&self, path: &Path, vocab: &Vocabulary) -> Result<(), Box<dyn Error>> {
        let dir = path.parent().ok_or("missing cache directory")?;
        fs::create_dir_all(dir)?;
        let tmp = tempfile::NamedTempFile::new_in(dir)?;
        let mut store = BurnpackStore::from_file(tmp.path())
            .auto_extension(false)
            .overwrite(true)
            .metadata("architecture", ARCH)
            .metadata("characters", vocab.characters.iter().collect::<String>());
        self.save_into(&mut store)?;
        tmp.persist(path)?;
        Ok(())
    }
}

pub struct Checkpoint {
    pub encoder: Encoder,
    pub vocab: Vocabulary,
    pub fingerprint: String,
    device: Device,
}

impl Checkpoint {
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = fs::read(path).map_err(|e| {
            format!(
                "cannot read {} ({e}). Run just train-address first",
                path.display()
            )
        })?;
        let fingerprint = fingerprint(&raw);
        let bytes = burn::tensor::Bytes::from_bytes_vec(raw);
        let reader = Reader::from_bytes(bytes.clone())?;
        let metadata = reader.metadata();
        if metadata.get("architecture").map(String::as_str) != Some(ARCH) {
            return Err("incompatible checkpoint. Run just train-address again".into());
        }
        let vocab = Vocabulary {
            characters: metadata
                .get("characters")
                .ok_or("missing vocabulary")?
                .chars()
                .collect(),
        };
        let device = Device::flex();
        let mut encoder = Encoder::new(&device);
        encoder.load_from(&mut BurnpackStore::from_bytes(Some(bytes)))?;
        Ok(Self {
            encoder: encoder.valid(),
            vocab,
            fingerprint,
            device,
        })
    }

    pub fn encode(&self, texts: &[String]) -> Vec<Vec<f32>> {
        let features = texts
            .iter()
            .map(|s| self.vocab.features(s))
            .collect::<Vec<_>>();
        let data = self
            .encoder
            .forward(Encoder::batch(&features, &self.device))
            .into_data();
        data.as_slice::<f32>()
            .unwrap()
            .chunks_exact(DIM)
            .map(<[f32]>::to_vec)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postcode_signal_matches_across_label_and_query_positions() {
        let vocab = Vocabulary::new("0123456789".chars().collect());
        let postcode = |text| vocab.features(text)[POSTCODE_START..].to_vec();
        for (query, label, competitor) in [
            (
                "28410 7 rue des frenes",
                "7 Rue des Frenes 28410 Goussainville",
                "7 Rue des Frenes 28210 Nogent-le-Roi",
            ),
            (
                "28330 2 bis rue jean moulin",
                "2 bis Rue Jean Moulin 28330 La Bazoche-Gouet",
                "2 bis Rue Jean Moulin 28160 Yèvres",
            ),
        ] {
            assert!(postcode(query).iter().any(|&value| value != 0.0));
            assert_eq!(postcode(query), postcode(label));
            assert_ne!(postcode(query), postcode(competitor));
        }
        for query in ["7 rue des frenes", "2841 7 rue des frenes", "28410 28210"] {
            assert!(postcode(query).iter().all(|&value| value == 0.0));
        }
    }
}
