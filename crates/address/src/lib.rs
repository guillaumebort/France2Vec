//! French address data.

use std::{
    error::Error,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use flate2::read::MultiGzDecoder;
use serde::Deserialize;

pub mod corpus;
pub mod fit;
pub mod model;
pub mod retrieval;
mod street_dates;
mod training;

pub use training::{
    QUERY_FORMS, TrainingExample, evaluation_typo, evaluation_word_omission, training_dataset,
    training_examples,
};

/// Format a typed query the same way during training and inference.
pub fn normalize_query(query: &str) -> String {
    query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub const SNAPSHOT: &str = "2026-11-18";
const FIXTURE_DEPARTEMENT: &str = "101";

pub fn model_cache_path(departement: &str) -> Result<PathBuf, Box<dyn Error>> {
    france2vec_cache::cache_path(
        &Path::new("models/address")
            .join(SNAPSHOT)
            .join(format!("{departement}.encoder.bpk")),
    )
}

pub fn departement_code(value: &str) -> Result<String, String> {
    if value.eq_ignore_ascii_case("all") {
        return Ok("all".to_owned());
    }
    let code = value.to_ascii_uppercase();
    if matches!(
        code.as_str(),
        "2A" | "2B" | "971" | "972" | "973" | "974" | "976" | FIXTURE_DEPARTEMENT
    ) {
        return Ok(code);
    }
    if value.len() <= 2
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(n @ (1..=19 | 21..=95)) = value.parse::<u8>()
    {
        return Ok(format!("{n:02}"));
    }
    Err(format!(
        "invalid département {value:?} (examples: 01, 48, 2A, 974, or fixture 101)"
    ))
}

pub fn area_csv(code: &str) -> Result<Box<dyn Read>, Box<dyn Error>> {
    if code == FIXTURE_DEPARTEMENT {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/adresses-101.csv");
        println!("Using the local BAN fixture from {}", path.display());
        return Ok(Box::new(File::open(path)?));
    }
    let directory = Path::new("ban").join(SNAPSHOT);
    let filename = format!("adresses-{code}.csv");
    let plain = france2vec_cache::cache_path(&directory.join(&filename))?;
    if plain.is_file() {
        println!("Using cached {}", plain.display());
        return Ok(Box::new(File::open(plain)?));
    }

    let archive = format!("{filename}.gz");
    let url = format!("https://adresse.data.gouv.fr/data/ban/adresses/{SNAPSHOT}/csv/{archive}");
    let path = france2vec_cache::fetch(&url, &directory.join(archive))?;
    Ok(Box::new(MultiGzDecoder::new(File::open(path)?)))
}

/// The BAN columns used to write a single training example.
#[derive(Clone, Debug, Deserialize)]
pub struct Address {
    numero: String,
    rep: String,
    nom_voie: String,
    code_postal: String,
    nom_commune: String,
}

/// Stream the records of a compressed national BAN CSV in archive order.
pub fn ban_addresses(archive: impl Read) -> impl Iterator<Item = csv::Result<Address>> {
    ban_csv_addresses(MultiGzDecoder::new(archive))
}

/// Read the same BAN columns from an uncompressed CSV.
pub fn ban_csv_addresses(csv: impl Read) -> impl Iterator<Item = csv::Result<Address>> {
    csv::ReaderBuilder::new()
        .delimiter(b';')
        .from_reader(csv)
        .into_deserialize()
}

impl Address {
    /// Build an address from the same fields used in the BAN CSV.
    pub fn new(
        numero: String,
        rep: String,
        nom_voie: String,
        code_postal: String,
        nom_commune: String,
    ) -> Self {
        Self {
            numero,
            rep,
            nom_voie,
            code_postal,
            nom_commune,
        }
    }

    pub fn label(&self) -> String {
        join_fields(&self.fields())
    }

    /// Number, suffix, street, postcode and commune, in label order.
    pub fn fields(&self) -> [&str; 5] {
        [
            self.numero.as_str(),
            self.rep.as_str(),
            self.nom_voie.as_str(),
            self.code_postal.as_str(),
            self.nom_commune.as_str(),
        ]
        .map(str::trim)
    }
}

fn join_fields(fields: &[&str]) -> String {
    let mut label = String::new();
    for field in fields.iter().copied().filter(|field| !field.is_empty()) {
        if !label.is_empty() {
            label.push(' ');
        }
        label.push_str(field);
    }
    label
}
