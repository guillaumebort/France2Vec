use std::{borrow::Borrow, io::Read, iter};

use fastrand::Rng;
use icu_normalizer::{DecomposingNormalizer, properties::CanonicalCombiningClassMap};

use crate::{Address, ban_addresses, join_fields, normalize_query, street_dates};

/// One simulated query paired with the full address it refers to.
#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TrainingExample {
    pub input: String,
    pub target: String,
}

/// Eight shuffled query forms followed by a letter deletion and a word omission.
pub const QUERY_FORMS: usize = 10;

/// Sample reproducible queries for an address.
pub fn training_examples(
    address: &Address,
    seed: u64,
    count: usize,
) -> impl Iterator<Item = TrainingExample> + '_ {
    sample(address, seed, count).map(|(pair, _)| pair)
}

/// Read a compressed BAN CSV and yield its training pairs in address order.
pub fn training_dataset(
    archive: impl Read,
    seed: u64,
    count: usize,
) -> impl Iterator<Item = csv::Result<TrainingExample>> {
    let mut addresses = ban_addresses(archive);
    let mut examples = None;
    iter::from_fn(move || {
        if count == 0 {
            return None;
        }
        loop {
            if let Some((example, _)) = examples.as_mut().and_then(Iterator::next) {
                return Some(Ok(example));
            }
            match addresses.next()? {
                Ok(address) => examples = Some(sample(address, seed, count)),
                Err(error) => return Some(Err(error)),
            }
        }
    })
}

#[derive(Clone, Copy)]
pub(crate) enum QueryForm {
    Full,
    Prefix,
    Street,
    NumberStreet,
    CommuneLast,
    PostcodeLast,
    CommuneFirst,
    PostcodeFirst,
}

pub(crate) fn sample(
    address: impl Borrow<Address>,
    seed: u64,
    count: usize,
) -> impl Iterator<Item = (TrainingExample, QueryForm)> {
    let target = address.borrow().label();
    let mut rng = Rng::with_seed(address_seed(address.borrow(), seed));
    let mut deletion_rng = rng.clone();
    let mut forms = [
        QueryForm::Full,
        QueryForm::Prefix,
        QueryForm::Street,
        QueryForm::NumberStreet,
        QueryForm::CommuneLast,
        QueryForm::PostcodeLast,
        QueryForm::CommuneFirst,
        QueryForm::PostcodeFirst,
    ];
    (0..count).map(move |index| {
        let slot = index % QUERY_FORMS;
        let block = index / QUERY_FORMS;
        let (input, form) = if slot == forms.len() {
            (
                street_deletion(address.borrow(), Some(&mut deletion_rng))
                    .unwrap_or_else(|| target.clone()),
                QueryForm::Full,
            )
        } else if slot == forms.len() + 1 {
            match street_word_omission(address.borrow(), block) {
                Some(input) => (input, QueryForm::CommuneLast),
                None => (target.clone(), QueryForm::Full),
            }
        } else {
            if slot == 0 {
                rng.shuffle(&mut forms);
            }
            let form = forms[slot];
            let input = match form {
                QueryForm::Full => {
                    postcode_practice(address.borrow(), block).unwrap_or_else(|| target.clone())
                }
                form => query(address.borrow(), &target, form, &mut rng),
            };
            (input, form)
        };
        (
            TrainingExample {
                input: normalize_query(&input),
                target: target.clone(),
            },
            form,
        )
    })
}

/// Make a number-and-commune evaluation query with a street-name word missing.
pub fn evaluation_word_omission(address: &Address) -> Option<String> {
    street_word_omission(address, 0).map(|input| normalize_query(&input))
}

fn street_word_omission(address: &Address, block: usize) -> Option<String> {
    let [number, suffix, street, _, commune] = address.fields();
    let mut words: Vec<_> = street.split_whitespace().collect();
    // Keep the street type and at least one substantive name word.
    street_abbreviation(words.first()?)?;
    let candidates: Vec<_> = words
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, word)| {
            word.chars().all(char::is_alphabetic)
                && !["de", "du", "des", "le", "la", "les", "d", "l"]
                    .iter()
                    .any(|article| word.eq_ignore_ascii_case(article))
        })
        .map(|(index, _)| index)
        .collect();
    if candidates.len() < 2 {
        return None;
    }
    words.remove(candidates[block % candidates.len()]);
    Some(join_fields(&[number, suffix, &words.join(" "), commune]))
}

/// Rotate repeated full-address examples through several ways of typing the same postcode clue.
fn postcode_practice(address: &Address, block: usize) -> Option<String> {
    let [number, suffix, street, postcode, _] = address.fields();
    let digits = postcode
        .strip_suffix(|c: char| c.is_ascii_digit())
        .filter(|s| !s.is_empty())?;
    match block % 4 {
        0 => None,
        1 => Some(join_fields(&[number, suffix, street, digits])),
        2 => Some(join_fields(&[digits, number, suffix, street])),
        _ => {
            let shorter = street
                .split_once(char::is_whitespace)
                .and_then(|(kind, name)| {
                    street_abbreviation(kind).map(|abbr| join_fields(&[abbr, name]))
                })
                .unwrap_or_else(|| street.to_owned());
            Some(join_fields(&[number, suffix, &shorter, digits]))
        }
    }
}

/// Reserve the deletion of the middle alphabetic character for evaluation.
pub fn evaluation_typo(address: &Address) -> Option<String> {
    street_deletion(address, None)
}

fn street_deletion(address: &Address, training_rng: Option<&mut Rng>) -> Option<String> {
    let [number, suffix, street, postcode, commune] = address.fields();
    let street = street.to_lowercase();
    let mut offsets: Vec<_> = street
        .char_indices()
        .filter(|(_, ch)| ch.is_alphabetic())
        .map(|(offset, _)| offset)
        .collect();
    let middle = offsets.len() / 2;
    let mut shortened = street.clone();
    shortened.remove(*offsets.get(middle)?);
    if let Some(rng) = training_rng {
        // Adjacent equal letters can give the same spelling at different offsets.
        let reserved = normalize_query(&shortened);
        offsets.swap_remove(middle);
        rng.shuffle(&mut offsets);
        shortened = offsets.into_iter().find_map(|offset| {
            let mut candidate = street.clone();
            candidate.remove(offset);
            (normalize_query(&candidate) != reserved).then_some(candidate)
        })?;
    }
    Some(normalize_query(&join_fields(&[
        number, suffix, &shortened, postcode, commune,
    ])))
}

fn address_seed(address: &Address, seed: u64) -> u64 {
    // FNV-1a over the run seed and fields. 0xff cannot occur in UTF-8.
    seed.to_le_bytes()
        .into_iter()
        .chain(
            address
                .fields()
                .into_iter()
                .flat_map(|field| field.bytes().chain([0xff])),
        )
        .fold(0xcbf29ce484222325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

fn query(address: &Address, target: &str, form: QueryForm, rng: &mut Rng) -> String {
    match form {
        QueryForm::Full => return target.to_owned(),
        QueryForm::Prefix => return prefix(target, 1, rng).to_owned(),
        _ => {}
    }

    let [number, suffix, street, postcode, commune] = address.fields();
    let street = vary_street(street, rng);
    let street = maybe_shorten(&street, rng);
    let input = match form {
        QueryForm::Street => street.to_owned(),
        QueryForm::NumberStreet => join_fields(&[number, suffix, street]),
        QueryForm::CommuneLast => {
            join_fields(&[number, suffix, street, maybe_shorten(commune, rng)])
        }
        QueryForm::PostcodeLast => join_fields(&[number, suffix, street, postcode]),
        QueryForm::CommuneFirst => {
            join_fields(&[maybe_shorten(commune, rng), number, suffix, street])
        }
        QueryForm::PostcodeFirst => join_fields(&[postcode, number, suffix, street]),
        QueryForm::Full | QueryForm::Prefix => unreachable!(),
    };

    // Keep the seeded raw-query variations reproducible before normalization.
    let input = if rng.u8(0..4) == 0 {
        input
    } else {
        input.to_lowercase()
    };
    let input = if rng.u8(0..4) == 0 && !input.is_ascii() {
        without_accents(&input)
    } else {
        input
    };
    if rng.u8(0..4) == 0 {
        with_typo(input, rng)
    } else {
        input
    }
}

fn vary_street(street: &str, rng: &mut Rng) -> String {
    let alternate = if rng.bool() {
        street_dates::alternate_spelling(street)
    } else {
        None
    };
    let street = alternate.as_deref().unwrap_or(street);
    let Some((kind, name)) = street.split_once(char::is_whitespace) else {
        return street.to_owned();
    };
    let Some(abbreviation) = street_abbreviation(kind) else {
        return street.to_owned();
    };
    let name = name.trim_start();
    match rng.u8(0..3) {
        0 => street.to_owned(),
        1 => join_fields(&[abbreviation, name]),
        _ => without_articles(name).to_owned(),
    }
}

fn street_abbreviation(kind: &str) -> Option<&'static str> {
    Some(match kind.to_lowercase().as_str() {
        "rue" => "r",
        "avenue" => "av",
        "boulevard" => "bd",
        "chemin" => "chem",
        "route" => "rte",
        "impasse" => "imp",
        "allée" | "allee" => "all",
        "place" => "pl",
        "passage" => "pass",
        _ => return None,
    })
}

fn without_articles(mut name: &str) -> &str {
    while let Some((word, rest)) = name.split_once(char::is_whitespace) {
        if !["de", "du", "des", "le", "la", "les"]
            .iter()
            .any(|article| word.eq_ignore_ascii_case(article))
        {
            break;
        }
        name = rest.trim_start();
    }
    if let Some((word, rest)) = name.split_once(['\'', '’'])
        && (word.eq_ignore_ascii_case("d") || word.eq_ignore_ascii_case("l"))
        && !rest.trim_start().is_empty()
    {
        return rest.trim_start();
    }
    name
}

fn maybe_shorten<'a>(text: &'a str, rng: &mut Rng) -> &'a str {
    if rng.bool() {
        prefix(text, 3, rng).trim_end()
    } else {
        text
    }
}

fn prefix<'a>(text: &'a str, min: usize, rng: &mut Rng) -> &'a str {
    let length = text.chars().count();
    if length <= min {
        return text;
    }
    let characters = rng.usize(min..length);
    let (end, _) = text.char_indices().nth(characters).unwrap();
    &text[..end]
}

pub(crate) fn without_accents(text: &str) -> String {
    let marks = CanonicalCombiningClassMap::new();
    DecomposingNormalizer::new_nfd()
        .normalize_iter(text.chars())
        .filter(|&ch| marks.get_u8(ch) == 0)
        .collect()
}

fn with_typo(input: String, rng: &mut Rng) -> String {
    let mut letters: Vec<_> = input.chars().collect();
    let swap = rng.bool();
    let neighbors: Vec<_> = letters
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| {
            (pair[0].is_alphabetic() && pair[1].is_alphabetic() && (!swap || pair[0] != pair[1]))
                .then_some(i)
        })
        .collect();
    let Some(i) = rng.choice(neighbors) else {
        return input;
    };
    if swap {
        letters.swap(i, i + 1);
    } else {
        letters.remove(i + usize::from(rng.bool()));
    }
    letters.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::{prefix, with_typo, without_accents};
    use fastrand::Rng;

    #[test]
    fn cuts_and_accent_removal_handle_french_text() {
        assert_eq!(prefix("Aér", 2, &mut Rng::with_seed(42)), "Aé");
        assert_eq!(without_accents("Allée de l’Église"), "Allee de l’Eglise");
    }

    #[test]
    fn typos_swap_or_delete_letters() {
        let typos: Vec<_> = (0..16)
            .map(|seed| with_typo("17 ju".to_owned(), &mut Rng::with_seed(seed)))
            .collect();
        assert!(
            typos
                .iter()
                .all(|typo| matches!(typo.as_str(), "17 uj" | "17 j" | "17 u"))
        );
        assert!(typos.iter().any(|typo| typo == "17 uj"));
        assert!(typos.iter().any(|typo| typo == "17 j" || typo == "17 u"));
    }
}
