use std::{io::Write, process::Command};

use flate2::{Compression, write::GzEncoder};
use france2vec_address::{Address, QUERY_FORMS, training_dataset, training_examples};

const TOULOUSE: &str = "17 Rue du Quatorze Juillet 31100 Toulouse";

fn toulouse_address() -> Address {
    Address::new(
        "17".into(),
        "".into(),
        "Rue du Quatorze Juillet".into(),
        "31100".into(),
        "Toulouse".into(),
    )
}

fn gzip(csv: &str) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(csv.as_bytes()).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn can_combine_omissions_numeric_dates_and_shortening() {
    let address = toulouse_address();
    // Seed 42 produces both compositions over several blocks of draws.
    let examples: Vec<_> = training_examples(&address, 42, QUERY_FORMS * 188).collect();
    for query in ["17 14 juill", "toul 17 14 juill"] {
        assert!(
            examples
                .iter()
                .any(|pair| pair.input == query && pair.target == TOULOUSE)
        );
    }
}

#[test]
fn samples_repeat_with_the_seed_and_follow_the_requested_count() {
    let address = toulouse_address();
    let first: Vec<_> = training_examples(&address, 42, QUERY_FORMS * 2).collect();
    assert_eq!(first.len(), QUERY_FORMS * 2);
    assert_eq!(
        first,
        training_examples(&address, 42, QUERY_FORMS * 2).collect::<Vec<_>>()
    );
    assert_ne!(
        first,
        training_examples(&address, 43, QUERY_FORMS * 2).collect::<Vec<_>>()
    );
    assert_eq!(training_examples(&address, 42, 1).next().unwrap(), first[0]);
    let (blocks, _) = first.as_chunks::<QUERY_FORMS>();
    for (index, block) in blocks.iter().enumerate() {
        assert_eq!(
            block
                .iter()
                .filter(|pair| pair.input == TOULOUSE.to_lowercase())
                .count(),
            usize::from(index % 2 == 0)
        );
    }
}

#[test]
fn preview_matches_the_same_address_in_the_ban_stream() {
    let archive = gzip(
        "numero;rep;nom_voie;code_postal;nom_commune\n\
         17;;Rue du Quatorze Juillet;31100;Toulouse\n\
         3;bis;Allée de l’Église;01640;L’Abergement-de-Varey\n",
    );
    let examples = training_dataset(archive.as_slice(), 42, QUERY_FORMS)
        .collect::<csv::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(examples.len(), QUERY_FORMS * 2);
    let target = "3 bis Allée de l’Église 01640 L’Abergement-de-Varey";
    let expected: String = examples[QUERY_FORMS..]
        .iter()
        .map(|pair| {
            assert_eq!(pair.target, target);
            format!("{:?} → {}\n", pair.input, pair.target)
        })
        .collect();

    let preview = Command::new(env!("CARGO_BIN_EXE_sample-address-queries"))
        .args([
            "--numero",
            "3",
            "--rep",
            "bis",
            "--nom-voie",
            "Allée de l’Église",
            "--code-postal",
            "01640",
            "--nom-commune",
            "L’Abergement-de-Varey",
        ])
        .output()
        .unwrap();
    assert!(
        preview.status.success(),
        "{}",
        String::from_utf8_lossy(&preview.stderr)
    );
    assert_eq!(String::from_utf8(preview.stdout).unwrap(), expected);
}

#[test]
fn a_shared_query_keeps_both_ban_targets_and_csv_errors_are_reported() {
    let archive = gzip(
        "numero;rep;nom_voie;code_postal;nom_commune\n\
         30;;Chemin de la Source;04700;Oraison\n\
         malformed;row\n\
         30;;Chemin de la Source;01260;Valromey-sur-Séran\n",
    );
    let mut stream = training_dataset(archive.as_slice(), 42, 32);
    let oraison = stream
        .by_ref()
        .take(32)
        .collect::<csv::Result<Vec<_>>>()
        .unwrap();
    assert!(stream.next().unwrap().is_err());
    let valromey = stream.collect::<csv::Result<Vec<_>>>().unwrap();
    assert!(oraison.iter().any(
        |pair| pair.input == "30 chem" && pair.target == "30 Chemin de la Source 04700 Oraison"
    ));
    assert!(valromey.iter().any(|pair| pair.input == "30 chem"
        && pair.target == "30 Chemin de la Source 01260 Valromey-sur-Séran"));
}

#[test]
fn full_query_normalizes_case_and_spacing_and_preserves_the_target() {
    let address = Address::new(
        "9".into(),
        "".into(),
        "Allée  de l’Étoile".into(),
        "10100".into(),
        "VAL-DES-SONGES".into(),
    );
    let clean = "9 allée de l’étoile 10100 val-des-songes";
    assert_eq!(
        france2vec_address::normalize_query("  9\tALLÉE de l’Étoile  10100 Val-des-Songes "),
        clean
    );
    assert!(
        training_examples(&address, 42, QUERY_FORMS).any(|pair| pair.input == clean
            && pair.target == "9 Allée  de l’Étoile 10100 VAL-DES-SONGES")
    );
}

#[test]
fn full_street_deletion_reserves_the_evaluation_spelling() {
    let address = Address::new(
        "3".into(),
        "bis".into(),
        "Ébb".into(),
        "01000".into(),
        "L’Île".into(),
    );
    assert_eq!(
        france2vec_address::evaluation_typo(&address).as_deref(),
        Some("3 bis éb 01000 l’île")
    );
    for seed in 0..16 {
        let example = training_examples(&address, seed, QUERY_FORMS)
            .nth(QUERY_FORMS - 2)
            .unwrap();
        assert_eq!(example.input, "3 bis bb 01000 l’île");
        assert_eq!(example.target, address.label());
    }
    for street in ["", "42", "É", "AAA"] {
        let address = Address::new(
            "1".into(),
            "".into(),
            street.into(),
            "10100".into(),
            "Brumelune".into(),
        );
        let example = training_examples(&address, 42, QUERY_FORMS)
            .nth(QUERY_FORMS - 2)
            .unwrap();
        assert_eq!(example.input, address.label().to_lowercase());
    }
}

#[test]
fn postcode_prefix_keeps_the_digit_that_distinguishes_two_communes() {
    for (postcode, town, prefix) in [
        ("10100", "Brumelune", "1010"),
        ("10110", "Val-des-Songes", "1011"),
        ("01000", "Bourg-en-Bresse", "0100"),
    ] {
        let address = Address::new(
            "9".into(),
            "".into(),
            "Rue du Vent".into(),
            postcode.into(),
            town.into(),
        );
        let inputs: std::collections::BTreeSet<_> =
            training_examples(&address, 42, QUERY_FORMS * 4)
                .filter(|pair| pair.target == address.label())
                .map(|pair| pair.input)
                .collect();
        for expected in [
            format!("9 rue du vent {prefix}"),
            format!("{prefix} 9 rue du vent"),
            format!("9 r du vent {prefix}"),
        ] {
            assert!(inputs.contains(&expected), "missing {expected}");
        }
    }
}

#[test]
fn word_omission_keeps_the_number_street_type_and_commune() {
    let address = Address::new(
        "1".into(),
        "".into(),
        "Impasse Charles Peguy".into(),
        "28600".into(),
        "Luisant".into(),
    );
    let examples: Vec<_> = training_examples(&address, 42, QUERY_FORMS * 2).collect();
    for (block, query) in ["1 impasse peguy luisant", "1 impasse charles luisant"]
        .into_iter()
        .enumerate()
    {
        let example = &examples[(block + 1) * QUERY_FORMS - 1];
        assert_eq!(example.input, query);
        assert_eq!(example.target, address.label());
    }
}
