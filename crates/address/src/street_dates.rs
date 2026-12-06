use std::sync::LazyLock;

use regex::Regex;

// A French calendar day has a small, closed vocabulary.
const DAYS: [&str; 31] = [
    "premier",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "dix",
    "onze",
    "douze",
    "treize",
    "quatorze",
    "quinze",
    "seize",
    "dix-sept",
    "dix-huit",
    "dix-neuf",
    "vingt",
    "vingt-et-un",
    "vingt-deux",
    "vingt-trois",
    "vingt-quatre",
    "vingt-cinq",
    "vingt-six",
    "vingt-sept",
    "vingt-huit",
    "vingt-neuf",
    "trente",
    "trente-et-un",
];

static DATE: LazyLock<Regex> = LazyLock::new(|| {
    let words = DAYS.join("|").replace('-', "[- ]");
    Regex::new(&format!(
        r"(?i)\b(?P<day>{words}|1er|[1-9]|[12][0-9]|3[01])[- ]+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\b"
    )).expect("valid French day-month pattern")
});

pub(super) fn alternate_spelling(street: &str) -> Option<String> {
    let day = DATE.captures(street)?.name("day")?;
    let word = day.as_str().to_lowercase().replace(' ', "-");
    let alternate = if let Some(index) = DAYS.iter().position(|&value| value == word) {
        if index == 0 {
            "1er".to_owned()
        } else {
            (index + 1).to_string()
        }
    } else {
        let number: usize = word
            .trim_end_matches("er")
            .parse()
            .expect("matched day number");
        DAYS[number - 1].to_owned()
    };
    let mut street = street.to_owned();
    street.replace_range(day.range(), &alternate);
    Some(street)
}
