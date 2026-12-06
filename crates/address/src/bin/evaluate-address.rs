use clap::{
    Parser,
    builder::styling::{AnsiColor, Style},
};
use france2vec_address::{
    Address,
    corpus::Corpus,
    evaluation_typo, evaluation_word_omission, normalize_query,
    retrieval::{Hit, Search},
};
use std::{
    collections::{BTreeSet, HashMap},
    error::Error,
    io::{self, Write},
};

const INPUTS: usize = 20;
const TOP: usize = 5;

/// Show where the intended BAN address ranks for 20 reproducible test inputs.
#[derive(Parser)]
struct Cli {
    #[arg(long, default_value="all", value_parser=france2vec_address::departement_code)]
    departement: String,
}

fn inputs(row: &Address) -> [Option<String>; 5] {
    let [number, suffix, street, postcode, town] = row.fields();
    let partial: String = street
        .chars()
        .take(street.chars().count().saturating_sub(2).max(1))
        .collect();
    [
        Some(normalize_query(&format!(
            "{number} {suffix} {partial} {town}"
        ))),
        evaluation_typo(row),
        Some(normalize_query(&format!(
            "{postcode} {number} {suffix} {street}"
        ))),
        Some(normalize_query(&format!("{number} {suffix} {street}"))),
        evaluation_word_omission(row),
    ]
}

fn evaluation_street_names(corpus: &Corpus) -> BTreeSet<String> {
    // Preserve the original benchmark sample for comparing checkpoints.
    let distinct: BTreeSet<_> = corpus
        .addresses
        .iter()
        .map(|r| normalize_query(r.fields()[2]))
        .collect();
    let mut names: Vec<_> = distinct.into_iter().collect();
    fastrand::Rng::with_seed(42).shuffle(&mut names);
    let count = ((names.len() + 2) / 5).max(1);
    names.into_iter().take(count).collect()
}

fn cases(corpus: &Corpus) -> Vec<(String, String)> {
    let names = evaluation_street_names(corpus);
    // Drop any test spelling that these variants produce for multiple addresses.
    let mut owners = HashMap::new();
    for (index, row) in corpus.addresses.iter().enumerate() {
        for input in inputs(row).into_iter().flatten() {
            owners
                .entry(input)
                .and_modify(|owner| {
                    if *owner != Some(index) {
                        *owner = None;
                    }
                })
                .or_insert(Some(index));
        }
    }

    let mut rows: Vec<_> = corpus
        .addresses
        .iter()
        .enumerate()
        .filter(|(_, r)| names.contains(&normalize_query(r.fields()[2])))
        .collect();
    fastrand::Rng::with_seed(57).shuffle(&mut rows);
    let mut cases = Vec::new();
    for (index, row) in rows {
        let mut variants = inputs(row);
        let start = cases.len() % variants.len();
        variants.rotate_left(start);
        if let Some(input) = variants
            .into_iter()
            .flatten()
            .find(|q| !q.is_empty() && owners.get(q) == Some(&Some(index)))
        {
            cases.push((input, row.label()));
            if cases.len() == INPUTS {
                break;
            }
        }
    }
    cases
}

fn points(rank: Option<usize>) -> usize {
    rank.map_or(0, |rank| TOP - rank + 1)
}

const HEADING: Style = AnsiColor::Cyan.on_default().bold();
const CORRECT: Style = AnsiColor::Green.on_default().bold();
const MISS: Style = AnsiColor::Red.on_default().bold();

fn show_case(
    out: &mut impl Write,
    index: usize,
    count: usize,
    query: &str,
    expected: &str,
    hits: &[Hit],
) -> io::Result<Option<usize>> {
    let rank = hits
        .iter()
        .position(|hit| hit.label == expected)
        .map(|p| p + 1);
    writeln!(
        out,
        "\n{HEADING}{index:02}/{count}  {query:?}{HEADING:#}   {}/{TOP} pts",
        points(rank)
    )?;
    writeln!(out, "     Rank   Cosine  Address")?;
    for (i, hit) in hits.iter().enumerate() {
        let place = i + 1;
        let (style, mark) = if Some(place) == rank {
            (CORRECT, "✓")
        } else {
            (Style::new(), " ")
        };
        writeln!(
            out,
            "  {style}{mark}  {place:>4}  {:>7.4}  {}{style:#}",
            hit.score, hit.label
        )?;
    }
    if rank.is_none() {
        writeln!(out, "  {MISS}✗ Miss{MISS:#}  Expected: {expected}")?;
    }
    Ok(rank)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    let corpus = Corpus::load(&cli.departement)?;
    let search = Search::open_for_corpus(&cli.departement, &corpus).await?;
    let cases = cases(&corpus);
    if cases.is_empty() {
        return Err("no sampled addresses with a distinct test input".into());
    }
    let mut out = anstream::stdout();
    let count = cases.len();
    writeln!(
        out,
        "{HEADING}Address evaluation{HEADING:#}  ·  {count} inputs"
    )?;
    writeln!(
        out,
        "✓ marks the expected address. First earns 5 points, fifth earns 1, a miss earns 0."
    )?;
    let (mut first, mut found, mut total) = (0, 0, 0);
    for (i, (query, expected)) in cases.iter().enumerate() {
        let hits = search.query(query, TOP).await?;
        let rank = show_case(&mut out, i + 1, count, query, expected, &hits)?;
        total += points(rank);
        found += usize::from(rank.is_some());
        first += usize::from(rank == Some(1));
    }
    writeln!(
        out,
        "\n{HEADING}Score {total}/{}{HEADING:#}  ·  first {first}/{count}  ·  in top five {found}/{count}",
        count * TOP
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    #[test]
    fn points_decrease_with_rank() {
        assert_eq!(
            [Some(1), Some(2), Some(3), Some(4), Some(5), None].map(points),
            [5, 4, 3, 2, 1, 0]
        );
    }

    #[test]
    fn report_marks_the_matching_row_and_names_a_missing_answer() {
        let hits = vec![
            Hit {
                label: "Rue A".into(),
                score: 0.9,
            },
            Hit {
                label: "Rue B".into(),
                score: 0.8,
            },
        ];
        for (expected, rank) in [("Rue B", Some(2)), ("Rue C", None)] {
            let mut out = Vec::new();
            assert_eq!(
                show_case(&mut out, 1, 1, "rue", expected, &hits).unwrap(),
                rank
            );
            let report = String::from_utf8(out).unwrap();
            assert!(report.contains("0.9000  Rue A"));
            assert!(report.contains("0.8000  Rue B"));
            if rank.is_some() {
                assert!(
                    report
                        .lines()
                        .any(|line| line.contains('✓') && line.contains("Rue B"))
                );
                assert!(report.contains("4/5 pts"));
            } else {
                assert!(report.contains("Expected: Rue C"));
                assert!(report.contains("0/5 pts"));
                assert!(!report.contains('✓'));
            }
        }
    }

    #[test]
    fn fixture_gives_twenty_reproducible_distinct_evaluation_cases() {
        let corpus = Corpus::load("101").unwrap();
        let names = evaluation_street_names(&corpus);
        let sample = cases(&corpus);
        let sampled_labels: HashSet<_> = corpus
            .addresses
            .iter()
            .filter(|a| names.contains(&normalize_query(a.fields()[2])))
            .map(Address::label)
            .collect();
        assert_eq!(sample, cases(&corpus));
        assert_eq!(sample.len(), 20);
        assert_eq!(
            sample.iter().map(|(q, _)| q).collect::<HashSet<_>>().len(),
            20
        );
        assert_eq!(
            sample.iter().map(|(_, a)| a).collect::<HashSet<_>>().len(),
            20
        );
        assert!(sample.iter().all(|(_, a)| sampled_labels.contains(a)));
    }

    #[test]
    fn evaluation_can_include_missing_words_in_the_same_score() {
        let corpus = Corpus {
            addresses: (1..=30)
                .map(|number| {
                    Address::new(
                        number.to_string(),
                        String::new(),
                        "Impasse Charles Peguy".into(),
                        "28600".into(),
                        "Luisant".into(),
                    )
                })
                .collect(),
            fingerprint: String::new(),
        };
        let sample = cases(&corpus);
        assert_eq!(sample.len(), INPUTS);
        assert_eq!(
            sample
                .iter()
                .filter(|(query, label)| {
                    query.ends_with(" impasse peguy luisant")
                        && label.ends_with(" Impasse Charles Peguy 28600 Luisant")
                })
                .count(),
            4
        );
    }
}
