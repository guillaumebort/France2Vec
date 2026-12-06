//! Train on bounded candidate sets containing neighboring house numbers.
use crate::{
    Address, QUERY_FORMS,
    corpus::Corpus,
    model::{Encoder, Vocabulary},
    normalize_query,
    training::{QueryForm, sample},
};
use burn::{
    optim::{AdamConfig, GradientsParams},
    prelude::*,
    tensor::{TensorData, activation::log_softmax},
};
use indicatif::{ProgressBar, ProgressStyle};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    num::NonZeroUsize,
    path::Path,
    time::{Duration, Instant},
};

struct Example {
    features: Vec<f32>,
    targets: Vec<f32>,
}

fn compatible(
    row: &Address,
    other: &Address,
    form: QueryForm,
    query: &str,
    other_label: &str,
) -> bool {
    let [number, suffix, street, postcode, town] = row.fields();
    let [n, s, st, pc, t] = other.fields();
    match form {
        QueryForm::Prefix => other_label.starts_with(query),
        _ if st != street => false,
        QueryForm::Street => true,
        QueryForm::NumberStreet => n == number && (suffix.is_empty() || suffix == s),
        QueryForm::CommuneFirst | QueryForm::CommuneLast => {
            n == number && (suffix.is_empty() || suffix == s) && t == town
        }
        QueryForm::PostcodeFirst | QueryForm::PostcodeLast => {
            n == number && (suffix.is_empty() || suffix == s) && pc == postcode
        }
        QueryForm::Full => {
            // The sampler can put a partial postcode at either end of the query.
            let prefix = query
                .split_whitespace()
                .find(|word| word.len() >= 4 && postcode.starts_with(word));
            n == number
                && s == suffix
                && prefix.is_none_or(|p| pc.starts_with(p))
                && (!query.contains(&normalize_query(town)) || town == t)
        }
    }
}

fn examples(rows: &[&Address], seed: u64) -> BTreeMap<String, BTreeSet<usize>> {
    let labels: Vec<_> = rows.iter().map(|r| normalize_query(&r.label())).collect();
    let mut groups: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for row in rows {
        for (pair, form) in sample(*row, seed, QUERY_FORMS) {
            let positives = groups.entry(pair.input.clone()).or_default();
            for (i, other) in rows.iter().enumerate() {
                if compatible(row, other, form, &pair.input, &labels[i]) {
                    positives.insert(i);
                }
            }
        }
    }
    groups
}

// Count completed addresses, including when a whole street or group finishes at once.
fn preparation_progress(stage: &'static str, total: usize) -> impl FnMut(usize) {
    let bar = ProgressBar::new(total as u64).with_style(
        ProgressStyle::with_template("{prefix} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {human_pos}/{human_len} addresses ({percent}%)")
            .expect("valid preparation progress template"),
    );
    bar.set_prefix(stage);
    let plain = bar.is_hidden();
    if plain {
        println!("{stage}: 0/{total} addresses");
    } else {
        bar.tick();
    }
    let mut completed = 0;
    let mut last_position = 0;
    let mut last_report = Instant::now();
    move |count| {
        completed += count;
        if completed - last_position < 1024 && completed != total {
            return;
        }
        last_position = completed;
        bar.set_position(completed as u64);
        if plain && (completed == total || last_report.elapsed() >= Duration::from_secs(5)) {
            println!("{stage}: {completed}/{total} addresses");
            last_report = Instant::now();
        }
        if completed == total {
            bar.finish_and_clear();
        }
    }
}

// Mix streets while keeping neighboring house numbers together as hard negatives.
fn candidate_pools<'a>(rows: &[&'a Address]) -> Vec<Vec<&'a Address>> {
    const POOL_SIZE: usize = 512;
    if rows.len() <= POOL_SIZE {
        return vec![rows.to_vec()];
    }
    let mut streets = BTreeMap::new();
    let mut grouped = preparation_progress("Grouping addresses by street", rows.len());
    for &row in rows {
        let [_, _, street, postcode, town] = row.fields();
        streets
            .entry((town, postcode, street))
            .or_insert_with(Vec::new)
            .push(row);
        grouped(1);
    }
    let mut groups = Vec::new();
    let mut sorted = preparation_progress("Sorting house numbers by street", rows.len());
    for street in streets.values_mut() {
        street.sort_by_key(|r| r.fields()[0].parse::<u32>().unwrap_or(u32::MAX));
        groups.extend(street.chunks(16));
        sorted(street.len());
    }
    let mut packed = preparation_progress("Building candidate pools", rows.len());
    fastrand::Rng::with_seed(42).shuffle(&mut groups);
    let mut pools = Vec::new();
    let mut pool = Vec::new();
    for group in groups {
        if pool.len() + group.len() > POOL_SIZE {
            pools.push(std::mem::take(&mut pool));
        }
        pool.extend_from_slice(group);
        packed(group.len());
    }
    if pool.len() == 1 {
        pool.push(pools.last_mut().unwrap().pop().unwrap());
    }
    pools.push(pool);
    pools
}

fn prepare_pool(
    rows: &[&Address],
    seed: u64,
    vocab: &Vocabulary,
    device: &Device,
) -> Result<(Tensor<2>, Vec<Example>), Box<dyn Error>> {
    let labels: Vec<_> = rows.iter().map(|r| r.label()).collect();
    let queries = examples(rows, seed);
    let features: Vec<_> = labels.iter().map(|s| vocab.features(s)).collect();
    let catalogue = Encoder::batch(&features, device);
    let mut data = Vec::new();
    for (query, targets) in queries {
        if targets.is_empty() {
            return Err(format!("missing positive for {query:?}").into());
        }
        let mut distribution = vec![0.0; rows.len()];
        let weight = 1.0 / targets.len() as f32;
        for i in targets {
            distribution[i] = weight;
        }
        data.push(Example {
            features: vocab.features(&query),
            targets: distribution,
        });
    }
    Ok((catalogue, data))
}

pub fn train(
    corpus: &Corpus,
    epochs: usize,
    batch_size: usize,
    samples_per_epoch: NonZeroUsize,
    path: &Path,
    device: Device,
) -> Result<(), Box<dyn Error>> {
    let rows: Vec<_> = corpus.addresses.iter().collect();
    if rows.len() < 2 {
        return Err("training requires at least two training addresses".into());
    }
    println!(
        "Preparing the training vocabulary and candidate pools for {} addresses…",
        rows.len()
    );
    // Query variations can introduce ASCII letters (e.g. "bd") and unaccented characters.
    let mut chars: BTreeSet<char> = (' '..='~').collect();
    let mut scanned = preparation_progress("Scanning address characters", rows.len());
    for &row in &rows {
        chars.extend(normalize_query(&row.label()).chars());
        scanned(1);
    }
    chars.extend(crate::training::without_accents(&chars.iter().collect::<String>()).chars());
    let vocab = Vocabulary::new(chars);
    let mut pools = candidate_pools(&rows);
    println!("Initializing the training backend…");
    device.seed(42);
    let mut encoder = Encoder::new(&device).train();
    let mut optim = AdamConfig::new().init();
    let mut rng = fastrand::Rng::with_seed(42);
    let budget = samples_per_epoch.get();
    let upper_bound = budget.min(rows.len().saturating_mul(QUERY_FORMS));
    println!("Training on up to {upper_bound} query groups per epoch.");
    for epoch in 1..=epochs {
        let query_seed = 42 + (epoch - 1) as u64;
        let epoch_start = Instant::now();
        let mut total = 0.0;
        let mut seen = 0;
        let mut preparation_time = Duration::ZERO;
        let mut training_time = Duration::ZERO;
        rng.shuffle(&mut pools);
        let progress = ProgressBar::new(upper_bound as u64).with_style(
            ProgressStyle::with_template(
                "{spinner:.cyan} {prefix} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {human_pos}/{human_len} query groups (max) · {per_sec}",
            )?,
        );
        progress.set_prefix(format!("Epoch {epoch}/{epochs}"));
        let plain = progress.is_hidden();
        let mut last_report = Instant::now();
        if plain {
            println!("Epoch {epoch}/{epochs} started (query seed {query_seed}).");
        } else {
            progress.enable_steady_tick(Duration::from_millis(120));
        }
        for pool in &pools {
            let preparation_start = Instant::now();
            let (catalogue, mut data) = prepare_pool(pool, query_seed, &vocab, &device)?;
            rng.shuffle(&mut data);
            data.truncate(budget - seen);
            seen += data.len();
            preparation_time += preparation_start.elapsed();
            let training_start = Instant::now();
            let mut pool_loss = Tensor::<1>::zeros([1], &device);
            for batch in data.chunks(batch_size) {
                let queries = batch.iter().map(|e| e.features.clone()).collect::<Vec<_>>();
                let q = encoder.forward(Encoder::batch(&queries, &device));
                let a = encoder.forward(catalogue.clone());
                let scores = q.matmul(a.transpose()) * 20.0;
                let targets = Tensor::from_data(
                    TensorData::new(
                        batch
                            .iter()
                            .flat_map(|e| e.targets.iter().copied())
                            .collect::<Vec<_>>(),
                        [batch.len(), pool.len()],
                    ),
                    &device,
                );
                let loss = -(targets * log_softmax(scores, 1)).sum_dim(1).mean();
                // This copy is only for reporting. Keep it on the device without
                // retaining gradients or waiting for the host after each batch.
                pool_loss = pool_loss + loss.clone().detach() * batch.len() as f32;
                let grads = GradientsParams::from_grads(loss.backward(), &encoder);
                encoder = optim.step(0.0003, encoder, grads);
            }
            total += pool_loss.into_scalar::<f32>();
            training_time += training_start.elapsed();
            progress.set_position(seen as u64);
            if seen == budget {
                break;
            }
            if plain && last_report.elapsed() >= Duration::from_secs(5) {
                println!("Epoch {epoch}/{epochs}, {seen} query groups trained.");
                last_report = Instant::now();
            }
        }
        progress.finish_and_clear();
        println!(
            "Epoch {epoch}/{epochs}, {seen} query groups, mean query loss {:.4} · {:.1}s elapsed ({:.1}s preparing pools, {:.1}s training batches)",
            total / seen as f32,
            epoch_start.elapsed().as_secs_f64(),
            preparation_time.as_secs_f64(),
            training_time.as_secs_f64()
        );
    }
    encoder.valid().save(path, &vocab)?;
    println!("Saved {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(n: &str, suffix: &str, town: &str) -> Address {
        Address::new(
            n.into(),
            suffix.into(),
            "Rue du 14 Juillet".into(),
            "28000".into(),
            town.into(),
        )
    }

    #[test]
    fn trains_and_saves_with_multiple_batches_in_one_pool() {
        let corpus = Corpus {
            addresses: vec![row("17", "", "Chartres"), row("18", "", "Chartres")],
            fingerprint: String::new(),
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("encoder.bpk");
        train(
            &corpus,
            2,
            2,
            NonZeroUsize::new(5).unwrap(),
            &path,
            Device::flex(),
        )
        .unwrap();
        assert!(path.is_file());
    }

    #[test]
    fn large_candidate_pools_cover_each_address_once() {
        let addresses: Vec<_> = (1..=1025).map(|i| row(&i.to_string(), "", "A")).collect();
        let refs: Vec<_> = addresses.iter().collect();
        let pools = candidate_pools(&refs);
        assert!(pools.iter().all(|p| (2..=512).contains(&p.len())));
        let mut actual: Vec<_> = pools
            .into_iter()
            .flatten()
            .map(|r| r.fields()[0].parse::<usize>().unwrap())
            .collect();
        actual.sort_unstable();
        assert_eq!(actual, (1..=1025).collect::<Vec<_>>());
    }

    #[test]
    fn only_a_typed_number_or_suffix_separates_street_neighbors() {
        let a = row("17", "", "Chartres");
        let b = row("18", "", "Chartres");
        let bis = row("17", "bis", "Chartres");
        let elsewhere = row("18", "", "Mainvilliers");
        let matches = |source, other: &Address, form, query| {
            compatible(source, other, form, query, &normalize_query(&other.label()))
        };
        assert!(matches(
            &a,
            &elsewhere,
            QueryForm::Street,
            "rue du 14 juill"
        ));
        assert!(!matches(
            &a,
            &b,
            QueryForm::NumberStreet,
            "17 rue du 14 juill"
        ));
        assert!(!matches(
            &b,
            &a,
            QueryForm::NumberStreet,
            "18 rue du 14 juill"
        ));
        assert!(matches(
            &a,
            &bis,
            QueryForm::NumberStreet,
            "17 rue du 14 juill"
        ));
        assert!(!matches(
            &bis,
            &a,
            QueryForm::NumberStreet,
            "17 bis rue du 14 juill"
        ));
        assert!(matches(&a, &b, QueryForm::Prefix, "1"));
    }
}
