//! Persist canonical labels and search their frozen encoder vectors with LanceDB.
use crate::{
    Address, SNAPSHOT,
    corpus::Corpus,
    model::{Checkpoint, DIM},
    model_cache_path,
};
use futures::TryStreamExt;
use lancedb::{
    Connection, DistanceType, Table,
    arrow::{
        arrow_array::{
            Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator,
            RecordBatchReader, StringArray, types::Float32Type,
        },
        arrow_schema::{ArrowError, DataType, Field, Schema},
    },
    database::CreateTableMode,
    index::{Index, vector::IvfFlatIndexBuilder},
    query::{ExecutableQuery, QueryBase, Select},
};
use std::{
    collections::HashMap,
    error::Error,
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
};

fn database_path(scope: &str) -> Result<PathBuf, Box<dyn Error>> {
    france2vec_cache::cache_path(&Path::new("address-lancedb").join(SNAPSHOT).join(scope))
}

async fn database(scope: &str) -> Result<Connection, Box<dyn Error>> {
    let path = database_path(scope)?;
    Ok(
        lancedb::connect(path.to_str().ok_or("non-UTF8 database path")?)
            .execute()
            .await?,
    )
}

/// Serialize writers for the same encoder/table pair. Searches only open snapshots.
pub struct Preparation<'a> {
    scope: &'a str,
    checkpoint: PathBuf,
    _lock: File,
}

impl<'a> Preparation<'a> {
    pub fn begin(scope: &'a str) -> Result<Self, Box<dyn Error>> {
        let checkpoint = model_cache_path(scope)?;
        fs::create_dir_all(checkpoint.parent().ok_or("missing model directory")?)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(checkpoint.with_extension("lock"))?;
        lock.lock()?;
        Ok(Self {
            scope,
            checkpoint,
            _lock: lock,
        })
    }

    pub fn checkpoint_path(&self) -> &Path {
        &self.checkpoint
    }

    pub async fn index(self, corpus: Corpus) -> Result<(), Box<dyn Error>> {
        let model = Checkpoint::load(&self.checkpoint)?;
        let count = prepare_addresses(database(self.scope).await?, corpus, model).await?;
        println!(
            "Ready to search {count} stored addresses in {}.",
            database_path(self.scope)?.display()
        );
        Ok(())
    }
}

fn address_batch(
    rows: &[Address],
    model: &Checkpoint,
    schema: Arc<Schema>,
) -> Result<RecordBatch, ArrowError> {
    let labels: Vec<_> = rows.iter().map(Address::label).collect();
    let vectors = model.encode(&labels);
    let mut columns: Vec<ArrayRef> = vec![Arc::new(StringArray::from(labels))];
    for i in 0..5 {
        columns.push(Arc::new(StringArray::from_iter_values(
            rows.iter().map(|row| row.fields()[i]),
        )));
    }
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        vectors.into_iter().map(|v| Some(v.into_iter().map(Some))),
        DIM as i32,
    );
    columns.push(Arc::new(vectors));
    RecordBatch::try_new(schema, columns)
}

const VECTOR_INDEX_MIN_ROWS: usize = 4096;

async fn prepare_addresses(
    db: Connection,
    corpus: Corpus,
    model: Checkpoint,
) -> Result<usize, Box<dyn Error>> {
    let row_count = corpus.addresses.len();
    match db.open_table("addresses").execute().await {
        Ok(table) => {
            let schema = table.schema().await?;
            if schema.metadata().get("encoder_sha256") == Some(&model.fingerprint)
                && schema.metadata().get("fixture_sha256") == Some(&corpus.fingerprint)
                && table.count_rows(None).await? == row_count
            {
                ensure_vector_index(&table, row_count).await?;
                println!("Using cached address vectors.");
                return Ok(row_count);
            }
        }
        Err(lancedb::Error::TableNotFound { .. }) => {}
        Err(error) => return Err(error.into()),
    }
    println!("Encoding all {row_count} catalogue addresses for search…");
    let mut fields: Vec<_> = [
        "label",
        "numero",
        "rep",
        "nom_voie",
        "code_postal",
        "nom_commune",
    ]
    .map(|name| Field::new(name, DataType::Utf8, false))
    .into();
    let vector_type = DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Float32, true)),
        DIM as i32,
    );
    fields.push(Field::new("vector", vector_type, false));
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        HashMap::from([
            ("encoder_sha256".into(), model.fingerprint.clone()),
            ("fixture_sha256".into(), corpus.fingerprint),
        ]),
    ));
    // Lance commits the complete stream as one table version. Keep just one batch of embeddings in memory.
    let mut rows = corpus.addresses.into_iter();
    let batch_schema = schema.clone();
    let batches = std::iter::from_fn(move || {
        let chunk: Vec<_> = rows.by_ref().take(256).collect();
        if chunk.is_empty() {
            return None;
        }
        Some(address_batch(&chunk, &model, batch_schema.clone()))
    });
    let reader: Box<dyn RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new(batches, schema));
    let table = db
        .create_table("addresses", reader)
        .mode(CreateTableMode::Overwrite)
        .execute()
        .await?;
    ensure_vector_index(&table, row_count).await?;
    Ok(table.count_rows(None).await?)
}

async fn ensure_vector_index(table: &Table, row_count: usize) -> Result<(), Box<dyn Error>> {
    if row_count >= VECTOR_INDEX_MIN_ROWS && table.index_stats("vector_idx").await?.is_none() {
        println!("Building a cosine vector index for {row_count} addresses…");
        let index = IvfFlatIndexBuilder::default()
            .distance_type(DistanceType::Cosine)
            .num_partitions(row_count.isqrt() as u32);
        table
            .create_index(&["vector"], Index::IvfFlat(index))
            .execute()
            .await?;
    }
    Ok(())
}

pub struct Hit {
    pub label: String,
    pub score: f32,
}

pub struct Search {
    table: Table,
    model: Checkpoint,
}

impl Search {
    pub async fn open(scope: &str) -> Result<Self, Box<dyn Error>> {
        Self::open_with_fingerprint(scope, None).await
    }

    async fn open_with_fingerprint(
        scope: &str,
        fingerprint: Option<&str>,
    ) -> Result<Self, Box<dyn Error>> {
        let model = Checkpoint::load(&model_cache_path(scope)?)?;
        Self::open_snapshot(database(scope).await?, model, fingerprint, scope).await
    }

    pub async fn open_for_corpus(scope: &str, corpus: &Corpus) -> Result<Self, Box<dyn Error>> {
        Self::open_with_fingerprint(scope, Some(&corpus.fingerprint)).await
    }

    async fn open_snapshot(
        db: Connection,
        model: Checkpoint,
        fixture: Option<&str>,
        scope: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let table = db
            .open_table("addresses")
            .execute()
            .await
            .map_err(|e| format!("{e}. Run just index-address --departement {scope}"))?
            .checkout_current()
            .await?;
        let schema = table.schema().await?;
        if schema.metadata().get("encoder_sha256") != Some(&model.fingerprint)
            || fixture.is_some_and(|expected| {
                schema.metadata().get("fixture_sha256").map(String::as_str) != Some(expected)
            })
        {
            return Err(format!(
                "indexed vectors are stale. Run just index-address --departement {scope}"
            )
            .into());
        }
        Ok(Self { table, model })
    }

    pub async fn query(&self, query: &str, limit: usize) -> Result<Vec<Hit>, Box<dyn Error>> {
        if query.trim().is_empty() {
            return Err("enter a non-empty address query".into());
        }
        let encoded = self.model.encode(&[query.to_owned()]);
        let mut batches = self
            .table
            .query()
            .nearest_to(encoded[0].as_slice())?
            .distance_type(DistanceType::Cosine)
            .select(Select::columns(&["label", "_distance"]))
            .limit(limit)
            .execute()
            .await?;
        let mut hits = Vec::new();
        while let Some(batch) = batches.try_next().await? {
            let labels = batch
                .column_by_name("label")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing label column")?;
            let distances = batch
                .column_by_name("_distance")
                .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
                .ok_or("missing cosine distance")?;
            for i in 0..batch.num_rows() {
                hits.push(Hit {
                    label: labels.value(i).to_owned(),
                    score: 1.0 - distances.value(i),
                });
            }
        }
        if let Some(best) = hits.first() {
            let minimum_score = best.score - 0.10;
            hits.retain(|hit| hit.score >= minimum_score);
        }
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Address,
        model::{Encoder, Vocabulary},
    };
    use burn::prelude::Device;

    #[tokio::test]
    async fn larger_catalogue_persists_a_cosine_index() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("lancedb");
        let db = || lancedb::connect(uri.to_str().unwrap()).execute();
        let path = dir.path().join("encoder.bpk");
        let vocab = Vocabulary::new("0123456789 rueabcd".chars().collect());
        Encoder::new(&Device::flex()).save(&path, &vocab).unwrap();
        let addresses = (0..VECTOR_INDEX_MIN_ROWS)
            .map(|i| {
                Address::new(
                    i.to_string(),
                    String::new(),
                    "Rue A".into(),
                    "28000".into(),
                    "B".into(),
                )
            })
            .collect();
        let corpus = Corpus {
            addresses,
            fingerprint: "test".into(),
        };
        let model = || Checkpoint::load(&path).unwrap();
        let count = prepare_addresses(db().await.unwrap(), corpus, model())
            .await
            .unwrap();
        let search = Search::open_snapshot(db().await.unwrap(), model(), None, "test")
            .await
            .unwrap();
        let stats = search
            .table
            .index_stats("vector_idx")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stats.num_indexed_rows, count);
        let label = "17 Rue A 28000 B";
        assert_eq!(search.query(label, 5).await.unwrap()[0].label, label);
    }

    #[tokio::test]
    async fn reopening_checks_both_fingerprints_and_replacing_drops_old_rows() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("lancedb");
        let db = || lancedb::connect(uri.to_str().unwrap()).execute();
        let path = dir.path().join("encoder.bpk");
        let vocab = Vocabulary::new("0123456789 rueabcd".chars().collect());
        Encoder::new(&Device::flex()).save(&path, &vocab).unwrap();
        let model = || Checkpoint::load(&path).unwrap();
        let corpus = |numbers: &[&str]| Corpus {
            addresses: numbers
                .iter()
                .map(|n| {
                    Address::new(
                        n.to_string(),
                        String::new(),
                        "Rue A".into(),
                        "28000".into(),
                        "B".into(),
                    )
                })
                .collect(),
            fingerprint: numbers.join("-"),
        };
        assert_eq!(
            prepare_addresses(db().await.unwrap(), corpus(&["17", "18"]), model())
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            prepare_addresses(db().await.unwrap(), corpus(&["18"]), model())
                .await
                .unwrap(),
            1
        );
        let version = db()
            .await
            .unwrap()
            .open_table("addresses")
            .execute()
            .await
            .unwrap()
            .version()
            .await
            .unwrap();
        prepare_addresses(db().await.unwrap(), corpus(&["18"]), model())
            .await
            .unwrap();
        let cached = db()
            .await
            .unwrap()
            .open_table("addresses")
            .execute()
            .await
            .unwrap();
        assert_eq!(cached.version().await.unwrap(), version);

        let search = Search::open_snapshot(db().await.unwrap(), model(), None, "101")
            .await
            .unwrap();
        let hits = search.query("18 Rue A 28000 B", 5).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].label, "18 Rue A 28000 B");
        assert!((hits[0].score - 1.0).abs() < 1e-5);

        let stale_data =
            Search::open_snapshot(db().await.unwrap(), model(), Some("17-18"), "101").await;
        assert!(
            stale_data
                .err()
                .unwrap()
                .to_string()
                .contains("just index-address")
        );
        Encoder::new(&Device::flex()).save(&path, &vocab).unwrap();
        let stale_model = Search::open_snapshot(db().await.unwrap(), model(), None, "101").await;
        assert!(
            stale_model
                .err()
                .unwrap()
                .to_string()
                .contains("just index-address")
        );
    }
}
