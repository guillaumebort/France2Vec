use clap::Parser;
use france2vec_address::{model::Checkpoint, model_cache_path};
use std::error::Error;

/// Score a query against one address label without opening the search index.
#[derive(Parser)]
struct Cli {
    /// Département whose trained encoder to load.
    #[arg(long, default_value="all", value_parser=france2vec_address::departement_code)]
    departement: String,
    /// Text as typed by the user.
    query: String,
    /// Full address label, including postcode and commune.
    label: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    if cli.query.trim().is_empty() || cli.label.trim().is_empty() {
        return Err("enter a non-empty query and address label".into());
    }

    let encoder = Checkpoint::load(&model_cache_path(&cli.departement)?)?;
    let vectors = encoder.encode(&[cli.query, cli.label]);
    // The encoder normalizes each vector, so the dot product is cosine similarity.
    let score: f32 = vectors[0].iter().zip(&vectors[1]).map(|(a, b)| a * b).sum();
    println!("{score:.5}");
    Ok(())
}
