use clap::Parser;
use france2vec_address::{corpus::Corpus, retrieval::Preparation};
use std::error::Error;

/// Prepare the cached search table with the saved encoder, reusing it if up to date.
#[derive(Parser)]
struct Cli {
    #[arg(long, default_value="all", value_parser=france2vec_address::departement_code)]
    departement: String,
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    Preparation::begin(&cli.departement)?
        .index(Corpus::load(&cli.departement)?)
        .await
}
