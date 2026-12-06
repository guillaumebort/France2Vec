use clap::Parser;
use france2vec_address::retrieval::Search;
use std::error::Error;

/// Print up to five BAN labels within 0.10 of the best cosine similarity.
#[derive(Parser)]
struct Cli {
    #[arg(long, default_value="all", value_parser=france2vec_address::departement_code)]
    departement: String,
    query: String,
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    let search = Search::open(&cli.departement).await?;
    for hit in search.query(&cli.query, 5).await? {
        println!("{:.5}  {}", hit.score, hit.label);
    }
    Ok(())
}
