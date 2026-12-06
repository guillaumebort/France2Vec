use burn::prelude::*;
use clap::Parser;
use france2vec_address::{corpus::Corpus, fit, retrieval::Preparation};
use std::{error::Error, num::NonZeroUsize};

/// Train the shared address retrieval encoder and prepare the full selected catalogue for search.
#[derive(Parser)]
struct Cli {
    #[arg(long, default_value="all", value_parser=france2vec_address::departement_code)]
    departement: String,
    #[arg(long, default_value = "5")]
    epochs: NonZeroUsize,
    #[arg(long, default_value = "256")]
    batch_size: NonZeroUsize,
    /// Maximum training queries per epoch across the selected départements.
    #[arg(long, default_value = "20000000")]
    samples_per_epoch: NonZeroUsize,
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    #[cfg(feature = "vulkan")]
    let device = Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0));
    #[cfg(not(feature = "vulkan"))]
    let device = Device::flex();
    println!(
        "Acquiring the model cache lock for département {}…",
        cli.departement
    );
    let preparation = Preparation::begin(&cli.departement)?;
    if cli.departement == "all" {
        println!("Loading the national catalogue, up to four département files at a time…");
    } else {
        println!("Loading addresses for département {}…", cli.departement);
    }
    let corpus = Corpus::load(&cli.departement)?;
    #[cfg(feature = "vulkan")]
    println!("Training backend: Vulkan (discrete GPU 0).");
    #[cfg(not(feature = "vulkan"))]
    println!("Training backend: Flex (CPU).");
    fit::train(
        &corpus,
        cli.epochs.get(),
        cli.batch_size.get(),
        cli.samples_per_epoch,
        preparation.checkpoint_path(),
        device,
    )?;
    println!("Preparing the search catalogue on CPU…");
    preparation.index(corpus).await
}
