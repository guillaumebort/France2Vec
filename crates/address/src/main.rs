use std::io::{self, Read};

use clap::Parser;

/// Suggest matching addresses from standard input, one address per line.
#[derive(Parser)]
struct Cli {
    /// Beginning of the address to look up.
    prefix: String,
}

fn main() -> io::Result<()> {
    let cli = Cli::parse();
    let mut catalogue = String::new();
    io::stdin().read_to_string(&mut catalogue)?;
    for label in france2vec_address::suggest(catalogue.lines(), &cli.prefix) {
        println!("{label}");
    }
    Ok(())
}
