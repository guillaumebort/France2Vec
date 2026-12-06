use std::io::{self, Write};

use clap::Parser;
use france2vec_address::{Address, QUERY_FORMS, training_examples};

/// Sample training queries for one address supplied as BAN fields.
#[derive(Parser)]
struct Cli {
    /// House number.
    #[arg(long, default_value = "17", value_parser = nonblank)]
    numero: String,

    /// Optional house-number suffix, such as bis.
    #[arg(long, default_value = "")]
    rep: String,

    /// Street name.
    #[arg(long, default_value = "Rue du Quatorze Juillet", value_parser = nonblank)]
    nom_voie: String,

    /// Postal code, including any leading zeros.
    #[arg(long, default_value = "31100", value_parser = nonblank)]
    code_postal: String,

    /// Commune name.
    #[arg(long, default_value = "Toulouse", value_parser = nonblank)]
    nom_commune: String,

    /// Seed for reproducing a sample.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Number of query and target pairs to print.
    #[arg(long, default_value_t = QUERY_FORMS)]
    count: usize,
}

fn nonblank(value: &str) -> Result<String, &'static str> {
    if value.trim().is_empty() {
        return Err("expected a nonblank BAN field");
    }
    Ok(value.to_owned())
}

fn main() -> io::Result<()> {
    let cli = Cli::parse();
    let address = Address::new(
        cli.numero,
        cli.rep,
        cli.nom_voie,
        cli.code_postal,
        cli.nom_commune,
    );
    let mut stdout = io::stdout().lock();
    for example in training_examples(&address, cli.seed, cli.count) {
        if let Err(error) = writeln!(stdout, "{:?} → {}", example.input, example.target) {
            return match error.kind() {
                io::ErrorKind::BrokenPipe => Ok(()),
                _ => Err(error),
            };
        }
    }
    Ok(())
}
