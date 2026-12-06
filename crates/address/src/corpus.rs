//! One consistent snapshot of the CSV supplies both its fingerprint and its rows.
use crate::{Address, area_csv, ban_csv_addresses};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, error::Error, io::Read, thread};

pub fn fingerprint(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub struct Corpus {
    pub addresses: Vec<Address>,
    pub fingerprint: String,
}

impl Corpus {
    pub fn load(scope: &str) -> Result<Self, Box<dyn Error>> {
        Self::load_from(scope, area_csv)
    }

    fn load_from(
        scope: &str,
        open: impl Fn(&str) -> Result<Box<dyn Read>, Box<dyn Error>> + Sync,
    ) -> Result<Self, Box<dyn Error>> {
        let scopes = if scope == "all" {
            let mainland = (1..=19).chain(21..=95).map(|n| format!("{n:02}"));
            let others = ["2A", "2B", "971", "972", "973", "974", "976"].map(String::from);
            mainland.chain(others).collect()
        } else {
            vec![scope.to_owned()]
        };
        let mut rows = BTreeMap::new();
        let mut fingerprints = Vec::new();
        let read_file = |code: &str| -> Result<_, Box<dyn Error>> {
            let mut bytes = Vec::new();
            open(code)?.read_to_end(&mut bytes)?;
            let mut entries = Vec::new();
            for row in ban_csv_addresses(bytes.as_slice()) {
                let address = row?;
                entries.push((address.label(), address));
            }
            Ok((entries, fingerprint(&bytes)))
        };
        // Bound the number of decompressed files in flight. Join in source order so
        // duplicate labels keep their first row and cache fingerprints stay reproducible.
        for batch in scopes.chunks(4) {
            thread::scope(|threads| -> Result<(), Box<dyn Error>> {
                let workers: Vec<_> = batch
                    .iter()
                    .map(|code| {
                        let read_file = &read_file;
                        threads.spawn(move || {
                            read_file(code).map_err(|e| format!("département {code}: {e}"))
                        })
                    })
                    .collect();
                for worker in workers {
                    let (entries, hash) =
                        worker.join().map_err(|_| "département loader panicked")??;
                    for (label, address) in entries {
                        rows.entry(label).or_insert(address);
                    }
                    fingerprints.push(hash);
                }
                Ok(())
            })?;
        }
        if rows.is_empty() {
            return Err("address CSV is empty".into());
        }
        Ok(Self {
            addresses: rows.into_values().collect(),
            fingerprint: if fingerprints.len() == 1 {
                fingerprints.pop().unwrap()
            } else {
                fingerprint(fingerprints.concat().as_bytes())
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeSet, io::Cursor, sync::Mutex};

    #[test]
    fn national_scope_combines_every_real_departement_once() {
        let visited = Mutex::new(BTreeSet::new());
        let csv_for = |code: &str| {
            let duplicate = if code == "01" {
                "2;bis;Rue B"
            } else {
                "2;;bis Rue B"
            };
            format!(
                "numero;rep;nom_voie;code_postal;nom_commune\n1;;Rue A;12345;Ville {code}\n{duplicate};12345;Ville\n"
            )
        };
        let corpus = Corpus::load_from("all", |code| {
            assert!(visited.lock().unwrap().insert(code.to_owned()));
            assert_eq!(crate::departement_code(code).unwrap(), code);
            Ok(Box::new(Cursor::new(csv_for(code))))
        })
        .unwrap();
        let visited = visited.into_inner().unwrap();
        assert_eq!(visited.len(), 101);
        assert!(!visited.contains("101"));
        assert_eq!(corpus.addresses.len(), 102);
        assert!(
            corpus
                .addresses
                .windows(2)
                .all(|pair| pair[0].label() < pair[1].label())
        );
        assert_eq!(corpus.addresses.last().unwrap().fields()[1], "bis");
        let ordered = (1..=19)
            .chain(21..=95)
            .map(|n| format!("{n:02}"))
            .chain(["2A", "2B", "971", "972", "973", "974", "976"].map(String::from));
        let hashes: String = ordered
            .map(|code| fingerprint(csv_for(&code).as_bytes()))
            .collect();
        assert_eq!(corpus.fingerprint, fingerprint(hashes.as_bytes()));
    }
}
