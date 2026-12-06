use std::{
    error::Error,
    fs, io,
    path::{Component, Path, PathBuf},
};

use tempfile::NamedTempFile;

/// Resolve a file in the workspace cache.
pub fn cache_path(relative_path: &Path) -> Result<PathBuf, Box<dyn Error>> {
    if relative_path.file_name().is_none()
        || !relative_path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a relative cache file path",
        )
        .into());
    }

    // This crate lives at crates/cache, regardless of the caller's working directory.
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap();
    Ok(workspace.join(".cache").join(relative_path))
}

/// Return a local copy of a URL, downloading it on the first use of this cache path.
/// Choose a versioned relative path when the source dataset has multiple releases.
pub fn fetch(url: &str, relative_path: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let destination = cache_path(relative_path)?;
    if destination.is_file() {
        println!("Using cached {}", destination.display());
        return Ok(destination);
    }

    let directory = destination.parent().unwrap();
    fs::create_dir_all(directory)?;
    println!("Downloading {url}");
    let mut response = ureq::get(url).call()?;
    // Give the file its final name only after the download succeeds.
    let mut temporary = NamedTempFile::new_in(directory)?;
    let bytes = io::copy(&mut response.body_mut().as_reader(), &mut temporary)?;
    temporary.persist(&destination)?;
    println!("Saved {bytes} bytes to {}", destination.display());
    Ok(destination)
}
