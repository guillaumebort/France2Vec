//! Local autocomplete over a catalogue of address labels.

/// Return up to five matching labels in catalogue order, ignoring case.
pub fn suggest<'a>(labels: impl IntoIterator<Item = &'a str>, prefix: &str) -> Vec<&'a str> {
    let prefix = prefix.trim().to_lowercase();
    if prefix.is_empty() {
        return Vec::new();
    }

    labels
        .into_iter()
        .map(str::trim)
        .filter(|label| label.to_lowercase().starts_with(&prefix))
        .take(5)
        .collect()
}
