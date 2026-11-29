# France2Vec

France2Vec is a collection of small models for exploring France through open data. Each model answers a question about a place and doubles as a Rust learning project. The goal is to train locally with Burn, try each task from a CLI, and make inference small enough to run in a browser. For browser experiments, the download budget includes weights, lookup indexes, and any geographic data needed at inference time.

## First experiment · address autocomplete

Given a partial address, return up to five matching records. The [address library](crates/address/src/lib.rs) implements a case-insensitive prefix scan. Its [CLI](crates/address/src/main.rs) reads one full address label per line from standard input and prints matches in input order. Try it with this illustrative catalogue:

```sh
printf '%s\n' '12 rue de la République, Ville A' '12 rue du Port, Ville B' |
  cargo run --quiet -p france2vec-address -- '12 rue de la'
```

The result is `12 rue de la République, Ville A`. This baseline runs locally with no trained weights or downloads at inference time.

The first dataset milestone is a dated extract of the Base Adresse Nationale for one département. Preserve each address ID alongside its display label so that two identically named streets in different communes remain distinguishable. Build a prefix index, then compare it with a small autoregressive transformer that learns to complete partial addresses. Resolve suggestions against the catalogue so users can select a known address. Measure how often the intended record appears in the first five suggestions, latency per keystroke, and total download size. [Base Adresse Nationale](https://adresse.data.gouv.fr/)

## Model collection

These are proposed experiments. The address prefix baseline is the first runnable application.

| Model | Input → output | Architecture to explore |
| --- | --- | --- |
| `france2vec/address` | Typed prefix → ranked address completions | Autoregressive transformer |
| `france2vec/geocode` | Full address text → estimated coordinates | Text encoder with a regression head |
| `france2vec/places` | A cell and its surroundings → a vector for finding similar neighbourhoods | Contrastive encoder |
| `france2vec/estate` | Property attributes and local context → estimated sale price | Spatial transformer, evaluated against a tabular baseline |
| `france2vec/vision` | Aerial image patch → land-cover class | Vision transformer |
| `france2vec/territory` | A patch of cells with some measurements hidden → estimates of those measurements | Masked autoencoder |

For the spatial experiments, start with one département on INSEE’s aligned 200 m grid. Combine building footprints and roads from IGN, population and housing from INSEE, and satellite-derived land cover from Theia. Keep source dates and flags for missing or imputed measurements. Reserve entire areas for evaluation so overlapping patches stay together. The same grid can serve several models, while the address projects use individual address records. [IGN BD TOPO](https://geoservices.ign.fr/bdtopo) · [INSEE gridded data](https://www.insee.fr/fr/statistiques/8735162?sommaire=8735243) · [Theia land cover](https://www.theia-land.fr/blog/product/carte-doccupation-des-sols-de-la-france-metropolitaine/)

## Workspace

The [root package](Cargo.toml) contains the Burn starter and [RTX 5090 Vulkan check](examples/gpu_check.rs). The [address crate](crates/address/Cargo.toml) keeps autocomplete independent of terminal I/O so a future browser wrapper can call the same library. As more experiments arrive, shared dataset readers and inference code can move into their own crates. A TypeScript/React package and playground are planned for trying the models in a browser.

```sh
cargo run -p france2vec
cargo run --example gpu_check --features vulkan
cargo test --workspace
```
