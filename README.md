# France2Vec

France2Vec is a Rust learning project. It uses French open data to train small models locally with Burn. The first model turns French addresses into vectors.

The longer-term goal is to run the models in a browser with a TypeScript/React package and playground. The browser download must include the model weights, any search index and the geographic data needed to run the model.

## French address embeddings

The address encoder turns text into a vector of 48 numbers, called an **embedding**. It uses short groups of characters (character n-grams), with extra features for the house number and postcode. Training teaches the encoder to give a partial address and its full spelling similar vectors.

One use is address correction. The CLI encodes a typed query and compares its vector with stored address vectors from the **Base Adresse Nationale (BAN)**. It returns up to five BAN addresses, ranked by cosine similarity.

Run these commands from the repository root. You need Rust, Cargo, `just` and the Protocol Buffers compiler (`protoc`). Run `just --list` to see the available recipes. Omit `--departement` to use all real départements. The example uses fixture `101`, which contains 500 Paris addresses, 25 from each arrondissement.

```sh
just train-address --departement 101
just search-address --departement 101 '17 rue de prov 75009'
just evaluate-address --departement 101
```

Training saves the encoder and stores the address vectors in LanceDB. For the query above, look for `17 Rue de Provence 75009 Paris 9e Arrondissement` in the results. Evaluation reports where the expected address ranks for up to 20 repeatable queries. The address guide explains how the encoder works, how to train it and how to read the scores. [Address guide](crates/address/README.md)

## Planned experiments

| Model | Input | Output | Model to try |
| --- | --- | --- | --- |
| `france2vec/geocode` | Full address | Coordinates | Text encoder with a regression head |
| `france2vec/places` | A grid cell and nearby cells | A vector for finding similar neighbourhoods | Contrastive encoder |
| `france2vec/estate` | Property details and local data | Estimated sale price | Spatial transformer, compared with a model trained on tabular data |
| `france2vec/vision` | Aerial image patch | Land-cover class | Vision transformer |
| `france2vec/territory` | A group of cells with some measurements hidden | Estimates for the hidden values | Masked autoencoder |

The spatial experiments will start with one département on the INSEE 200 m grid. The grid will combine IGN buildings and roads, INSEE population and housing, and Theia land cover. Several models can use the same grid. [IGN BD TOPO](https://geoservices.ign.fr/bdtopo) · [INSEE gridded data](https://www.insee.fr/fr/statistiques/8735162?sommaire=8735243) · [Theia land cover](https://www.theia-land.fr/blog/product/carte-doccupation-des-sols-de-la-france-metropolitaine/)

Keep the source date for each measurement. Mark missing values and values estimated to fill gaps. Reserve whole areas for evaluation so overlapping patches stay in the same split.

## Workspace checks

| Command | What it checks |
| --- | --- |
| `cargo run -p france2vec` | The Burn CPU example adds 1, 2 and 3. It prints `Burn tensor sum: 6`. |
| `cargo run --example gpu_check --features vulkan` | The Vulkan example checks for an RTX 5090 and computes the sum of squares. It prints the adapter name and a result of 14. |
| `cargo test --workspace` | Runs the tests for all workspace crates. |
