# France2Vec

France2Vec is a Rust learning project. It uses French open data to train small models locally with Burn. The first model turns French addresses into vectors.

The longer-term goal is to run the models in a browser with a TypeScript/React package and playground. The browser download must include the model weights, any search index and the geographic data needed to run the model.

## French address embeddings

The address encoder turns text into a vector of 48 numbers, called an **embedding**. It uses short groups of characters (character n-grams), with extra features for the house number and postcode. Training teaches the encoder to give a partial address and its full spelling similar vectors.

One use is address correction. The CLI encodes a typed query and compares its vector with stored address vectors from the **Base Adresse Nationale (BAN)**. It returns up to five BAN addresses, ranked by cosine similarity.

Run these commands from the repository root. You need Rust, Cargo, `just` and the Protocol Buffers compiler (`protoc`). Run `just --list` to see the available recipes. Omit `--departement` to use all real départements. The example uses fixture `101`, which contains 500 Paris addresses, 25 from each arrondissement.

```sh
just train-address --departement 101
just search-address --departement 101 '17 rue de prov 75009' # 0.93462  17 Rue de Provence 75009 Paris 9e Arrondissement
just evaluate-address --departement 101
```

Training saves the encoder and stores the address vectors in LanceDB. [Address guide](crates/address/README.md)

## What’s next

French address embeddings are the first experiment. What to explore next with French open data is still open.
