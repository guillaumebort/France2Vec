# French address embeddings

The encoder turns a French address into a vector of 48 numbers. This vector is the address **embedding**. A typo or a shortened street name should give a similar vector. Changing the house number from `17` to `18` should help distinguish the two addresses.

For example, someone types `pari 17 rue de prov`. To suggest a correction, the CLI compares the query vector with vectors for addresses in the **Base Adresse Nationale (BAN)**. The intended match is `17 Rue de Provence 75009 Paris 9e Arrondissement`.

## Run the experiment

Run the commands from the repository root. You need Rust, Cargo, `just` and the Protocol Buffers compiler (`protoc`). Omitting `--departement` selects all 101 real départements. The small example below explicitly selects fixture `101`, which contains 500 Paris addresses, 25 from each arrondissement.

**1. Train the model and build the catalogue.**

```sh
just train-address --departement 101
```

The first build compiles Burn, Arrow and LanceDB. By default, the trainer runs on a discrete Vulkan GPU for five **epochs**. Each epoch generates fresh query variations for its selected addresses. After each epoch, the trainer prints the mean loss. A lower loss means the model gave more weight to correct matches. The trainer saves the weights and character vocabulary in a **checkpoint**, then builds the search catalogue.

**2. Search for two addresses on the same street.**

```sh
just search-address --departement 101 '17 rue de prov 75009'
just search-address --departement 101 '18 rue de prov 75009'
```

Each line shows a similarity score and a BAN address, best match first. The fixture contains both 17 and 18 Rue de Provence in the 9th arrondissement. Check whether the first result changes when you replace `17` with `18`.

**3. Evaluate the model.**

```sh
just evaluate-address --departement 101
```

A check mark identifies the expected address. First place scores 5 points, second place 4, down to 1 for fifth place. A miss scores 0. For dataset `101`, the last line gives the score out of 100 and shows how often the expected address came first and how often it appeared in the top five.

## How the encoder works

The same encoder reads the typed query and the full BAN address. It extracts 818 features from each string, then uses learned weights to produce 48 numbers.

```text
typed query or full BAN address
           |
           v
  512 text features + 128 house-number features + 178 postcode features
           |
           v
  818 input values x weight matrix (818 rows, 48 columns)
           |
           v
  48 numbers --> divide by vector length --> address embedding
```

### 1. Count character n-grams

A **character n-gram** is a sequence of *n* consecutive characters. `Vocabulary::features` converts the text to lowercase, replaces runs of whitespace with a single space, maps characters to IDs and adds a marker at each end. It reads groups of 2, 3 and 4 characters, moving one character at a time. The table lists the n-grams inside `pari`.

```text
bigrams  (n = 2)    pa    ar    ri
trigrams (n = 3)    par   ari
4-grams  (n = 4)    pari
```

All these n-grams also occur in `paris`. Moving the town to the front of the query changes the n-grams at its edges. The ones inside the word still match. Spaces count as characters, so `rue de provence` also contains the 4-gram `e de`.

A hash maps each n-gram to one of 512 counters and assigns it a sign. Each occurrence adds +1 or −1. For example, `pari` always gets the same counter and sign in the query and the full address. This keeps the input size fixed. Different n-grams can share a counter, so their counts can add up or cancel out.

### 2. Encode the house number and postcode

Changing `17 rue de provence` to `18 rue de provence` changes only a few n-grams. To make numbers easier to distinguish, the encoder also uses two groups of numeric features.

- **House number (128 values).** If the first word contains only digits and has length 1 to 4, the encoder hashes the whole number with weight 2. It also hashes its bigrams, including the end markers, with weight 1. The full address starts with `17`, so it uses these features. The query `pari 17 rue de prov` starts with `pari`, so this group stays zero. Its text n-grams still include `17`.
- **Postcode (178 values).** If exactly one word is a five-digit number, the encoder records each digit by position (5 positions × 10 possible digits). It also hashes the whole postcode into 128 counters. The full address contains `75009`. The query has no postcode, so this group stays zero. Adding `75009` anywhere in the query gives it the same postcode features as the full address.

The encoder scales each nonzero group to unit length before joining the three groups. A long street name can produce many n-grams, but its group still has the same length as the house-number group when both are present.

### 3. Project 818 features into 48 numbers

`Encoder::forward` uses a **linear projection**, a matrix with 818 rows and 48 columns. Each row gives the 48 weights for one input feature. Multiply each row by the value of its feature, then sum the rows to get the 48 output values. Training learns the 39,264 weights in this matrix. The rules for extracting features stay fixed.

The encoder divides the output vector by its length. For two unit-length vectors, **cosine similarity** is the sum of the 48 products of matching coordinates. Two vectors that point in the same direction score 1. Training and search both use this score.

## How training works

Generate five training queries for one address. This command works before training.

```sh
just sample-address-queries --numero 17 --nom-voie 'Rue de Provence' \
  --code-postal 75009 --nom-commune 'Paris 9e Arrondissement' --count 5
```

Each line pairs a query with `17 Rue de Provence 75009 Paris 9e Arrondissement`. For example, `17 pro 75009` keeps the house number and postcode while shortening the street. Add `--rep bis` for a number such as `12 bis`. With no flags, the recipe samples ten queries for its default Toulouse address. Run `just sample-address-queries --help` to see the defaults and options.

A query can have several correct addresses. A street name alone can match every number on that street, even in different towns. If the query also gives the number and town, a neighboring number is a wrong match.

The trainer compares each query with a group of candidate addresses. All 500 addresses in dataset `101` fit in one group. For larger datasets, each group holds up to 512 addresses. The trainer keeps neighboring house numbers together. Each epoch shuffles the pools, generates fresh queries and shuffles those queries within each pool. Identical queries in one pool share a target distribution and count as one sample. Training stops at `--samples-per-epoch` (default 20,000,000) or when all pools have been used. Pools can recur across epochs. Both the draw and the query variations are repeatable across runs so you can compare batch sizes. The default batch size is 256 queries per weight update.

National mode loads up to four département files concurrently. Each worker downloads its file if needed, decompresses it and parses the addresses. The trainer combines the results in département order and deduplicates the catalogue in memory. The query budget limits training work per epoch. Building the search catalogue still encodes every selected address.

For each query, the trainer encodes the query and all addresses in its group. It multiplies their cosine scores by 20 to increase the differences. **Softmax** converts these scores to probabilities that sum to 1. The training target gives equal probability to each correct address and zero to the others. If a wrong house number gets most of the probability, the loss is high. The optimizer updates the shared weight matrix to reduce the loss.

## How search works

After training, the encoder computes one vector per distinct BAN address. LanceDB stores each vector with its original address. During search, the encoder only computes the query vector. LanceDB finds the five nearest vectors. The CLI keeps addresses within 0.10 of the best cosine score. If the best score is 0.92, it keeps scores of 0.82 or higher.

On dataset `101`, search checks all 500 vectors. For catalogues with at least 4,096 addresses, preparation builds an IVF-Flat index. The index groups similar vectors. Search checks nearby groups and can miss a match in another group.

## What evaluation measures

Evaluation runs the same search on up to 20 queries, each with one expected address. It tests short street names, typos, postcodes typed first, a number and street alone, and street names with a word missing. If a query matches several addresses, evaluation tries another form.

Evaluation searches the full selected catalogue, including addresses skipped by sampling. The score measures how well search finds a known address from a changed spelling or an incomplete query. Each run uses the same queries for a given dataset, so you can compare checkpoints. Testing on unseen streets requires a separate dataset split.

## Other commands

| Task | Command |
| --- | --- |
| Train for one epoch | `just train-address --departement 101 --epochs 1` |
| Train on up to 1,000 queries per epoch in batches of 256 | `just train-address --departement 101 --samples-per-epoch 1000 --batch-size 256` |
| Train on the CPU | `just device=cpu train-address --departement 101` |
| Train with a debug build | `just profile=debug train-address --departement 101` |
| Train on a full BAN département | `just train-address --departement 75` downloads the dataset on first use. Use the same `--departement 75` flag to search, score, index or evaluate that dataset. |
| Update the catalogue after editing the CSV | `just index-address --departement 101` encodes addresses with the saved model. It reuses the table if the dataset and encoder still match. |
| Get the cosine score for one pair | `just score-address --departement 101 '17 rue de prov 75009' '17 Rue de Provence 75009 Paris 9e Arrondissement'` |

For example, search the full Paris catalogue with `just search-address --departement 75 '17 rue de prov 75009'`. Omit the flag to use the national catalogue.

If a fixture search reports an incompatible checkpoint, run `just train-address --departement 101` to train and save the current model. If it reports stale indexed vectors, run `just index-address --departement 101` to rebuild the catalogue with the saved model. Use the same `--departement` flag you used to search.

### Dataset 101

The fixture contains 500 addresses from the 2026-11-18 BAN snapshot for Paris. For each of the 20 arrondissement INSEE codes, we selected the street with the most distinct addresses with numeric house numbers, breaking ties by street name. We kept the first 25 addresses in house-number and suffix order. This puts nearby numbers in the same training pool and preserves the BAN spelling of suffixes and arrondissement names. [BAN source archive](https://adresse.data.gouv.fr/data/ban/adresses/2026-11-18/csv/adresses-75.csv.gz)
