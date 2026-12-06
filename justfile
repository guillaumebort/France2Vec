set positional-arguments

export CARGO_PROFILE_DEV_DEBUG := env('CARGO_PROFILE_DEV_DEBUG', '0')

device := 'vulkan'
profile := 'release'
address_cli := 'cargo run --quiet --locked -p france2vec-address'

default:
    @just --list

# Train the encoder and build the search index. Pass training flags directly.
train-address *args:
    #!/bin/sh
    case {{quote(device)}} in
        cpu) vulkan= ;;
        vulkan) vulkan=1 ;;
        *) echo "device must be cpu or vulkan" >&2; exit 1 ;;
    esac
    case {{quote(profile)}} in
        release) release=1 ;;
        debug) release= ;;
        *) echo "profile must be release or debug" >&2; exit 1 ;;
    esac
    exec cargo run ${release:+--release} --locked -p france2vec-address ${vulkan:+--features=vulkan} --bin train-address -- "$@"

# Build or refresh the search index from a saved encoder.
index-address *args:
    @{{address_cli}} --bin index-address -- "$@"

# Search the address index. Omit --departement for the national catalogue.
search-address *args:
    @{{address_cli}} --bin search-address -- "$@"

# Score a query against one full address label.
score-address *args:
    @{{address_cli}} --bin score-address -- "$@"

# Evaluate the search rankings on repeatable queries.
evaluate-address *args:
    @{{address_cli}} --bin evaluate-address -- "$@"

# Generate training queries for one address. Pass BAN fields as named flags.
sample-address-queries *args:
    @{{address_cli}} --bin sample-address-queries -- "$@"
