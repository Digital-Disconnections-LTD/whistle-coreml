#!/bin/bash
# Download the test splits, never part of the release.
set -euo pipefail
dir="${1:?provide a data directory}"
mkdir -p "$dir"
base=https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data
fetch() {
    if [[ ! -s "$2" ]]; then
        curl --retry 3 -fLsS "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
langs=(en_us es_419)
if [[ "${2:-}" != "--bilingual" ]]; then langs+=(de_de fr_fr it_it nl_nl pl_pl); fi
for lang in "${langs[@]}"; do
    fetch "$base/$lang/test.tsv" "$dir/$lang.tsv"
    fetch "$base/$lang/audio/test.tar.gz" "$dir/$lang-full.tar.gz"
done
