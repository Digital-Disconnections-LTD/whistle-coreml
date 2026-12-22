#!/bin/bash
set -euo pipefail
runs=${RUNS:-5}
policy=${POLICY:-cpu}
if (( $# < 2 )) || ! [[ $runs =~ ^[1-9][0-9]*$ ]]; then
    echo 'Usage: [RUNS=5] [POLICY=cpu|ne|all] Benchmark/run.sh AUDIO LABEL=MODEL_DIR ...' >&2
    exit 1
fi
audio=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
swiftc -O "$root"/Swift/{Whistle,Audio}.swift "$root/Benchmark/main.swift" -o "$work/bench"
for spec in "$@"; do
    label=${spec%%=*}
    source_dir=${spec#*=}
    [[ $label != "$spec" && $label =~ ^[[:alnum:]_-]+$ && -d $source_dir ]] || {
        echo 'Expected LABEL=MODEL_DIR' >&2
        exit 1
    }
    mkdir "$work/model-$label"
    "$work/bench" compile "$source_dir" "$work/model-$label" "$label"
done
for ((i=1; i<=runs; ++i)); do
    for spec in "$@"; do
        label=${spec%%=*}
        "$work/bench" "$work/model-$label" "$label" "$policy" "$audio" "$i"
    done
done
