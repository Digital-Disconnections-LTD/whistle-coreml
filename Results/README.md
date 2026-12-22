# Whistle Core ML results

The **20.55 MB release** (`cq`) made 915 word edits across 3,409 reference words on 224 short FLEURS clips. Its **26.84% word error rate** was close to the FP32 Core ML export (26.99%). Native Cactus scored better at 23.38% with the original audio and 23.56% with eight-second padding. Padding alone explains little of the observed gap. This sample is too small to rank close scores reliably.

## Nine Core ML exports

The release preserves Whistle’s original 2-bit and 4-bit weight codes. `full` uses FP32 operations and `mixed` uses selective FP16. The integer variants use blockwise linear weight quantization. The LUT variants fit new weight palettes. Replacing the original codes with a new 2-bit palette saved 1.69 MB but caused 205 clips to reach the decoder limit.

| Export | MB | Edits | WER | Matches / 224 | Limit hits |
|:--|--:|--:|--:|--:|--:|
| [cq](cq.csv) | 20.55 | 915 | 26.84% | 208 | 0 |
| [full](full.csv) | 152.02 | 920 | 26.99% | 224 | 0 |
| [mixed](mixed.csv) | 79.96 | 910 | 26.69% | 207 | 0 |
| [int8](int8.csv) | 46.27 | 915 | 26.84% | 200 | 0 |
| [int4](int4.csv) | 28.33 | 954 | 27.98% | 87 | 0 |
| [lut6](lut6.csv) | 57.59 | 936 | 27.46% | 122 | 1 |
| [lut4](lut4.csv) | 31.99 | 968 | 28.40% | 50 | 0 |
| [lut3](lut3.csv) | 24.73 | 1,275 | 37.40% | 20 | 5 |
| [lut2](lut2.csv) | 18.86 | 10,044 | 294.63% | 0 | 205 |

MB counts uncompressed files in both model packages plus the tokenizer, mel filters and engram tables, in decimal millions of bytes. [Summary CSV](summary.csv) includes exact bytes. Matches compare SHA-256 digests of complete text token sequences against `full` on the same clip, before text normalization. Agreement measures fidelity to that export, independent of correctness. A limit hit means no end token within 96 decoder steps. All outputs count toward WER, which can exceed 100% when a decoder inserts extra words.

## Word error rate by language (%)

Each column covers 32 human recordings. The two [native Cactus](https://github.com/cactus-compute/cactus/tree/v4.2.2) rows use the same Whistle checkpoint and language hints. [cactus](cactus.csv) uses original lengths and [padded](padded.csv) appends zeros to eight seconds, as the Core ML runner does.

| Runner | English | Spanish | German | French | Italian | Dutch | Polish | Pooled |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| cq | 11.70 | 10.00 | 21.92 | 37.65 | 19.67 | 35.02 | 51.49 | 26.84 |
| full | 11.70 | 10.00 | 22.31 | 37.65 | 19.67 | 35.80 | 51.24 | 26.99 |
| mixed | 11.32 | 10.00 | 21.92 | 37.65 | 19.67 | 34.44 | 51.49 | 26.69 |
| int8 | 11.70 | 10.00 | 21.92 | 38.31 | 19.67 | 34.24 | 51.49 | 26.84 |
| int4 | 12.45 | 10.95 | 23.29 | 40.30 | 20.84 | 36.38 | 50.49 | 27.98 |
| lut6 | 12.45 | 11.43 | 20.74 | 38.97 | 18.74 | 36.77 | 52.48 | 27.46 |
| lut4 | 12.83 | 10.48 | 23.29 | 40.46 | 20.14 | 38.33 | 51.98 | 28.40 |
| lut3 | 18.49 | 14.05 | 30.53 | 51.41 | 29.98 | 44.36 | 73.27 | 37.40 |
| lut2 | 297.17 | 327.14 | 212.13 | 236.48 | 247.54 | 467.70 | 278.22 | 294.63 |
| cactus | 9.81 | 8.81 | 18.98 | 31.34 | 18.74 | 32.10 | 43.81 | 23.38 |
| padded | 9.25 | 9.52 | 19.37 | 32.67 | 18.74 | 31.52 | 43.56 | 23.56 |

[Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) test splits are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For each of `en_us`, `es_419`, `de_de`, `fr_fr`, `it_it`, `nl_nl` and `pl_pl`, [evaluate.py](../source/evaluate.py) keeps clips with 320–128,000 samples at 16 kHz, sorts by SHA-256 of the UTF-8 filename and takes the first 32. The reports include derived scores and identifiers without audio or transcripts.

The Python Core ML runner uses CPU only, greedy decoding and a supplied language code. Both evaluators normalize references (test TSV column 3) and predictions to Unicode NFC, lowercase them and extract runs of letters and numbers. WER divides total word-level Levenshtein edits by total reference words, pooling counts across clips. This tests short, known-language speech. It does not measure language identification or continuous dictation.

## Swift performance on Apple M1 Ultra

[Native trials](../Benchmark/results/variants.jsonl) use a separate 4.177625-second synthetic English clip with automatic language detection on macOS 27.2.1, Swift 6.4.4, CPU only. Each export ran in five fresh processes, interleaved by round. All 45 pairs were stable, with 20 text tokens and no limit hits.

| Export | First load (s) | Median load (ms) | Cold (ms) | Warm (ms) | Warm RTF | Peak RSS (MiB) |
|:--|--:|--:|--:|--:|--:|--:|
| cq | 4.04 | 25.05 | 92.26 | 76.19 | 0.01824 | 140.8 |
| full | 1.84 | 20.22 | 119.14 | 101.97 | 0.02441 | 196.1 |
| mixed | 3.10 | 17.86 | 83.61 | 73.02 | 0.01748 | 119.8 |
| int8 | 3.25 | 21.37 | 83.31 | 69.74 | 0.01669 | 120.1 |
| int4 | 3.31 | 23.91 | 89.41 | 73.53 | 0.01760 | 140.4 |
| lut6 | 6.03 | 286.10 | 195.97 | 144.96 | 0.03470 | 310.5 |
| lut4 | 5.22 | 263.39 | 190.16 | 138.99 | 0.03327 | 309.9 |
| lut3 | 5.20 | 292.95 | 222.68 | 161.82 | 0.03874 | 309.8 |
| lut2 | 5.03 | 260.61 | 209.87 | 150.89 | 0.03612 | 313.4 |

First load is one observation. Other columns are medians, including the first trial. System caches stay enabled. Cold and warm time the first and second transcriptions after loading, excluding compilation and audio I/O. Warm real-time factor divides elapsed time by actual clip duration. RSS measures each process’s peak resident memory. See the [benchmark procedure](../Benchmark/README.md) for the clip recipe and compute policies. Its separate policy comparison uses different trials.

## Reproduce

Use the [conversion scripts](../source/) to build the variants. Set `models` to a directory containing the nine exports under the names above. The evaluation uses [Cactus Compute’s Whistle](https://huggingface.co/Cactus-Compute/whistle) under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).

```sh
# From the repository root, validate the bundled reports and recalculate the summary.
python3 source/summarize.py "$models" > regenerated.csv
diff -u Results/summary.csv regenerated.csv

# To rescore the release, set data to a local directory for the FLEURS downloads.
bash source/fetch_fleurs.sh "$data"
python3 source/evaluate.py "$data" --prepare
python3 source/evaluate.py "$data" --models Models --out "$data/cq.csv"

# For the native comparison, compile Benchmark/baseline.cpp against Cactus v4.2.2.
# Set baseline to the executable and cact to the original whistle.cact archive.
python3 source/baseline.py "$data" "$baseline" "$cact" "$data/cactus.csv"
python3 source/baseline.py "$data" "$baseline" "$cact" "$data/padded.csv" --pad

# Set clip to the en.wav generated by the benchmark procedure.
bash Benchmark/run.sh "$clip" cq="$models/cq" mixed="$models/mixed" int8="$models/int8" int4="$models/int4" \
  lut6="$models/lut6" lut4="$models/lut4" lut3="$models/lut3" lut2="$models/lut2" full="$models/full"
```
