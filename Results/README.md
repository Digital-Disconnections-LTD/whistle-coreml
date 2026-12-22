# English and Spanish · Whistle Core ML v0.2

We transcribed 309 recordings containing 4,864 reference words. In the default Swift configuration, **36 of 3,662 English words** and **18 of 1,202 Spanish words** were omitted. Substitutions were the most frequent error.

| Language | Runner | Replaced | Missing | Extra | Word error rate | Omission rate |
|:--|:--|--:|--:|--:|--:|--:|
| English | Original Whistle · Cactus 4.2.2 | 332 | 37 | 56 | 11.61% | 1.01% |
| English | Swift · 1 | 402 | 48 | 65 | 14.06% | 1.31% |
| English | **Swift · 3** | **342** | **36** | **57** | **11.88%** | **0.98%** |
| English | Swift · 5 | 334 | 36 | 57 | 11.66% | 0.98% |
| Spanish | Original Whistle · Cactus 4.2.2 | 104 | 19 | 13 | 11.31% | 1.58% |
| Spanish | Swift · 1 | 105 | 18 | 16 | 11.56% | 1.50% |
| Spanish | **Swift · 3** | **101** | **18** | **13** | **10.98%** | **1.50%** |
| Spanish | Swift · 5 | 105 | 19 | 11 | 11.23% | 1.58% |

Word error rate (WER) divides the total replacements, missing words and extra words by the number of reference words. Omission rate counts only missing words, using the same denominator. The English default has 435 edits, including its 36 omissions. The original runtime and Swift use the same deployed Whistle weights. Differences of a few edits on this sample provide little evidence of an advantage in general use.

[Aggregate CSV](english-spanish.csv) · [Greedy](en-es-greedy.csv) · [Beam 3](en-es-beam3.csv) · [Beam 5](en-es-beam5.csv) · [Archived v0.1 quantization study](v0.1.md)

## Data and limits

The [FLEURS test split](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) supplied all US English and Latin American Spanish clips from 320 to 128,000 samples at 16 kHz. That gives 220 English clips and 89 Spanish clips, with 2,035 seconds of audio in total. Different readers can share a prompt. Each clip ran once per configuration, at its actual duration with the language supplied. The original runtime used the same audio with no extra padding.

We optimized against these recordings, including clips from earlier experiments. This is a development comparison. It does not estimate spontaneous conversation, automatic language detection, live partials, keyboard microphone capture, or long-form dictation. German, French, Italian, Dutch and Polish are also supported.

The scorer applies Unicode NFC, lowercases, then extracts alphanumeric runs from the transcript and column 3 of the original TSV. Numbers and names can count as different even if they sound alike. We align each recording independently with JiWER 4.0.0 / RapidFuzz 4.0.1 and pool edit counts. Different alignments can move errors between categories. Do not compare these scores directly with a benchmark using a different normalizer.

## Decoder and memory

**Swift 1** selects the most likely next token. **Swift 3** keeps up to three paths and prunes any more than three natural-log units below the best cumulative score. **Swift 5** keeps completed sequences separately and ranks them by mean log probability per text token. Cactus [describes five beams with length normalization](https://cactuscompute.com/blog/whistle#the-model). Our implementation is independent. All three modes share encoder projections across candidates.

On an M1 Ultra running CPU-only Core ML, median times for one full recording were 85 ms for greedy and 173 ms for width 3 in one pass, then 84 ms for greedy and 314 ms for width 5 in a second pass. On each clip, greedy ran first. These include feature extraction and inference, excluding model load and file I/O. Width 5 saved five edits across both languages, but added three Spanish errors. The apps default to width 3 for final text.

The 20.45 MB package size describes files on disk. With three paths, switching both attention caches from float32 to float16 reduces their maximum combined storage from 4,931,584 to 2,465,792 bytes. A controlled comparison before the final normalization change measured the following median peak process footprints. Each used five fresh processes and 30 repetitions of `en_us-10335587906469246566.wav` with cached model preparation.

| Cache type | Greedy | Width 3 | First model load in a fresh directory |
|:--|--:|--:|--:|
| Float32 | 60.94 MiB | 61.77 MiB | 114.09 MiB |
| Float16 | 55.11 MiB | 54.84 MiB | 115.97 MiB |

First-load measurements used five separate directory copies. Lower cache memory did not reduce the cost of first-time specialization. One fresh-directory run of the **final** release peaked at 111.14 MiB and used 33.64 MiB after 30 width-3 passes. These are macOS process footprints, including runtime overhead. The iPhone keyboard needs its own measurements.

## What changed inside the model

The [training code](https://github.com/cactus-compute/cactus/blob/v4.4.0/cactus/model/whistle.py) excludes artificial padding during feature normalization, convolution and attention. The new model masks these positions while retaining a fixed eight-second maximum. [Cactus’s routing operation](https://github.com/cactus-compute/cactus/blob/v4.4.0/cactus/model/architecture.py#L105-L110) repeatedly normalizes a 4 × 4 matrix across rows and columns. The conversion now keeps the first row normalization in log space. Premature clipping of tiny columns previously distorted the result. [Numerical regression test](../source/check_sinkhorn.py)

On the bilingual comparison, the previous unmasked CQ model with the new width-3 search had 561 edits. Adding masks produced 572 and correcting the normalization brought that to 567. We retained the masks for fidelity to the model’s actual-length inputs and for live previews. We observed the same greedy and width-3 token sequences with half and full cache precision on the final model. Simulating int8 activations in two alternative exports produced 576 and 580 width-3 edits before the normalization fix, so we left those changes out.

## Reproduce

Start from the repository root with the environment in the [conversion guide](../source/README.md). The included Swift models need no conversion. To score the original engine too, compile the optional original-runtime comparator described there.

```sh
mkdir -p build/results
bash source/fetch_fleurs.sh build/fleurs --bilingual
python source/prepare_bilingual.py build/fleurs build/bilingual
swiftc -O -swift-version 6 Swift/Audio.swift Swift/Whistle.swift Tests/Evaluate.swift -o build/Evaluate
for width in 3 5; do
  build/Evaluate Models build/bilingual "$width" > "build/results/width$width.jsonl"
  python source/score_swift.py build/bilingual "build/results/width$width.jsonl" --models Models --out build/results
done
python source/score_bilingual.py build/bilingual Models build/results/english-spanish.csv \
  build/results/width3.jsonl build/results/width5.jsonl --original build/compare build/whistle.cact
diff Results/english-spanish.csv build/results/english-spanish.csv
```

Omit `--original build/compare build/whistle.cact` and the final diff to run only Swift. Predictions can differ with Core ML versions, compute units and hardware.

```sh
mkdir -p build/compiled
for model in Encoder Decoder; do
  xcrun coremlcompiler compile "Models/$model.mlpackage" build/compiled
done
cp Models/{engrams.cq2,mel.f32,tokenizer.json} build/compiled/
swiftc -O -swift-version 6 Swift/Audio.swift Swift/Whistle.swift Tests/MemoryCheck.swift -o build/MemoryCheck
build/MemoryCheck build/compiled build/bilingual/selected/en_us-10335587906469246566.wav 3 30
```

FLEURS by Alexis Conneau et al. (2022) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We publish the scores, clip identifiers and token digests. Audio and reference transcripts stay outside the repository.
