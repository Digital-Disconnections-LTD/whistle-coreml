# Native Whistle benchmark

Run from the repository root on Apple silicon with Xcode Command Line Tools installed. The benchmark builds the same Swift audio and transcription code as the CLI with `swiftc -O`. Supply a mono 16 kHz WAV up to eight seconds long, or generate the test clip with the macOS Samantha voice.

```sh
dir=$(mktemp -d)
say -v Samantha -o "$dir/en.aiff" 'Please send me the address when you get home. I will see you for dinner tonight.'
afconvert -f WAVE -d LEI16@16000 -c 1 "$dir/en.aiff" "$dir/en.wav"
bash Benchmark/run.sh "$dir/en.wav" mixed=build/mixed > cpu.jsonl
POLICY=ne bash Benchmark/run.sh "$dir/en.wav" mixed=build/mixed > ne.jsonl
POLICY=all bash Benchmark/run.sh "$dir/en.wav" mixed=build/mixed > all.jsonl
```

For comparisons, pass additional labeled directories containing the same asset names as Models. For example, after generating the alternatives using [the conversion instructions](../source/README.md), run

```sh
RUNS=5 bash Benchmark/run.sh "$dir/en.wav" mixed=build/mixed int4=build/int4 int8=build/int8 full=build/full > comparison.jsonl
```

## What the numbers include

- Each invocation compiles each variant once. Compile time sums the two Core ML package compilation calls. It excludes Swift compilation and copying files. The temporary compiled models are reused for every trial.
- Each round runs the variants in argument order, each in a fresh process. Load time covers the Swift runner's initialization, including auxiliary files and Core ML model loading. System caches remain enabled. The first observed load can cost much more than subsequent loads.
- Cold and warm measure the first and second calls to `transcribe` on the same runner. Both include mel features, encoder, autoregressive decoding, automatic language detection and text assembly. Reading and converting the audio, model loading and JSON output are outside both timers.
- Warm real-time factor (RTF) divides the warm call's wall time by the actual sample count divided by 16,000. The model pads internally to eight seconds. Smaller RTF means faster transcription.
- Peak RSS is the process high-water mark from macOS `getrusage` after both calls. It includes audio and model loading. Compilation runs separately. Accelerator and system service memory may fall outside process RSS.
- JSON Lines records include the input basename, language, token count, whether the two calls returned identical token IDs and language, and whether either hit the context limit. Check these before comparing timings.

## Apple M1 Ultra measurements

macOS 27.2.1 (26B131), Swift 6.4.4, arm64. The synthetic English clip contained 66,842 samples (4.177625 s). Both calls produced 20 text tokens and matched within every pair, with no truncations. Voice versions and system activity may change results.

Each row covers five fresh processes. Compile and first load are single observations. The remaining columns are medians across all five trials, including the first. RSS is the median of the five process peaks.

| Variant | Core ML policy | Compile (s) | First load (s) | Load (ms) | Cold (ms) | Warm (ms) | Warm RTF | RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | CPU only | 0.842 | 3.724 | 13.19 | 72.35 | 63.71 | 0.01525 | 119.94 |
| int4 | CPU only | 0.763 | 3.383 | 16.60 | 74.88 | 67.15 | 0.01607 | 135.55 |
| int8 | CPU only | 0.784 | 3.361 | 11.81 | 74.71 | 64.85 | 0.01552 | 120.73 |
| full | CPU only | 0.884 | 1.812 | 12.22 | 102.42 | 89.12 | 0.02133 | 196.47 |
| mixed | CPU + Neural Engine | 0.843 | 10.016 | 299.15 | 471.39 | 248.63 | 0.05951 | 201.61 |
| mixed | All | 0.741 | 5.631 | 303.34 | 1936.20 | 386.32 | 0.09247 | 4015.13 |

The mixed CPU-only model had the lowest median warm latency on this clip. The two integer weight variants were within 4 ms. Allowing the Neural Engine or all devices increased median latency on this workload. These policies specify which compute devices Core ML can use. Actual operation placement is up to Core ML. A single short clip cannot establish accuracy or predict performance on other hardware.

Raw observations are in [cpu.jsonl](results/cpu.jsonl), [ne.jsonl](results/ne.jsonl) and [all.jsonl](results/all.jsonl).
