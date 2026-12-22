# Rebuild the Core ML programs

Use an Apple silicon Mac and Python 3.12. Tested with macOS 27.2.1 and Xcode 27.3. The checked-in models and Swift examples do not require this Python environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r source/requirements.txt
mkdir -p build
base=https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07
curl -fLsS "$base/whistle.cact" -o build/whistle.cact
curl -fLsS "$base/checkpoints/whistle.safetensors" -o build/whistle.safetensors
python source/export.py build/whistle.cact build/whistle.safetensors build/mixed
python source/export_cq.py build/whistle.cact build/mixed build/cq
```

The converter checks both source hashes. The original checkpoint supplies parameter names and shapes. The deployed archive supplies the actual values. [wt.py](wt.py) adapts the [Whistle ONNX PyTorch port](https://huggingface.co/mrfakename/whistle-ONNX/tree/14fc92cb09ad5c271fe9a4ec4be70274790050d2/scripts) directly, without an intermediate ONNX graph.

For CQ, the pass finds the original rotated matrix behind each mixed-precision constant and verifies the counts of matched 2-bit and 4-bit entries. It stores packed indices, lookup tables and block scales in the Core ML graph. A normalized Walsh–Hadamard transform moves to each 128-wide activation group. Token lookups use the inverse rotation. The transform is symmetric and its own inverse. Two additional CQ2 lookup tables remain packed in engrams.cq2 for on-demand access in Swift. Keep coremltools pinned because this pass uses its internal MIL interfaces.

Selective FP16 is important. Pure FP16 produced uniform decoder scores with the CPU compute policy. The mixed export keeps normalization in FP32. Inputs and outputs use float32 except for token and position IDs, which use int32.

## Alternative formats

```sh
python source/export.py build/whistle.cact build/whistle.safetensors build/full --fp32
for n in 4 8; do
  python source/compress.py build/mixed "build/int$n" --bits "$n"
done
for n in 2 3 4 6; do
  python source/palette.py build/mixed "build/lut$n" --bits "$n"
done
```

Use LUT2 and LUT3 for research only. Both triggered repeated tokens in testing. The original CQ2 and CQ4 indices implement different quantization from the newly fitted palettes.

## Verify

```sh
bash source/fixtures.sh build/examples
python source/run.py build/cq build/examples/*.wav --lang from-file
python source/run.py build/cq build/examples/*.wav --lang from-file --reference build/whistle.cact build/whistle.safetensors
python source/profile_model.py build/cq build/examples/en.wav --units CPU_AND_NE
swiftc -O -swift-version 6 Swift/Audio.swift Swift/Whistle.swift Demo/Recorder.swift Tests/StreamCheck.swift -o build/check
build/check build/examples/en.wav build/cq
```

The fixture generator needs the named macOS voices. The stream check uses the Samantha English fixture. Voice revisions can alter wording. Core ML's compute plan reports preferred device placement and estimated cost. Those figures are predictions, independent of measured wall time.

For human recordings, see the [evaluation instructions](../Results/README.md). The optional native comparator links the [Cactus macOS arm64 library and header](https://huggingface.co/Cactus-Compute/cactus/tree/7a7cdaecce37d83bea9060a1b8be81daba02c00c/releases/4.2.2/macos-arm64). To run it, put cactus.h and libcactus.a in build/native, then compile with the command below. That library is used only for the external baseline.

```sh
clang++ -std=c++17 -O3 -Ibuild/native Benchmark/baseline.cpp build/native/libcactus.a -framework Accelerate -o build/compare
```
