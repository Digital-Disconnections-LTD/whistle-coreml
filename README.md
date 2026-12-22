<a href="https://digitaldisconnections.com/"><img src="Docs/whistle-coreml.svg" width="100%" alt="Digital Disconnections • Whistle Core ML • Private, on-device speech recognition"></a>

<p align="center">
  <a href="#run-the-sample"><strong>Run the Swift demo</strong></a> &nbsp; · &nbsp;
  <a href="https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-cq.zip"><strong>Download CQ · 16.51 MB</strong></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/Xananthium/whistle-coreml">Hugging Face</a> &nbsp; · &nbsp;
  <a href="Results/README.md">Benchmarks</a> &nbsp; · &nbsp;
  <a href="https://github.com/cactus-compute/cactus">Original project ↗</a>
</p>

# Private speech recognition for iPhone, iPad and Mac

Type a few words, press **Start recording**, and watch the transcript take shape. Stop to edit the result, or cancel to return to what you typed. Your audio stays on your device.

[Digital Disconnections](https://github.com/Digital-Disconnections-LTD) converted [Cactus Compute’s Whistle](https://huggingface.co/Cactus-Compute/whistle) to Core ML. The Swift sample includes everything needed for local inference. It runs offline without an account, a server, Python or the Cactus runtime.

<p align="center">
  <img src="Docs/iphone.png" width="27%" alt="iPhone sample with language selection, text editor and Start recording button">
  &nbsp;&nbsp;
  <img src="Docs/mac.png" width="62%" alt="The macOS Swift view showing an interim transcript generated locally from a prerecorded phrase">
</p>

<p align="center"><sub>iPhone simulator and native Mac view. The preview uses prerecorded speech.</sub></p>

## Run the sample

```sh
git clone https://github.com/Digital-Disconnections-LTD/whistle-coreml.git
cd whistle-coreml
open Whistle.xcodeproj
```

1. Select **WhistleMac** for macOS 15+ or **WhistleMobile** for iOS and iPadOS 18+. To run on your phone, select your signing team and a unique bundle identifier.
2. Press **Run**. Leave the language on Automatic or select English, Spanish, German, French, Italian, Dutch or Polish.
3. Start recording and grant microphone access. After the model loads, speak into the microphone. Press **Stop recording** to finish. On Mac, ⌘R toggles recording inside the running app.

The included [20.55 MB model](Models/) is ready to use. The sample keeps the transcript in memory. Copying text writes to the system clipboard. The Mac sample is sandboxed without network entitlements. The app has no analytics or cloud recognition path.

**Try a file from Terminal** on an Apple silicon Mac with Xcode installed.

```sh
swiftc -O Swift/*.swift -o /tmp/whistle
say -v Samantha -o /tmp/whistle-example.aiff "Your voice stays on your device."
/tmp/whistle Models /tmp/whistle-example.aiff en
```

The CLI reads the first eight seconds. The app handles longer sessions in successive windows. The runner returns the language, text, token IDs and a flag if decoding hit its token limit.

## Choose a model

**Start with CQ.** It keeps the original 2-bit and 4-bit weight codes. We tried replacing them with a new 2-bit palette to save 1.69 MB. That version reached the decoder limit on 205 of 224 recordings. We published the measurements and converter for that experiment and left it out of the downloads.

| Download | Unpacked | Word error rate ↓ | Warm inference ↓ |
|:--|--:|--:|--:|
| **[CQ · original codes](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-cq.zip)** | **20.55 MB** | 26.84% | 76 ms |
| [INT4 · blockwise](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-int4.zip) | 28.33 MB | 27.98% | 74 ms |
| [LUT4 · palette](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-lut4.zip) | 31.99 MB | 28.40% | 139 ms |
| [INT8 · blockwise](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-int8.zip) | 46.27 MB | 26.84% | 70 ms |
| [LUT6 · palette](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-lut6.zip) | 57.59 MB | 27.46% | 145 ms |
| [Mixed · selective FP16](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-mixed.zip) | 79.96 MB | 26.69% | 73 ms |
| [Full · FP32 operations](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-full.zip) | 152.02 MB | 26.99% | 102 ms |

Every download includes two ML packages, the tokenizer, mel filters and packed lookup tables. Replace the entire Models directory to switch versions. All exports originate from the same deployed weights. FP32 describes the arithmetic used after dequantization.

**Accuracy.** We compared 32 short [FLEURS](https://huggingface.co/datasets/google/fleurs) recordings per language, with language hints. CQ scored 11.70% English and 10.00% Spanish. Across all seven languages it scored 26.84%, compared with 23.38% using the original Cactus runtime. Errors varied widely by language, reaching 51.49% for Polish. Review the transcript before relying on it.

**Speed.** Timings are medians of five warm transcriptions of a separate 4.18-second English clip on an M1 Ultra, using Core ML on the CPU. They exclude compilation, loading and file I/O. The first observed CQ load took 4.04 seconds. CPU-only was fastest in our [compute policy comparison](Benchmark/README.md) with the mixed model. Measure on your target hardware. A 20.55 MB model can use much more than 20.55 MB in memory.

[Results by language and memory use](Results/README.md) · [CSV](Results/summary.csv) · [SHA-256 and sizes](Docs/downloads.json) · [Release files](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/tag/v0.1.0)

## Under the hood

- [Audio.swift](Swift/Audio.swift) converts mono 16 kHz samples to 800 frames of normalized log-mel features using Accelerate.
- [Whistle.swift](Swift/Whistle.swift) runs the encoder, performs host-side lookup of packed token-history features and advances the decoder one token at a time. Keep the runner loaded between calls.
- [Recorder.swift](Demo/Recorder.swift) updates a provisional transcript about every 700 ms of incoming speech, then replaces it as more context arrives. It commits near a pause after five seconds or at the eight-second boundary. Words can split across boundaries. Background noise can trigger false text.
- [The exporter](source/README.md) moves a 128-wide rotation to the input of each projection so Core ML can keep the trained quantization codes. The [benchmark harness](Benchmark/) and [stream check](Tests/StreamCheck.swift) run locally.

Tested with recorded audio on macOS. Both sample targets compile in Xcode 27.3. The iPhone simulator UI was checked. Physical-device microphone capture, sustained power consumption and memory use still need testing.

## Credits

[Original Whistle model](https://huggingface.co/Cactus-Compute/whistle) and [Cactus project](https://github.com/cactus-compute/cactus) by Cactus Compute. The [PyTorch implementation by mrfakename](https://huggingface.co/mrfakename/whistle-ONNX) made direct conversion possible. This is an independent community port. See [NOTICE](NOTICE) and [Apache 2.0](LICENSE).

<p align="center"><a href="https://digitaldisconnections.com/">Digital Disconnections</a> &nbsp; · &nbsp; <a href="https://github.com/Digital-Disconnections-LTD">Our projects</a> &nbsp; · &nbsp; <a href="https://github.com/Digital-Disconnections-LTD/whistle-coreml/issues">Report a result</a></p>
