<a href="https://digitaldisconnections.com/"><img src="Docs/whistle-coreml.svg" width="100%" alt="Digital Disconnections • Whistle Core ML • Private, on-device speech recognition"></a>

<p align="center">
  <a href="WhistleMac/"><strong>WhistleMac</strong></a> &nbsp; · &nbsp;
  <a href="#run-the-sample"><strong>Swift demos</strong></a> &nbsp; · &nbsp;
  <a href="https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.2.0/whistle-coreml-cq-v0.2.0.zip"><strong>Download v0.2 · 16.49 MB</strong></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/Xananthium/whistle-coreml">Hugging Face</a> &nbsp; · &nbsp;
  <a href="Results/">Benchmarks</a> &nbsp; · &nbsp;
  <a href="https://github.com/cactus-compute/cactus">Original project ↗</a>
</p>

# Private dictation for iPhone, iPad and Mac

Start speaking and watch the words appear. When you stop, Whistle checks the phrase again. You can edit the result or cancel to restore the text you had before.

[Digital Disconnections](https://github.com/Digital-Disconnections-LTD) converted [Cactus Compute’s Whistle](https://huggingface.co/Cactus-Compute/whistle) to Core ML. The Swift apps include the entire **20.45 MB** model. Recognition runs offline without an account, Python, a server or the Cactus runtime.

<p align="center">
  <img src="Docs/iphone.png" width="27%" alt="The iPhone sample with a text editor and recording button">
  &nbsp;&nbsp;
  <a href="WhistleMac/"><img src="Docs/whistlemac.png" width="65%" alt="WhistleMac with a completed local transcript"></a>
</p>
<p align="center"><sub>iPhone simulator and WhistleMac. The Mac example uses prerecorded speech.</sub></p>

## English and Spanish results

We used all **309** English and Latin American Spanish [FLEURS](https://huggingface.co/datasets/google/fleurs) test clips that fit the eight-second window. Each recording was transcribed separately with the language supplied.

| Language | Recordings | Reference words | Core ML word error | Original Whistle word error | Words omitted by Core ML |
|:--|--:|--:|--:|--:|--:|
| English (US) | 220 | 3,662 | **11.88%** | 11.61% | 36 (0.98%) |
| Spanish (Latin America) | 89 | 1,202 | **10.98%** | 11.31% | 18 (1.50%) |

**How to read those numbers.** For English, the Swift app’s default final decoder substituted 342 words, missed 36 and added 57. All 435 edits count toward word error rate. The 36 missing words are already included. These are short read-aloud recordings. Microphones, conversational speech and live segmentation can change the result.

[Detailed counts and reproduction instructions](Results/) · [CSV](Results/english-spanish.csv) · [Original runtime](https://github.com/cactus-compute/cactus/tree/v4.2.2)

German, French, Italian, Dutch and Polish are also supported.

## Run the sample

```sh
git clone https://github.com/Digital-Disconnections-LTD/whistle-coreml.git
cd whistle-coreml
open Whistle.xcodeproj
```

1. Choose **WhistleMobile** for iOS and iPadOS 18+ or **WhistleMac** for the small macOS 15+ demo. To run on your phone, select a signing team and unique bundle identifier.
2. Press **Run**. Choose your language or leave it on Automatic. Select **Start recording** and allow microphone access.
3. Speak when you see **Listening**. Stop to finish or cancel to discard the recording. On Mac, ⌘R toggles the demo while it has focus.

For the desktop app with a customizable global shortcut, push-to-talk, floating transcript, audio import and text export, open [**WhistleMac/WhistleMac.xcodeproj**](WhistleMac/) instead. Start with **⌃⌥Space**. Automatic copying is opt-in.

### Try the CLI

```sh
swiftc -O Swift/*.swift -o /tmp/whistle
say -v Samantha -o /tmp/whistle-example.aiff "Your voice stays on your device."
/tmp/whistle Models /tmp/whistle-example.aiff en cpu 3
```

The CLI reads up to eight seconds. The apps handle longer sessions in successive windows. The last argument selects the number of candidate transcripts. Use 1 for fast previews, 3 for the default final pass or 5 for a wider search. A wider search takes longer and can change the wording.

## Choose a model

**[CQ v0.2](Models/)** keeps the original 2-bit and 4-bit weight codes. The new encoder masks padding, the decoder shares audio features across candidates, and 16-bit attention caches reduce memory use. Use this release’s Swift code with both model packages. Earlier Swift code cannot supply the new inputs.

| Package | Unpacked | Use |
|:--|--:|:--|
| [CQ v0.2 · current](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.2.0/whistle-coreml-cq-v0.2.0.zip) | **20.45 MB** | Default in the Swift apps |
| [CQ v0.1](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-cq.zip) | 20.55 MB | Reproduce the original export |
| [INT4](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-int4.zip) · [LUT4](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-lut4.zip) | 28.33 · 31.99 MB | Compare blockwise and palette compression |
| [INT8](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-int8.zip) · [LUT6](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-lut6.zip) | 46.27 · 57.59 MB | Compare higher bit depths |
| [Mixed](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-mixed.zip) · [FP32](https://github.com/Digital-Disconnections-LTD/whistle-coreml/releases/download/v0.1.0/whistle-coreml-full.zip) | 79.96 · 152.02 MB | Study arithmetic precision |

All exports originate from the same deployed weights. Replace the entire Models directory to switch. Each ZIP includes a tokenizer, mel filters and packed lookup tables. [SHA-256 and exact sizes](Docs/downloads.json) · [Quantization comparison](Results/v0.1.md) · [Conversion guide](source/)

## How streaming works

[Recorder.swift](Demo/Recorder.swift) transcribes a bounded window about every 700 ms during speech. The apps highlight the changing end of the text until two consecutive previews agree. The final pass can correct any word in the current window. A pause provides a natural split. Continuous speech can still split at the eight-second boundary.

[Audio.swift](Swift/Audio.swift) builds log-mel features with Accelerate. [Whistle.swift](Swift/Whistle.swift) runs the two Core ML programs, performs packed token-history lookups and advances the decoder one token at a time. Keep the runner loaded between calls when memory permits.

The examples keep transcripts in memory. The copy buttons use the current device’s clipboard, where other apps can read the text. Exporting writes the file to the location you choose. Recognition has no analytics or remote fallback. We tested prerecorded audio on Apple silicon and built the iOS targets. Physical iPhone microphone performance, peak memory and sustained power consumption still need device measurements.

## Credits

[Whistle](https://huggingface.co/Cactus-Compute/whistle) and [Cactus](https://github.com/cactus-compute/cactus) by Cactus Compute. The [PyTorch port by mrfakename](https://huggingface.co/mrfakename/whistle-ONNX) made the conversion possible. This is an independent community project. [NOTICE](NOTICE) · [Apache 2.0](LICENSE)

<p align="center"><a href="https://digitaldisconnections.com/">Digital Disconnections</a> &nbsp; · &nbsp; <a href="https://github.com/Digital-Disconnections-LTD">Our projects</a> &nbsp; · &nbsp; <a href="https://github.com/Digital-Disconnections-LTD/whistle-coreml/issues">Report a result</a></p>
