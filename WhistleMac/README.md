<p align="center"><a href="../README.md">Whistle Core ML</a> &nbsp; · &nbsp; <a href="https://github.com/Digital-Disconnections-LTD">Digital Disconnections</a> &nbsp; · &nbsp; <a href="../Results/README.md">Measurements</a></p>

# WhistleMac

Dictate from a global shortcut, watch the words settle, then edit or paste. The model ships inside the app. Once you build it, speech recognition works offline.

<img src="../Docs/whistlemac.png" width="100%" alt="WhistleMac editor with a completed local transcript and controls to start dictation or import a file">

## Try it on Mac

From the root of a checkout, open `WhistleMac/WhistleMac.xcodeproj` in Xcode, select **WhistleMac**, and run on macOS 15 or later. The project shares source files and models with its parent directory. It has no Swift package dependencies. This is a source release. A Mac App Store build is still in development.

1. Click **Start dictation**. Allow microphone access when macOS asks. Speak when you see **Listening**.
2. Press **⌃⌥Space** from any app to start or finish. Open **Settings** with ⌘, to choose a different shortcut, disable it, or switch to hold-to-talk. A compact floating panel can show the current phrase without moving focus.
3. In **Settings**, enable **Copy new dictation when I stop** to paste the latest phrase with ⌘V. With this setting off, use the copy button in the editor. Closing the window leaves WhistleMac in the menu bar.
4. Use **Import audio** (⌘O) for a recording, or **Save Transcript** (⌘S) to write a UTF-8 text file. Cancel to restore the text you had before the current recording or import.

## What the blue text means

The preview runs about every 700 ms of incoming speech. Matching words at the start of two consecutive previews turn white. The newest words stay blue. A final pass can revise either part of the current phrase. The screenshots use a prerecorded voice. In this example the last words change from “dinner too” to “dinner tonight.”

<img src="../Docs/whistlemac-live.png" width="100%" alt="A live preview with the changing end of the sentence highlighted in blue">

**Balanced** compares up to three candidates at the end of a phrase. **Fast** chooses one. **Extended** uses five with length-normalized ranking. Choose a language when you know it. See the [English and Spanish comparison](../Results/README.md) for measured differences. Long recordings run in windows up to eight seconds. A sentence can split at a boundary.

## Privacy and permissions

- The app requests microphone access when you start recording. It has no network entitlements, remote recognizer, account, analytics SDK, or transcript archive.
- The menu bar and global shortcut use a registered key combination. WhistleMac does not request Accessibility or Input Monitoring. It never types into another app automatically.
- Audio passes through memory. File imports use the file you select and never trigger automatic copying. Preferences use local user defaults.
- The editor retains text in memory while the app runs. Clear removes the current text. Quit discards the editor contents. Copies and files you choose to create live outside that editor. Clipboard writes use [currentHostOnly](https://developer.apple.com/documentation/appkit/nspasteboard/contentsoptions/currenthostonly). Other apps on this Mac can read them. A file saved to a synced folder follows that folder’s sync settings.

## Development

Xcode 27.3 compiled a universal Release build. Local inference and the file tests ran on Apple silicon. Physical key delivery, microphone permissions, Bluetooth device changes, sandboxed file panels, Intel inference and App Store review still need validation. The generated project is checked in. Use XcodeGen inside this folder to regenerate it after changing `project.yml`.

From the repository root, after generating the [audio fixtures](../source/README.md), run the checks with `bash WhistleMac/Tests/run.sh build/examples/en.wav`. The test uses a separate pasteboard and temporary preferences. It does not record microphone input.

[Model credits](../NOTICE) · [Apache 2.0](../LICENSE) · [Report an issue](https://github.com/Digital-Disconnections-LTD/whistle-coreml/issues)
