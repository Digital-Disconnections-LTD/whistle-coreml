#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
fixture="${1:?provide the English test WAV}"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
swiftc -swift-version 6 -O WhistleMac/App/Shortcuts/*.swift WhistleMac/Tests/ShortcutChecks.swift -o "$build/hotkey"
"$build/hotkey"
swiftc -swift-version 6 -O WhistleMac/App/AudioFileStream.swift WhistleMac/Tests/AudioFileChecks.swift -o "$build/audio"
"$build/audio"
swiftc -swift-version 6 -O Swift/{Audio,Whistle}.swift Demo/{Recorder,Waveform}.swift \
  WhistleMac/App/{Studio,Workspace,Preferences,DictationPanel,AudioFileStream}.swift \
  WhistleMac/App/Shortcuts/*.swift WhistleMac/Tests/StudioChecks.swift -o "$build/studio"
"$build/studio" Models "$fixture"
