import AppKit
import SwiftUI

@main struct StudioChecks {
    @MainActor static func main() async throws {
        let application = NSApplication.shared
        application.setActivationPolicy(.accessory)
        let args = CommandLine.arguments
        guard args.count == 3 else { throw WhistleError("Use StudioChecks MODEL_DIRECTORY ENGLISH_WAV") }
        let suite = "WhistleStudio.\(UUID())"
        let defaults = UserDefaults(suiteName: suite)!
        let pasteboard = NSPasteboard.withUniqueName()
        defer {
            defaults.removePersistentDomain(forName: suite)
            pasteboard.releaseGlobally()
        }
        let recorder = Recorder(directory: URL(fileURLWithPath: args[1]))
        let keys = GlobalShortcut(defaults: defaults)
        let studio = Studio(recorder: recorder, shortcut: keys, preferences: defaults, pasteboard: pasteboard)
        let audio = URL(fileURLWithPath: args[2])
        let sample = try WhistleAudio.read(audio)
        let deadline = ContinuousClock.now + .seconds(70)
        func awaitChange() async throws {
            guard ContinuousClock.now < deadline else { throw WhistleError("Operation timed out") }
            try await Task.sleep(for: .milliseconds(25))
        }
        precondition(!studio.copyOnStop && studio.showPanel && studio.width == 3)
        studio.language = "en"
        studio.copyOnStop = true
        recorder.text = "First note."
        let (stream, feed) = AsyncThrowingStream<[Float], Error>.makeStream()
        recorder.begin(input: stream)
        feed.yield(sample)
        while recorder.pending.isEmpty && studio.active { try await awaitChange() }
        precondition(!recorder.pending.isEmpty && recorder.text.hasPrefix("First note."))
        precondition(pasteboard.string(forType: .string) == nil)
        feed.finish()
        while studio.active { try await awaitChange() }
        let result = recorder.text
        guard result.localizedCaseInsensitiveContains("dinner"),
              let copy = pasteboard.string(forType: .string),
              !copy.contains("First note"), copy.contains("dinner") else {
            throw WhistleError("Recording or local clipboard behavior changed")
        }
        pasteboard.clearContents()
        studio.importAudio(audio)
        precondition(studio.importing)
        while studio.active { try await awaitChange() }
        precondition(recorder.text.count > result.count && pasteboard.string(forType: .string) == nil)
        let imported = recorder.text
        studio.importAudio(audio)
        studio.cancel()
        try await Task.sleep(for: .milliseconds(300))
        precondition(!studio.active && !studio.importing && recorder.text == imported)
        studio.importAudio(audio.deletingLastPathComponent().appendingPathComponent(UUID().uuidString))
        while studio.active { try await awaitChange() }
        precondition(recorder.error != nil && recorder.text == imported)
        precondition(Recorder.unsettled(previous: "Say hello to", current: "Say hello there") == "there")
        precondition(Recorder.unsettled(previous: "one two", current: "one two") == "")
        precondition(Recorder.unsettled(previous: "one two", current: "three") == "three")
        studio.terminate()
        print("Preview, two-pass agreement, final-only copy, import, cancellation and error recovery passed")
    }
}
