import Foundation
@main struct StreamCheck {
    @MainActor static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw WhistleError("Use StreamCheck en.wav Models") }
        let deadline = ContinuousClock.now + .seconds(90)
        func wait() async throws {
            guard ContinuousClock.now < deadline else { throw WhistleError("Stream check timed out") }
            try await Task.sleep(for: .milliseconds(10))
        }
        let sample = try WhistleAudio.read(URL(fileURLWithPath:CommandLine.arguments[1]))
        let directory = URL(fileURLWithPath:CommandLine.arguments[2])
        let recorder = Recorder(directory: directory)
        recorder.text = "Notes"
        let phrase = "Please send me the address when you get home. I will see you for dinner tonight."
        let (input,feed) = AsyncThrowingStream<[Float],Error>.makeStream()
        recorder.begin(input: input)
        while recorder.isBusy { try await wait() }
        precondition(recorder.isRecording)
        feed.yield(Array(sample.prefix(35000)))
        while recorder.text == "Notes" && recorder.isRecording { try await wait() }
        print("interim",recorder.text,recorder.level)
        precondition(recorder.level > 0)
        feed.yield(Array(sample.dropFirst(35000)) + Array(repeating:0,count:16000))
        feed.yield(sample)
        feed.finish()
        while recorder.isRecording || recorder.isBusy { try await wait() }
        print("final",recorder.text,recorder.error ?? "OK")
        let words = recorder.text.lowercased().split(whereSeparator: { !$0.isLetter })
        let expected = ("Notes " + phrase + " " + phrase).lowercased().split(whereSeparator: { !$0.isLetter })
        precondition(words == expected, "Recognition differs. Check the fixture voice and both segments.")
        let previous = recorder.text
        let (second,sink) = AsyncThrowingStream<[Float],Error>.makeStream()
        recorder.begin(input: second)
        sink.yield(sample)
        while recorder.text == previous { try await wait() }
        recorder.cancel()
        sink.finish()
        precondition(recorder.text == previous)
        let (third, silence) = AsyncThrowingStream<[Float],Error>.makeStream()
        recorder.begin(input: third)
        silence.yield(Array(repeating:0,count:150000))
        silence.finish()
        while recorder.isRecording || recorder.isBusy { try await wait() }
        precondition(recorder.text == previous && recorder.error == nil && recorder.level == 0)
        print("cancel, restart, silence OK")
    }
}
