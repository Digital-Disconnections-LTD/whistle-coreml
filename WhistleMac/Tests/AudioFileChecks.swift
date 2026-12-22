import AVFoundation
import Foundation
import Synchronization

// swiftc -swift-version 6 App/AudioFileStream.swift Tests/AudioFileChecks.swift -o /tmp/AudioFileChecks
@main
struct AudioFileChecks {
    static func main() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }

        let invalid = directory.appendingPathComponent("invalid.wav")
        await expectRejection(URL(string: "data:audio/wav;base64,AA==")!)
        await expectRejection(directory)
        await expectRejection(invalid)
        try Data("invalid".utf8).write(to: invalid)
        await expectRejection(invalid)
        try synthesize(invalid, rate: 16_000, channels: 1, frames: 0)
        await expectRejection(invalid)

        try synthesize(invalid, rate: 16_000, channels: 1, frames: 800, amplitude: .nan)
        await expectRejection(invalid)

        let mono = directory.appendingPathComponent("mono.wav")
        try synthesize(mono, rate: 16_000, channels: 1, frames: 16_001)
        try await verify(mono, expected: 16_001)
        let stereo = directory.appendingPathComponent("stereo.wav")
        try synthesize(stereo, rate: 48_000, channels: 2, frames: 486_000)
        try await verify(stereo, expected: 162_000)
        try await verifyCancellation(stereo)
        let lowRate = directory.appendingPathComponent("low.wav")
        try synthesize(lowRate, rate: 8_000, channels: 1, frames: 800)
        try await verify(lowRate, expected: 1_600)
        let aac = directory.appendingPathComponent("recording.m4a")
        try synthesize(aac, rate: 44_100, channels: 2, frames: 132_300)
        try await verify(aac, expected: 48_000)
        print("Audio file validation, WAV and AAC resampling, stereo downmix, streaming past 8 s and cancellation passed.")
    }

    static func synthesize(_ url: URL, rate: Int, channels: Int, frames: Int, amplitude: Double = 0.5) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: UInt32(channels))!
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        if url.pathExtension == "m4a" {
            settings = [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: rate, AVNumberOfChannelsKey: channels]
        }
        let file = try AVAudioFile(forWriting: url, settings: settings)
        defer { file.close() }
        guard frames > 0 else { return }
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(frames))!
        buffer.frameLength = buffer.frameCapacity
        for index in 0..<frames {
            let tone = Float(amplitude * sin(2 * Double.pi * 440 * Double(index) / Double(rate)))
            // Alternate channels so selecting only the left or right loses half the clip.
            for channel in 0..<channels {
                buffer.floatChannelData![channel][index] = index * channels / frames == channel ? tone : 0
            }
        }
        try file.write(from: buffer)
    }

    static func expectRejection(_ url: URL) async {
        do {
            for try await _ in AudioFileStream.open(url, progress: { _ in }) { preconditionFailure() }
            preconditionFailure("Invalid input succeeded")
        } catch {
            precondition(!error.localizedDescription.isEmpty)
        }
    }

    static func verify(_ url: URL, expected: Int) async throws {
        let updates = Mutex<[Double]>([])
        let stream = AudioFileStream.open(url) { value in updates.withLock { $0.append(value) } }
        var count = 0
        var chunks = 0
        for try await chunk in stream {
            precondition((1...8_000).contains(chunk.count))
            precondition(chunk.allSatisfy(\.isFinite) && (chunk.count < 100 || chunk.contains { abs($0) > 0.1 }))
            count += chunk.count
            chunks += 1
            if chunks == 1, expected > 8_000 {
                try await Task.sleep(for: .milliseconds(30))
                precondition(updates.withLock { $0.count == 1 && $0[0] < 1 }, "Read ahead of demand")
            }
        }
        precondition(count == expected, "Received \(count) samples, expected \(expected)")
        let values = updates.withLock { $0 }
        precondition(values.count == chunks + 1 && values.last == 1 && values == values.sorted())
    }

    static func verifyCancellation(_ url: URL) async throws {
        try await Task {
            var chunks = 0
            do {
                for try await _ in AudioFileStream.open(url, progress: { _ in }) {
                    chunks += 1
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            } catch is CancellationError {}
            precondition(chunks == 1, "Stream kept reading after cancellation")
        }.value
    }
}
