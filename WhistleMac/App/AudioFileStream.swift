import AVFoundation
import Foundation

struct AudioFileStream: Sendable {
    /// Reports the fraction of audio read. The recorder may still be decoding the final phrase.
    static func open(_ url: URL, progress: @escaping @Sendable (Double) -> Void) -> AsyncThrowingStream<[Float], Error> {
        let reader = Reader(url: url)
        // Each pull performs at most one output conversion, even when recognition falls behind.
        return AsyncThrowingStream(unfolding: {
            try await reader.next(progress: progress)
        })
    }

    private actor Reader {
        let url: URL
        private var decoder: Decoder?
        private var finished = false

        init(url: URL) { self.url = url }

        func next(progress: @Sendable (Double) -> Void) throws -> [Float]? {
            guard !finished else { return nil }
            do {
                try Task.checkCancellation()
                let current = try decoder ?? Decoder(url: url)
                decoder = current
                let samples = try autoreleasepool { try current.read() }
                try Task.checkCancellation()
                if samples == nil {
                    finished = true
                    decoder = nil
                    progress(1)
                } else {
                    progress(min(0.999, Double(current.file.framePosition) / Double(current.length)))
                }
                return samples
            } catch {
                finished = true
                decoder = nil
                throw error
            }
        }
    }

    private struct FileError: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    // Confined to Reader. A dropped iterator also releases access when the stream goes away.
    private final class Decoder {
        let file: AVAudioFile
        let length: AVAudioFramePosition
        private let scopedURL: URL?
        private let converter: AVAudioConverter
        private let input: AVAudioPCMBuffer
        private let output: AVAudioPCMBuffer
        private var producedAudio = false

        init(url: URL) throws {
            guard url.isFileURL else { throw FileError("Choose a local audio file.") }
            scopedURL = url.startAccessingSecurityScopedResource() ? url : nil
            do {
                guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
                      let source = try? AVAudioFile(forReading: url)
                else { throw FileError("Cannot open this recording. Choose a readable, supported audio file.") }
                file = source
                length = source.length
                guard length > 0 else { throw FileError("This recording is empty.") }
                let format = source.processingFormat
                guard format.sampleRate > 0, format.channelCount > 0,
                      let mono = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
                      let converter = AVAudioConverter(from: format, to: mono),
                      let input = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8_192),
                      let output = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: 8_000)
                else { throw FileError("Cannot convert this recording to 16 kHz mono audio.") }
                converter.downmix = true
                self.converter = converter
                self.input = input
                self.output = output
            } catch {
                scopedURL?.stopAccessingSecurityScopedResource()
                throw error
            }
        }

        deinit {
            file.close()
            scopedURL?.stopAccessingSecurityScopedResource()
        }

        func read() throws -> [Float]? {
            var conversionError: NSError?
            var readFailed = false
            output.frameLength = 0
            let status = converter.convert(to: output, error: &conversionError) { [self] requested, state in
                // Signal EOF to drain the converter's trailing frames, including short final buffers.
                state.pointee = .endOfStream
                let remaining = length - file.framePosition
                guard remaining > 0, !Task.isCancelled else { return nil }
                do {
                    let count = min(requested, input.frameCapacity, AVAudioFrameCount(clamping: remaining))
                    try file.read(into: input, frameCount: count)
                } catch {
                    readFailed = true
                    return nil
                }
                guard input.frameLength > 0 else { return nil }
                state.pointee = .haveData
                return input
            }
            try Task.checkCancellation()
            guard !readFailed else { throw FileError("Could not read the recording. The file may be damaged.") }
            guard status != .error, conversionError == nil else { throw FileError("Audio conversion failed.") }
            if status == .endOfStream, output.frameLength == 0, producedAudio { return nil }
            guard output.frameLength > 0, let samples = output.floatChannelData?[0]
            else { throw FileError("Could not decode audio from this recording.") }
            let frames = UnsafeBufferPointer(start: samples, count: Int(output.frameLength))
            guard frames.allSatisfy(\.isFinite) else { throw FileError("The recording contains invalid audio samples.") }
            producedAudio = true
            return Array(frames)
        }
    }
}
