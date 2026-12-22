import AVFoundation
import Foundation
import Observation

private actor SpeechModel {
    private var model: Whistle?

    func prepare(directory: URL) throws {
        if model == nil { model = try Whistle(directory: directory, computeUnits: .cpuOnly) }
    }

    func decode(_ samples: [Float], language: String) throws -> String {
        try Task.checkCancellation()
        guard let model else { throw WhistleError("Speech model unavailable.") }
        return try autoreleasepool {
            try model.transcribe(samples, language: language).text
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }
}

// The tap owns the converter. Only copied mono samples cross to the consumer.
private enum Microphone {
    typealias Stream = AsyncThrowingStream<[Float], Error>

    static func install(on node: AVAudioInputNode, into sink: Stream.Continuation) throws {
        let format = node.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0,
              let mono = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
              let converter = AVAudioConverter(from: format, to: mono)
        else { throw WhistleError("No compatible microphone input is available.") }
        converter.downmix = true
        // The input node invokes one tap serially. Its converter is never
        // touched by UI code or a second recording.
        let process: @Sendable (AVAudioPCMBuffer) -> Void = { buffer in
            let capacity = ceil(Double(buffer.frameLength) * 16000 / format.sampleRate) + 64
            guard let output = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: AVAudioFrameCount(capacity)) else {
                sink.finish(throwing: WhistleError("Could not allocate an audio buffer."))
                return
            }
            var supplied = false
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, state in
                if supplied { state.pointee = .noDataNow; return nil }
                supplied = true
                state.pointee = .haveData
                return buffer
            }
            if status == .error {
                sink.finish(throwing: error ?? WhistleError("Microphone conversion failed."))
            } else if output.frameLength > 0, let samples = output.floatChannelData?[0] {
                let chunk = Array(UnsafeBufferPointer(start: samples, count: Int(output.frameLength)))
                if case .dropped = sink.yield(chunk) {
                    sink.finish(throwing: WhistleError("Recording fell behind. Try a shorter phrase."))
                }
            }
        }
        #if compiler(>=6.4)
        if #available(iOS 27, macOS 27, *) {
            try node.installAudioTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                process(AVAudioPCMBuffer(copying: buffer))
            }
        } else {
            node.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in process(buffer) }
        }
        #else
        node.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in process(buffer) }
        #endif
    }
}

@MainActor @Observable
final class Recorder {
    private(set) var isRecording = false
    private(set) var isBusy = false
    private(set) var level: Float = 0
    private(set) var status = "Ready"
    var text = ""
    var language = "auto"
    var error: String?

    private let model = SpeechModel()
    private let directory: URL
    @ObservationIgnored private var engine: AVAudioEngine?
    @ObservationIgnored private var observers = [NSObjectProtocol]()
    @ObservationIgnored private var session: Task<Void, Never>?
    @ObservationIgnored private var sink: Microphone.Stream.Continuation?
    @ObservationIgnored private var original = ""
    #if os(iOS)
    @ObservationIgnored private var audioSessionActive = false
    #endif

    init(directory: URL = Bundle.main.resourceURL ?? Bundle.main.bundleURL) {
        self.directory = directory
    }

    func toggle() {
        guard !isBusy else { return }
        if isRecording {
            finish()
        } else {
            begin(input: nil)
        }
    }

    func cancel() {
        guard let session else { return }
        session.cancel()
        stopInput()
        text = original
        reset()
    }

    // Allows exercising the same streaming path with 16 kHz PCM and no microphone.
    func begin(input: AsyncThrowingStream<[Float], Error>?) {
        guard session == nil else { return }
        original = text
        error = nil
        isBusy = true
        status = "Preparing…"
        let selected = language
        session = Task {
            do {
                if input == nil {
                    let allowed = await AVAudioApplication.requestRecordPermission()
                    try Task.checkCancellation()
                    guard allowed else {
                        throw WhistleError("Allow microphone access in Settings to record speech.")
                    }
                }
                try await model.prepare(directory: directory)
                try Task.checkCancellation()
                let stream = try input ?? startInput()
                isBusy = false
                isRecording = true
                status = "Listening"
                try await consume(stream, language: selected)
                try Task.checkCancellation()
            } catch {
                guard !Task.isCancelled else { return }
                self.error = error.localizedDescription
            }
            stopInput()
            reset()
        }
    }

    private func reset() {
        original = ""
        session = nil
        level = 0
        isRecording = false
        isBusy = false
        status = "Ready"
    }

    private func finish() {
        guard isRecording else { return }
        isRecording = false
        isBusy = true
        level = 0
        status = "Finishing…"
        stopInput()
    }

    private func startInput() throws -> Microphone.Stream {
        #if os(iOS)
        let audio = AVAudioSession.sharedInstance()
        try audio.setCategory(.record, mode: .measurement)
        try audio.setActive(true)
        audioSessionActive = true
        #endif
        let engine = AVAudioEngine()
        let (stream, continuation) = Microphone.Stream.makeStream(bufferingPolicy: .bufferingOldest(256))
        try Microphone.install(on: engine.inputNode, into: continuation)
        self.engine = engine
        sink = continuation
        observe(.AVAudioEngineConfigurationChange, object: engine)
        #if os(iOS)
        observe(AVAudioSession.interruptionNotification, object: audio)
        #endif
        engine.prepare()
        try engine.start()
        return stream
    }

    private func observe(_ name: Notification.Name, object: AnyObject) {
        let token = NotificationCenter.default.addObserver(forName: name, object: object, queue: .main) {
            [weak self, weak engine] _ in
            Task { @MainActor in
                guard let self, let engine, self.engine === engine, self.isRecording else { return }
                self.error = "Recording stopped because the audio input changed or was interrupted."
                self.finish()
            }
        }
        observers.append(token)
    }

    private func stopInput() {
        for token in observers { NotificationCenter.default.removeObserver(token) }
        observers.removeAll()
        engine?.inputNode.removeTap(onBus: 0)
        engine?.stop()
        engine = nil
        sink?.finish()
        sink = nil
        #if os(iOS)
        if audioSessionActive {
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            audioSessionActive = false
        }
        #endif
    }

    private func consume(_ stream: Microphone.Stream, language: String) async throws {
        var committed = original
        var samples = [Float]()
        var voiced = 0
        var quiet = 0
        var lastPreview = 0

        func render(commit: Bool) async throws {
            guard voiced >= 1600 else { return }
            let phrase = try await model.decode(samples, language: language)
            try Task.checkCancellation()
            let spacer = committed.isEmpty || committed.last?.isWhitespace == true || phrase.isEmpty ? "" : " "
            text = committed + spacer + phrase
            if commit { committed = text }
        }

        for try await chunk in stream {
            try Task.checkCancellation()
            var start = 0
            while start < chunk.count {
                let end = min(chunk.count, start + 128000 - samples.count, start + 640)
                let frame = chunk[start..<end]
                let rms = sqrt(frame.reduce(Float.zero) { $0 + $1 * $1 } / Float(frame.count))
                if isRecording { level = max(level * 0.8, min(1, rms * 10)) }
                if rms > 0.004 {
                    voiced += frame.count
                    quiet = 0
                } else {
                    quiet += frame.count
                }
                samples.append(contentsOf: frame)
                start = end
                // Prefer a pause near the window boundary. Never decode beyond eight seconds.
                if samples.count == 128000 || (samples.count >= 80000 && quiet >= 4800) {
                    try await render(commit: true)
                    samples.removeAll(keepingCapacity: true)
                    quiet = 0
                    voiced = 0
                    lastPreview = 0
                } else if voiced == 0 && samples.count > 3200 {
                    samples.removeFirst(samples.count - 3200)
                } else if isRecording && samples.count - lastPreview >= 11200 && quiet < 11200 {
                    try await render(commit: false)
                    lastPreview = samples.count
                }
            }
        }
        try Task.checkCancellation()
        try await render(commit: true)
    }
}
