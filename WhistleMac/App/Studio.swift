import AppKit
import Observation
import UniformTypeIdentifiers

@MainActor @Observable
final class Studio {
    static let languages = [("auto", "Automatic"), ("en", "English"), ("es", "Español"),
                            ("de", "Deutsch"), ("fr", "Français"), ("it", "Italiano"),
                            ("nl", "Nederlands"), ("pl", "Polski")]
    let recorder: Recorder
    let shortcut: GlobalShortcut
    private let preferences: UserDefaults
    private let pasteboard: NSPasteboard
    private let overlay = DictationPanel()
    private var beganWhileHeld = false
    private var useOverlay = false
    private var importID: UUID?
    private var started = false
    @ObservationIgnored private var resetNotice: Task<Void, Never>?

    var holdToTalk: Bool { didSet { preferences.set(holdToTalk, forKey: "hold") } }
    var copyOnStop: Bool { didSet { preferences.set(copyOnStop, forKey: "copy") } }
    var showPanel: Bool { didSet { preferences.set(showPanel, forKey: "panel") } }
    var language: String {
        didSet {
            preferences.set(language, forKey: "language")
            recorder.language = language
        }
    }
    var width: Int {
        didSet {
            preferences.set(width, forKey: "quality")
            recorder.finalWidth = width
        }
    }
    private(set) var fileProgress: Double?
    private(set) var notice: String?
    var active: Bool { recorder.isRecording || recorder.isBusy }
    var importing: Bool { importID != nil }
    var wordCount: Int { recorder.text.split(whereSeparator: \.isWhitespace).count }
    var actionTitle: String {
        if importing { return "Cancel import" }
        if recorder.isRecording { return "Stop dictation" }
        return recorder.isBusy ? recorder.status : "Start dictation"
    }

    init(recorder: Recorder = Recorder(), shortcut: GlobalShortcut = GlobalShortcut(),
         preferences: UserDefaults = .standard, pasteboard: NSPasteboard = .general) {
        self.recorder = recorder
        self.shortcut = shortcut
        self.preferences = preferences
        self.pasteboard = pasteboard
        preferences.register(defaults: ["panel": true, "language": "auto", "quality": 3])
        holdToTalk = preferences.bool(forKey: "hold")
        copyOnStop = preferences.bool(forKey: "copy")
        showPanel = preferences.bool(forKey: "panel")
        let lang = preferences.string(forKey: "language") ?? "auto"
        language = Self.languages.contains(where: { $0.0 == lang }) ? lang : "auto"
        let savedWidth = preferences.integer(forKey: "quality")
        width = [1, 3, 5].contains(savedWidth) ? savedWidth : 3
        recorder.language = language
        recorder.finalWidth = width
        recorder.onEnd = { [weak self] in self?.ended($0) }
        shortcut.onPress = { [weak self] in self?.pressed() }
        shortcut.onRelease = { [weak self] in self?.released() }
    }

    func launch() {
        guard !started else { return }
        started = true
        shortcut.start()
        Task { await recorder.warmUp() }
    }

    func terminate() {
        cancel()
        shortcut.stop()
        resetNotice?.cancel()
        overlay.hide()
    }

    func pressed() {
        guard !importing else { return }
        if holdToTalk {
            guard !active else { return }
            beganWhileHeld = true
            toggle(fromOtherApp: true)
        } else if recorder.isBusy {
            if recorder.status == "Preparing…" { cancel() }
        } else {
            toggle(fromOtherApp: true)
        }
    }

    func released() {
        guard beganWhileHeld else { return }
        beganWhileHeld = false
        if recorder.isRecording { recorder.toggle() }
        else if recorder.isBusy { cancel() }
    }

    func toggle(fromOtherApp: Bool = false) {
        guard !importing else { cancel(); return }
        guard !recorder.isBusy else { return }
        if !active {
            resetNotice?.cancel()
            notice = nil
            useOverlay = fromOtherApp && showPanel
            if useOverlay { overlay.show(self) }
        }
        recorder.toggle()
    }

    func cancel() {
        beganWhileHeld = false
        recorder.cancel()
    }

    private func ended(_ added: String?) {
        beganWhileHeld = false
        let file = importing
        importID = nil
        fileProgress = nil
        if let error = recorder.error {
            message(error, seconds: 6)
        } else if let added, !added.isEmpty {
            if copyOnStop && !file { copy(added) }
            else { message(file ? "Import complete" : "Dictation complete") }
        } else if added != nil {
            message("No speech detected")
        } else {
            message("Cancelled")
        }
    }

    func importAudio(_ url: URL) {
        guard !active else { return }
        resetNotice?.cancel()
        notice = nil
        useOverlay = false
        overlay.hide()
        let id = UUID()
        importID = id
        fileProgress = 0
        recorder.begin(input: AudioFileStream.open(url) { [weak self] progress in
            Task { @MainActor in
                guard let self, self.importID == id else { return }
                self.fileProgress = progress
            }
        })
    }

    func copy(_ text: String) {
        guard !text.isEmpty, !active else { return }
        pasteboard.prepareForNewContents(with: .currentHostOnly)
        if pasteboard.setString(text, forType: .string) { message("Copied on this Mac") }
        else { message("Clipboard unavailable") }
    }

    func save() {
        guard !active, !recorder.text.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plainText]
        panel.nameFieldStringValue = "WhistleMac transcript.txt"
        let text = recorder.text
        panel.begin { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            do {
                try text.write(to: url, atomically: true, encoding: .utf8)
                self?.message("Transcript saved")
            } catch { self?.recorder.error = error.localizedDescription }
        }
    }

    private func message(_ text: String, seconds: Int = 2) {
        notice = text
        resetNotice?.cancel()
        resetNotice = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(seconds)) } catch { return }
            guard let self else { return }
            self.notice = nil
            self.overlay.hide()
            self.useOverlay = false
        }
    }
}
