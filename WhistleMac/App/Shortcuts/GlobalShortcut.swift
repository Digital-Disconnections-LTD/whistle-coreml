import AppKit
import Observation

@MainActor
@Observable
final class GlobalShortcut {
    private let defaults: UserDefaults
    private let registration: any ShortcutRegistering
    private var started = false
    private var held = false
    private var chord: ShortcutChord
    private(set) var error: String?
    private(set) var recordingError: String?
    private(set) var isRecording = false
    var onPress: (() -> Void)?
    var onRelease: (() -> Void)?

    var display: String { chord.display }
    var spokenName: String { chord.spokenName }
    var isDefault: Bool { chord == .standard }
    var isEnabled: Bool {
        didSet {
            guard isEnabled != oldValue else { return }
            defaults.set(isEnabled, forKey: "shortcut.enabled")
            isRecording = false
            recordingError = nil
            if isEnabled { activate() } else { deactivate() }
        }
    }

    init(defaults: UserDefaults = .standard, registration: any ShortcutRegistering = CarbonShortcut()) {
        self.defaults = defaults
        self.registration = registration
        isEnabled = defaults.object(forKey: "shortcut.enabled") as? Bool ?? true
        let saved = defaults.dictionary(forKey: "shortcut.chord") as? [String: UInt32]
        if let key = saved?["keyCode"], let modifiers = saved?["modifiers"],
           let value = ShortcutChord(validating: key, modifiers: modifiers) {
            chord = value
        } else {
            chord = .standard
        }
    }

    func start() {
        guard !started || error != nil else { return }
        started = true
        activate()
    }

    func stop() {
        started = false
        isRecording = false
        recordingError = nil
        deactivate()
    }

    func beginRecording() {
        guard isEnabled, !isRecording else { return }
        isRecording = true
        recordingError = nil
        deactivate()
    }

    func cancelRecording() {
        guard isRecording else { return }
        isRecording = false
        recordingError = nil
        activate()
    }

    func record(keyCode: UInt16, flags: NSEvent.ModifierFlags) {
        guard isRecording else { return }
        guard let candidate = ShortcutChord(keyCode: keyCode, flags: flags) else {
            recordingError = ShortcutChord.instructions
            return
        }
        apply(candidate)
    }

    func reset() {
        beginRecording()
        apply(.standard)
    }

    private func apply(_ candidate: ShortcutChord) {
        guard isRecording else { return }
        // Only persist a replacement once macOS accepts it. Cancel always
        // restores the last accepted chord, even after several failed attempts.
        do {
            if started { try register(candidate) }
            chord = candidate
            defaults.set(["keyCode": chord.keyCode, "modifiers": chord.modifiers], forKey: "shortcut.chord")
            isRecording = false
            recordingError = nil
        } catch {
            recordingError = error.localizedDescription
        }
    }

    private func register(_ shortcut: ShortcutChord) throws {
        try registration.register(shortcut) { [weak self] pressed in
            self?.setHeld(pressed)
        }
    }

    private func activate() {
        guard started, isEnabled, !isRecording else { return }
        do {
            try register(chord)
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func deactivate() {
        registration.unregister()
        error = nil
        setHeld(false)
    }

    private func setHeld(_ pressed: Bool) {
        guard held != pressed else { return }
        held = pressed
        if pressed { onPress?() } else { onRelease?() }
    }
}
