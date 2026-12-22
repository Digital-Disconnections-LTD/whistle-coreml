import AppKit
import Carbon.HIToolbox

// Compile with App/Shortcuts/*.swift. No global shortcut or microphone is used.
@main
@MainActor
struct ShortcutChecks {
    private final class TestRegistration: ShortcutRegistering {
        var active: ShortcutChord?
        var conflict: ShortcutChord?
        var send: ((Bool) -> Void)?

        func register(_ chord: ShortcutChord, onChange: @escaping (Bool) -> Void) throws {
            precondition(active == nil)
            if chord == conflict { throw CocoaError(.userCancelled) }
            active = chord
            send = onChange
        }

        func unregister() {
            active = nil
            send = nil
        }
    }

    static func main() {
        let suite = "ShortcutChecks.\(UUID())"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let registration = TestRegistration()
        let shortcut = GlobalShortcut(defaults: defaults, registration: registration)
        var events: [String] = []
        shortcut.onPress = { events.append("down") }
        shortcut.onRelease = { events.append("up") }
        precondition(shortcut.display == "⌃⌥Space" && shortcut.isEnabled)
        precondition(shortcut.spokenName == "Control Option Space")
        shortcut.start()
        shortcut.start()
        precondition(registration.active == .standard)
        for value in [false, true, true, true, false, false, true] {
            registration.send?(value)
        }
        shortcut.beginRecording()
        precondition(events == ["down", "up", "down", "up"])
        precondition(registration.active == nil)

        let space = UInt16(kVK_Space)
        for flags: NSEvent.ModifierFlags in [[], .shift, .option, .command, [.shift, .option], [.control, .capsLock]] {
            shortcut.record(keyCode: space, flags: flags)
            precondition(shortcut.recordingError != nil && shortcut.isRecording)
        }
        let valid: NSEvent.ModifierFlags = [.control, .command]
        let withFunction = valid.union(.function)
        precondition(ShortcutChord(keyCode: space, flags: withFunction) == nil)
        precondition(ShortcutChord(keyCode: UInt16(kVK_F12), flags: withFunction)?.display == "⌃⌘F12")
        precondition(ShortcutChord(keyCode: UInt16(kVK_ANSI_Keypad2), flags: valid)?.display == "⌃⌘Keypad 2")
        shortcut.record(keyCode: UInt16(kVK_Return), flags: valid)
        precondition(shortcut.isRecording && shortcut.isDefault)
        let custom = ShortcutChord(keyCode: space, flags: valid)!
        registration.conflict = custom
        shortcut.record(keyCode: space, flags: valid)
        precondition(shortcut.isRecording && shortcut.recordingError != nil && shortcut.isDefault)
        shortcut.cancelRecording()
        precondition(registration.active == .standard && shortcut.recordingError == nil)

        registration.conflict = nil
        shortcut.beginRecording()
        shortcut.record(keyCode: space, flags: valid.union(.capsLock))
        precondition(registration.active == custom && shortcut.display == "⌃⌘Space")
        precondition(!shortcut.isRecording && shortcut.error == nil)
        registration.send?(true)
        shortcut.isEnabled = false
        precondition(events.suffix(2) == ["down", "up"] && registration.active == nil)
        shortcut.stop()

        let restored = GlobalShortcut(defaults: defaults, registration: registration)
        restored.start()
        precondition(!restored.isEnabled && restored.display == shortcut.display && registration.active == nil)
        registration.conflict = custom
        restored.isEnabled = true
        precondition(restored.error != nil && registration.active == nil)
        registration.conflict = nil
        restored.start()
        precondition(restored.error == nil && registration.active == custom)
        registration.conflict = .standard
        restored.reset()
        precondition(restored.recordingError != nil && !restored.isDefault)
        restored.cancelRecording()
        precondition(registration.active == custom)
        registration.conflict = nil
        restored.reset()
        precondition(restored.isDefault && registration.active == .standard)
        restored.stop()
        precondition(registration.active == nil)
        precondition(GlobalShortcut(defaults: defaults).isDefault)
        defaults.set(["keyCode": 255, "modifiers": 0], forKey: "shortcut.chord")
        precondition(GlobalShortcut(defaults: defaults).isDefault)
        print("Shortcut validation, press/release, conflicts, reset and persistence passed.")
    }
}
