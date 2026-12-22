import Carbon.HIToolbox
import Foundation

@MainActor
protocol ShortcutRegistering {
    func register(_ chord: ShortcutChord, onChange: @escaping (Bool) -> Void) throws
    func unregister()
}

@MainActor
final class CarbonShortcut: ShortcutRegistering {
    private static let signature: OSType = 0x5768736C // Whsl
    private var identifier: UInt32 = 0
    private var handler: EventHandlerRef?
    private var hotKey: EventHotKeyRef?
    private var onChange: ((Bool) -> Void)?

    isolated deinit { unregister() }

    func register(_ chord: ShortcutChord, onChange: @escaping (Bool) -> Void) throws {
        guard !systemUses(chord) else { throw RegistrationError.conflict(chord.display) }
        var types = [kEventHotKeyPressed, kEventHotKeyReleased].map {
            EventTypeSpec(eventClass: UInt32(kEventClassKeyboard), eventKind: UInt32($0))
        }
        let target = GetApplicationEventTarget()
        let status = InstallEventHandler(
            target, { _, event, context in CarbonShortcut.handleEvent(event, context) }, types.count, &types,
            Unmanaged.passUnretained(self).toOpaque(), &handler
        )
        guard status == noErr else { throw RegistrationError.unavailable(status) }

        // A new ID on each registration keeps queued events from a previous
        // shortcut from controlling a new dictation session.
        identifier &+= 1
        let id = EventHotKeyID(signature: Self.signature, id: identifier)
        let result = RegisterEventHotKey(
            chord.keyCode, chord.modifiers, id, target, UInt32(kEventHotKeyExclusive), &hotKey
        )
        guard result == noErr else {
            unregister()
            if result == eventHotKeyExistsErr { throw RegistrationError.conflict(chord.display) }
            throw RegistrationError.unavailable(result)
        }
        self.onChange = onChange
    }

    func unregister() {
        onChange = nil
        if let hotKey { UnregisterEventHotKey(hotKey) }
        if let handler { RemoveEventHandler(handler) }
        hotKey = nil
        handler = nil
    }

    private nonisolated static func handleEvent(
        _ event: EventRef?, _ context: UnsafeMutableRawPointer?
    ) -> OSStatus {
        guard let context, let event else { return OSStatus(eventNotHandledErr) }
        var id = EventHotKeyID()
        guard GetEventParameter(
            event, UInt32(kEventParamDirectObject), UInt32(typeEventHotKeyID),
            nil, MemoryLayout<EventHotKeyID>.size, nil, &id
        ) == noErr else { return OSStatus(eventNotHandledErr) }
        // Installed on the application event target, dispatched on the main thread.
        let owner = Unmanaged<CarbonShortcut>.fromOpaque(context).takeUnretainedValue()
        let pressed = GetEventKind(event) == kEventHotKeyPressed
        return MainActor.assumeIsolated {
            guard id.signature == Self.signature, id.id == owner.identifier else {
                return OSStatus(eventNotHandledErr)
            }
            owner.onChange?(pressed)
            return noErr
        }
    }

    private func systemUses(_ chord: ShortcutChord) -> Bool {
        var keys: Unmanaged<CFArray>?
        guard CopySymbolicHotKeys(&keys) == noErr,
              let entries = keys?.takeRetainedValue() as? [[String: Any]] else { return false }
        return entries.contains {
            $0[kHISymbolicHotKeyEnabled] as? Bool == true &&
            $0[kHISymbolicHotKeyCode] as? UInt32 == chord.keyCode &&
            $0[kHISymbolicHotKeyModifiers] as? UInt32 == chord.modifiers
        }
    }

    private enum RegistrationError: LocalizedError {
        case conflict(String)
        case unavailable(OSStatus)

        var errorDescription: String? {
            switch self {
            case .conflict(let shortcut): "\(shortcut) is already in use. Choose another shortcut."
            case .unavailable(let code): "macOS couldn’t register the shortcut (\(code)). Try another combination."
            }
        }
    }
}
