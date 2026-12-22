import AppKit
import Carbon.HIToolbox

struct ShortcutChord: Equatable {
    let keyCode: UInt32
    let modifiers: UInt32

    static let standard = ShortcutChord(keyCode: UInt32(kVK_Space), modifiers: UInt32(controlKey | optionKey))
    static let instructions = "Hold Control or Command and one more modifier. Press a letter, digit, Space or F1–F20."

    private static let modifierKeys: [(NSEvent.ModifierFlags, Int, String, String)] = [
        (.control, controlKey, "⌃", "Control"),
        (.option, optionKey, "⌥", "Option"),
        (.shift, shiftKey, "⇧", "Shift"),
        (.command, cmdKey, "⌘", "Command")
    ]

    private static let functionKeys = [
        kVK_F1, kVK_F2, kVK_F3, kVK_F4, kVK_F5, kVK_F6, kVK_F7, kVK_F8, kVK_F9, kVK_F10,
        kVK_F11, kVK_F12, kVK_F13, kVK_F14, kVK_F15, kVK_F16, kVK_F17, kVK_F18, kVK_F19, kVK_F20
    ]

    private static let keypadDigits = [
        kVK_ANSI_Keypad0, kVK_ANSI_Keypad1, kVK_ANSI_Keypad2, kVK_ANSI_Keypad3, kVK_ANSI_Keypad4,
        kVK_ANSI_Keypad5, kVK_ANSI_Keypad6, kVK_ANSI_Keypad7, kVK_ANSI_Keypad8, kVK_ANSI_Keypad9
    ]

    private init(keyCode: UInt32, modifiers: UInt32) {
        self.keyCode = keyCode
        self.modifiers = modifiers
    }

    @MainActor
    init?(keyCode: UInt16, flags: NSEvent.ModifierFlags) {
        if flags.contains(.function), !Self.functionKeys.contains(Int(keyCode)) { return nil }
        let bits = Self.modifierKeys.reduce(UInt32(0)) { value, item in
            flags.contains(item.0) ? value | UInt32(item.1) : value
        }
        self.init(validating: UInt32(keyCode), modifiers: bits)
    }

    @MainActor
    init?(validating keyCode: UInt32, modifiers: UInt32) {
        let mask = UInt32(controlKey | optionKey | shiftKey | cmdKey)
        guard modifiers & ~mask == 0, modifiers.nonzeroBitCount >= 2,
              modifiers & UInt32(controlKey | cmdKey) != 0, keyCode < 128 else { return nil }
        self.init(keyCode: keyCode, modifiers: modifiers)
        guard keyName != nil else { return nil }
    }

    @MainActor var display: String {
        let prefix = Self.modifierKeys.filter { modifiers & UInt32($0.1) != 0 }.map(\.2).joined()
        return prefix + (keyName ?? "Key \(keyCode)")
    }

    @MainActor var spokenName: String {
        let names = Self.modifierKeys.filter { modifiers & UInt32($0.1) != 0 }.map(\.3)
        return (names + [keyName ?? "Key \(keyCode)"]).joined(separator: " ")
    }

    // Carbon registers physical keys. Translate the unmodified position using
    // the active keyboard layout so a non-US keyboard shows its own legend.
    @MainActor private var keyName: String? {
        if keyCode == kVK_Space { return "Space" }
        if let index = Self.functionKeys.firstIndex(of: Int(keyCode)) { return "F\(index + 1)" }
        if let index = Self.keypadDigits.firstIndex(of: Int(keyCode)) { return "Keypad \(index)" }
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let property = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData)
        else { return nil }
        let data = Unmanaged<CFData>.fromOpaque(property).takeUnretainedValue()
        defer { withExtendedLifetime(data) {} }
        guard let layout = CFDataGetBytePtr(data) else { return nil }
        var state: UInt32 = 0
        var length = 0
        var characters = [UniChar](repeating: 0, count: 4)
        let result = UCKeyTranslate(
            UnsafeRawPointer(layout).assumingMemoryBound(to: UCKeyboardLayout.self),
            UInt16(keyCode), UInt16(kUCKeyActionDisplay), 0, UInt32(LMGetKbdType()),
            OptionBits(kUCKeyTranslateNoDeadKeysMask), &state, characters.count, &length, &characters
        )
        guard result == noErr, length > 0 else { return nil }
        let name = String(decoding: characters.prefix(length), as: UTF16.self)
        guard name.count == 1, let key = name.first, key.isLetter || key.isNumber else { return nil }
        return name.uppercased()
    }
}
