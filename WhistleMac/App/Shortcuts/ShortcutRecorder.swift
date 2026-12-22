import Carbon.HIToolbox
import SwiftUI

// Only this focused view receives the candidate chord, never a process-wide
// event monitor. Command combinations may arrive as menu key equivalents.
struct ShortcutRecorder: NSViewRepresentable {
    let shortcut: GlobalShortcut

    func makeNSView(context: Context) -> RecorderView {
        let view = RecorderView()
        view.shortcut = shortcut
        return view
    }

    func updateNSView(_ view: RecorderView, context: Context) {
        view.shortcut = shortcut
    }

    final class RecorderView: NSView {
        weak var shortcut: GlobalShortcut?
        override var acceptsFirstResponder: Bool { true }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            window?.makeFirstResponder(self)
        }

        override func resignFirstResponder() -> Bool {
            shortcut?.cancelRecording()
            return true
        }

        override func performKeyEquivalent(with event: NSEvent) -> Bool {
            guard window?.firstResponder === self, shortcut?.isRecording == true else { return false }
            keyDown(with: event)
            return true
        }

        override func keyDown(with event: NSEvent) {
            guard !event.isARepeat else { return }
            if event.keyCode == kVK_Escape {
                shortcut?.cancelRecording()
            } else {
                shortcut?.record(keyCode: event.keyCode, flags: event.modifierFlags)
            }
        }
    }
}
