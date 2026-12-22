import AppKit
import SwiftUI

@MainActor final class DictationPanel {
    private var panel: NSPanel?

    func show(_ studio: Studio) {
        hide()
        guard let screen = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main else { return }
        let visible = screen.visibleFrame
        let width = min(462, visible.width - 40)
        let rect = NSRect(x: visible.midX - width / 2, y: visible.minY + 38, width: width, height: 88)
        let panel = NSPanel(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel],
                            backing: .buffered, defer: false)
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient, .ignoresCycle]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.isMovableByWindowBackground = true
        panel.contentView = NSHostingView(rootView: HUD(studio: studio).preferredColorScheme(.dark))
        panel.orderFrontRegardless()
        self.panel = panel
    }

    func hide() {
        panel?.orderOut(nil)
        panel?.contentView = nil
        panel = nil
    }
}

private struct HUD: View {
    let studio: Studio
    var body: some View {
        let recorder = studio.recorder
        HStack(spacing: 14) {
            Waveform(level: recorder.level, active: recorder.isRecording)
                .frame(width: 64, height: 48)
            VStack(alignment: .leading, spacing: 4) {
                Text(studio.notice ?? recorder.status)
                    .foregroundStyle(Color.sky).font(.callout.weight(.semibold))
                    .lineLimit(2)
                if studio.active {
                    Text(recorder.livePhrase.isEmpty ? "WhistleMac" : recorder.livePhrase)
                        .lineLimit(2).truncationMode(.head)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if studio.active {
                if recorder.isRecording {
                    Button { studio.toggle() } label: {
                        Image(systemName: "stop.fill").foregroundStyle(Color.coral)
                    }.accessibilityLabel("Finish dictation")
                }
                Button(action: studio.cancel) { Image(systemName: "xmark") }
                    .accessibilityLabel("Cancel dictation")
            }
        }
        .buttonStyle(.borderless)
        .padding(.horizontal, 18)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.ink, in: .rect(cornerRadius: 25))
        .overlay(RoundedRectangle(cornerRadius: 25).stroke(.white.opacity(0.16)))
    }
}
