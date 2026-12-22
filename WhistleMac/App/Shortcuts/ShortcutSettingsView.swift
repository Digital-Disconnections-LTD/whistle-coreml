import SwiftUI

struct ShortcutSettingsView: View {
    @Bindable var shortcut: GlobalShortcut
    @Environment(\.appearsActive) private var appearsActive

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Toggle(isOn: $shortcut.isEnabled) {
                Text("Global shortcut")
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .toggleStyle(.switch)
            if shortcut.isRecording {
                HStack {
                    Label("Press a new shortcut…", systemImage: "keyboard")
                        .foregroundStyle(.tint)
                    Spacer()
                    Button("Cancel", action: shortcut.cancelRecording)
                }
                .background { ShortcutRecorder(shortcut: shortcut) }
                if shortcut.recordingError == nil {
                    Text("\(ShortcutChord.instructions) Escape cancels.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            } else {
                HStack {
                    Text(shortcut.display)
                        .font(.body.weight(.medium))
                        .foregroundStyle(shortcut.isEnabled ? .primary : .secondary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(.quaternary, in: .rect(cornerRadius: 5))
                        .accessibilityLabel(shortcut.spokenName)
                    Spacer()
                    Button("Change…", action: shortcut.beginRecording)
                    Button("Reset", action: shortcut.reset)
                        .disabled(shortcut.isDefault)
                        .help("Restore Control Option Space")
                }
                .disabled(!shortcut.isEnabled)
            }
            if let message = shortcut.recordingError ?? shortcut.error {
                Label(message, systemImage: "exclamationmark.triangle")
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                if shortcut.error != nil {
                    Button("Try Again", action: shortcut.start)
                }
            }
        }
        .onDisappear(perform: shortcut.cancelRecording)
        .onChange(of: appearsActive) {
            if !appearsActive { shortcut.cancelRecording() }
        }
    }
}
