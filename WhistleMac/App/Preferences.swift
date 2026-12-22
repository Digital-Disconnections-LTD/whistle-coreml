import SwiftUI

struct Preferences: View {
    @Bindable var studio: Studio
    var body: some View {
        Form {
            Section("Dictate from any app") {
                ShortcutSettingsView(shortcut: studio.shortcut)
                Picker("When I use the shortcut", selection: $studio.holdToTalk) {
                    Text("Press to start and stop").tag(false)
                    Text("Hold to talk").tag(true)
                }
                Toggle("Show a floating transcript", isOn: $studio.showPanel)
            }.disabled(studio.active)
            Section {
                Toggle("Copy new dictation when I stop", isOn: $studio.copyOnStop)
                Text("Use ⌘V to paste. This replaces the clipboard on this Mac. Other apps on this Mac may read it. Imported audio never triggers automatic copying.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }.disabled(studio.active)
            Section("Recognition") {
                Picker("Language", selection: $studio.language) {
                    ForEach(Studio.languages, id: \.0) { tag, title in Text(title).tag(tag) }
                }
                Picker("Final transcript", selection: $studio.width) {
                    Text("Fast · 1 candidate").tag(1)
                    Text("Balanced · 3 candidates").tag(3)
                    Text("Extended · 5 candidates").tag(5)
                }
                Text("Live previews use one candidate. Comparing more takes longer and can change the wording.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }.disabled(studio.active)
            Section {
                Label("Speech recognition runs on this Mac", systemImage: "lock.shield")
                Text("WhistleMac keeps the transcript in memory until you clear it or quit. Your settings persist. Save a text file to keep your work.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Link("Source and model credits", destination: URL(string: "https://github.com/Digital-Disconnections-LTD/whistle-coreml")!)
            }
        }
        .formStyle(.grouped)
        .frame(width: 470, height: 590)
    }
}
