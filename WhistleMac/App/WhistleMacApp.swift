import AppKit
import SwiftUI

@main struct WhistleMacApp: App {
    @State private var studio = Studio()
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
        Window("WhistleMac", id: "editor") {
            Workspace(studio: studio)
                .preferredColorScheme(.dark)
                .frame(minWidth: 620, minHeight: 515)
                .onAppear { studio.launch() }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    studio.terminate()
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 800, height: 654)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Show WhistleMac") { showEditor() }.keyboardShortcut("1")
                Button("Save Transcript…", action: studio.save)
                    .keyboardShortcut("s").disabled(studio.active || studio.recorder.text.isEmpty)
            }
            CommandMenu("Dictation") {
                Button(studio.actionTitle) { studio.toggle() }
                    .disabled(studio.recorder.isBusy).keyboardShortcut("r")
                Button("Cancel", action: studio.cancel)
                    .keyboardShortcut(.escape, modifiers: []).disabled(!studio.active)
            }
        }
        MenuBarExtra {
            Button("Show WhistleMac") { showEditor() }
            Divider()
            Button(studio.actionTitle) { studio.toggle(fromOtherApp: true) }.disabled(studio.recorder.isBusy)
            if studio.active {
                Button("Cancel", action: studio.cancel)
            } else {
                Button("Copy Transcript") { studio.copy(studio.recorder.text) }
                    .disabled(studio.recorder.text.isEmpty)
            }
            Divider()
            SettingsLink { Text("Settings…") }
            Button("Quit WhistleMac") { NSApp.terminate(nil) }.keyboardShortcut("q")
        } label: {
            Label(studio.active ? "WhistleMac active" : "WhistleMac",
                  systemImage: studio.active ? "record.circle.fill" : "waveform")
        }
        Settings {
            Preferences(studio: studio)
                .onAppear { NSApp.activate(ignoringOtherApps: true) }
        }
    }

    private func showEditor() {
        openWindow(id: "editor")
        NSApp.activate(ignoringOtherApps: true)
    }
}
