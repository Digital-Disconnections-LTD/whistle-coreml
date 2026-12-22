import SwiftUI
#if os(macOS)
import AppKit
#else
import UIKit
#endif

@main
struct WhistleApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .preferredColorScheme(.dark)
                #if os(macOS)
                .frame(minWidth: 480, minHeight: 520)
                #endif
        }
        #if os(macOS)
        .defaultSize(width: 680, height: 640)
        .windowStyle(.hiddenTitleBar)
        #endif
    }
}

struct ContentView: View {
    @State private var recorder = Recorder()
    @FocusState private var editing: Bool
    @Environment(\.scenePhase) private var phase
    private let languages = [("auto","Automatic"),("en","English"),("es","Español"),
                             ("de","Deutsch"),("fr","Français"),("it","Italiano"),
                             ("nl","Nederlands"),("pl","Polski")]

    private var locked: Bool { recorder.isRecording || recorder.isBusy }
    private var languageLabel: String {
        languages.first { $0.0 == recorder.language }?.1 ?? "Automatic"
    }

    var body: some View {
        GeometryReader { frame in
            let compact = frame.size.height < 540
            VStack(spacing: compact ? 10 : 18) {
                if !editing || !compact {
                    header
                    if !compact {
                        Waveform(level: recorder.level, active: recorder.isRecording)
                            .frame(height: min(165, frame.size.height * 0.19))
                            .padding(.horizontal, -32)
                    }
                }
                transcript
                controls
                if !compact {
                    Label("Private • On this device", systemImage: "lock.fill")
                        .font(.callout).foregroundStyle(Color.sky.opacity(0.84))
                }
            }
            .padding(.horizontal, frame.size.width > 500 ? 34 : 20)
            .padding(.vertical, compact ? 12 : 22)
            .frame(maxWidth: 810)
            .frame(maxWidth: .infinity)
        }
        .background {
            ZStack {
                Color.ink
                RadialGradient(colors: [Color.sky.opacity(0.14), .clear],
                               center: .topTrailing, startRadius: 0, endRadius: 480)
                RadialGradient(colors: [Color.coral.opacity(0.085), .clear],
                               center: .leading, startRadius: 0, endRadius: 390)
            }.ignoresSafeArea()
        }
        .onDisappear { recorder.cancel() }
        .onChange(of: phase) { _, next in
            if next == .background { recorder.cancel() }
        }
        .alert("Recording unavailable", isPresented: Binding(
            get: { recorder.error != nil }, set: { if !$0 { recorder.error = nil } }
        )) { Button("OK") { recorder.error = nil } } message: { Text(recorder.error ?? "") }
    }

    private var header: some View {
        HStack(spacing: 12) {
            Image("Brand").resizable().scaledToFit().frame(width: 33, height: 46)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                Text("Whistle").font(.system(.title, design: .rounded, weight: .bold))
                Text("DIGITAL DISCONNECTIONS").font(.system(size: 9, weight: .semibold))
                    .tracking(1.1).foregroundStyle(Color.sky)
            }
            Spacer(minLength: 0)
            Menu {
                Picker("Language", selection: $recorder.language) {
                    ForEach(languages, id: \.0) { tag, name in Text(name).tag(tag) }
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "globe")
                    Text(languageLabel).lineLimit(1).minimumScaleFactor(0.8)
                    Image(systemName: "chevron.down").font(.caption2)
                }
                .font(.callout.weight(.medium))
                .foregroundStyle(.white)
                .padding(.horizontal, 13).frame(minHeight: 42)
                .background(.white.opacity(0.07), in: Capsule())
            }
            .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
            .accessibilityLabel("Language, " + languageLabel).disabled(locked)
        }
    }

    private var transcript: some View {
        VStack(spacing: 4) {
            HStack {
                Text("Transcript").font(.headline).foregroundStyle(Color.sky)
                Spacer()
                Button {
                    #if os(macOS)
                    NSPasteboard.general.prepareForNewContents(with: .currentHostOnly)
                    NSPasteboard.general.setString(recorder.text, forType: .string)
                    #else
                    UIPasteboard.general.setItems([["public.utf8-plain-text": recorder.text]], options: [.localOnly: true])
                    #endif
                } label: { Image(systemName: "doc.on.doc").frame(width: 38, height: 42) }
                .accessibilityLabel("Copy transcript")
                .disabled(recorder.text.isEmpty || locked)
                Button { recorder.text = "" } label: { Image(systemName: "trash").frame(width: 38, height: 42) }
                    .accessibilityLabel("Clear transcript")
                    .disabled(recorder.text.isEmpty || locked)
            }
            .buttonStyle(.plain)
            Divider().padding(.bottom, 7)
            ZStack(alignment: .topLeading) {
                if recorder.isRecording || recorder.isBusy {
                    ScrollView {
                        let prefix = String(recorder.text.dropLast(recorder.pending.count))
                        let settled = recorder.text.isEmpty ? recorder.status : prefix
                        Text("\(Text(settled))\(Text(recorder.pending).foregroundStyle(Color.sky))")
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(5)
                    }.defaultScrollAnchor(.bottom, for: .sizeChanges)
                } else {
                    if recorder.text.isEmpty {
                        Text("Type here or start recording…")
                            .foregroundStyle(.secondary).padding(5)
                    }
                    TextEditor(text: $recorder.text)
                        .scrollContentBackground(.hidden)
                        .focused($editing)
                        .accessibilityLabel("Transcript")
                        .autocorrectionDisabled()
                }
            }
            .font(.system(.title3, design: .rounded))
            .lineSpacing(5)
            .frame(maxHeight: .infinity, alignment: .top)
        }
        .padding(.horizontal, 16).padding(.top, 7).padding(.bottom, 15)
        .background(.white.opacity(0.048), in: RoundedRectangle(cornerRadius: 22))
        .overlay(RoundedRectangle(cornerRadius: 22).stroke(.white.opacity(0.13)))
    }

    private var controls: some View {
        HStack(spacing: 14) {
            if locked {
                Button { recorder.cancel() } label: {
                    Image(systemName: "xmark").frame(width: 48, height: 48)
                        .background(.white.opacity(0.08), in: Circle())
                }.accessibilityLabel("Cancel recording")
            }
            Button {
                editing = false
                recorder.toggle()
            } label: {
                HStack(spacing: 10) {
                    if recorder.isBusy { ProgressView().controlSize(.small).tint(Color.ink) }
                    else { Image(systemName: recorder.isRecording ? "stop.fill" : "mic.fill") }
                    Text(recorder.isBusy ? recorder.status : recorder.isRecording ? "Stop recording" : "Start recording")
                }
                .font(.headline).foregroundStyle(Color.ink)
                .frame(maxWidth: 360, minHeight: 54)
                .background(recorder.isRecording ? Color.coral : Color.sky, in: Capsule())
            }
            .disabled(recorder.isBusy)
            .keyboardShortcut("r", modifiers: [.command])
            #if os(iOS)
            if editing {
                Button("Done") { editing = false }.foregroundStyle(Color.sky)
            }
            #endif
        }.buttonStyle(.plain)
    }
}
