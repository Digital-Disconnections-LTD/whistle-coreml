import SwiftUI
import UniformTypeIdentifiers

struct Workspace: View {
    @Bindable var studio: Studio
    @State private var importing = false
    @State private var confirmingClear = false
    @FocusState private var editing: Bool
    private var recorder: Recorder { studio.recorder }

    var body: some View {
        GeometryReader { frame in
            VStack(spacing: 16) {
                header
                Waves(recorder: recorder)
                    .frame(height: max(76, min(160, frame.size.height * 0.20)))
                    .padding(.horizontal, -32)
                editor
                controls
                footer
            }
            .padding(.horizontal, 30)
            .padding(.vertical, 22)
            .frame(maxWidth: 1040)
            .frame(maxWidth: .infinity)
        }
        .background {
            ZStack {
                Color.ink
                RadialGradient(colors: [Color.sky.opacity(0.14), .clear],
                               center: .topTrailing, startRadius: 0, endRadius: 520)
                RadialGradient(colors: [Color.coral.opacity(0.085), .clear],
                               center: .leading, startRadius: 0, endRadius: 420)
            }.ignoresSafeArea()
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.audio]) { result in
            do { studio.importAudio(try result.get()) }
            catch { recorder.error = error.localizedDescription }
        }
        .confirmationDialog("Clear this transcript?", isPresented: $confirmingClear) {
            Button("Clear", role: .destructive) { recorder.text = "" }
        } message: { Text("Unsaved text will be removed.") }
        .alert("WhistleMac", isPresented: Binding(
            get: { recorder.error != nil }, set: { if !$0 { recorder.error = nil } }
        )) { Button("OK") { recorder.error = nil } } message: { Text(recorder.error ?? "") }
    }

    private var header: some View {
        HStack(spacing: 12) {
            Image("Brand").resizable().scaledToFit().frame(width: 32, height: 46).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text("WhistleMac").font(.system(size: 23, weight: .bold, design: .rounded))
                Text("DIGITAL DISCONNECTIONS").tracking(1.3).font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(Color.sky)
            }
            Spacer()
            Picker("Language", selection: $studio.language) {
                ForEach(Studio.languages, id: \.0) { tag, title in Text(title).tag(tag) }
            }
            .labelsHidden().frame(width: 125).disabled(studio.active)
            SettingsLink { Image(systemName: "gearshape").font(.title2).frame(width: 28, height: 28) }
                .buttonStyle(.plain).accessibilityLabel("Settings").help("Settings (⌘,)")
        }
    }

    private var editor: some View {
        @Bindable var recorder = studio.recorder
        return VStack(spacing: 12) {
            HStack(spacing: 16) {
                Circle().fill(recorder.isRecording ? Color.coral : Color.sky).frame(width: 7, height: 7)
                Text(studio.importing ? "Transcribing audio" : recorder.status).font(.headline)
                if studio.active {
                    Text(Duration.seconds(recorder.elapsed).formatted(.time(pattern: .minuteSecond)))
                        .monospacedDigit().foregroundStyle(.secondary)
                }
                Spacer()
                if let progress = studio.fileProgress {
                    ProgressView(value: progress).frame(width: 100)
                    Text(progress.formatted(.percent.precision(.fractionLength(0)))).monospacedDigit()
                } else {
                    let count = studio.wordCount
                    Text(count == 1 ? "1 word" : "\(count) words")
                        .foregroundStyle(.secondary).monospacedDigit()
                }
                Group {
                    Button { studio.copy(recorder.text) } label: { Image(systemName: "doc.on.doc") }
                        .accessibilityLabel("Copy transcript").help("Copy transcript on this Mac")
                    Button(action: studio.save) { Image(systemName: "square.and.arrow.down") }
                        .accessibilityLabel("Save transcript").help("Save as text (⌘S)")
                    Button { confirmingClear = true } label: { Image(systemName: "trash") }
                        .accessibilityLabel("Clear transcript").help("Clear transcript")
                }
                .buttonStyle(.plain)
                .disabled(studio.active || recorder.text.isEmpty)
            }
            Divider()
            ZStack(alignment: .topLeading) {
                if studio.active {
                    ScrollView {
                        if recorder.text.isEmpty {
                            Text(studio.importing ? "Reading the audio file…" : "Speak when the status says Listening.")
                                .foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                        } else {
                            let fixed = String(recorder.text.dropLast(recorder.pending.count))
                            Text("\(Text(fixed))\(Text(recorder.pending).foregroundStyle(Color.sky))")
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        }
                    }
                    .defaultScrollAnchor(.bottom, for: .sizeChanges)
                    .padding(.horizontal, 4)
                } else {
                    if recorder.text.isEmpty {
                        Text("Start dictating, import audio, or type here…")
                            .foregroundStyle(.secondary).padding(.horizontal, 5)
                    }
                    TextEditor(text: $recorder.text)
                        .focused($editing).scrollContentBackground(.hidden)
                        .autocorrectionDisabled().accessibilityLabel("Transcript")
                }
            }
            .font(.system(size: 18, design: .rounded))
            .lineSpacing(6).frame(maxHeight: .infinity, alignment: .topLeading)
        }
        .padding(20)
        .background(.white.opacity(0.05), in: .rect(cornerRadius: 21))
        .overlay(RoundedRectangle(cornerRadius: 21).stroke(.white.opacity(0.13)))
    }

    private var controls: some View {
        HStack(spacing: 14) {
            if studio.active && !studio.importing {
                Button { studio.cancel() } label: {
                    Label("Cancel", systemImage: "xmark").padding(.horizontal, 18)
                        .frame(height: 48).background(.white.opacity(0.085), in: .capsule)
                }
            }
            Button {
                editing = false
                studio.toggle()
            } label: {
                HStack(spacing: 9) {
                    if recorder.isBusy && !studio.importing { ProgressView().controlSize(.small) }
                    else { Image(systemName: studio.importing ? "xmark" : recorder.isRecording ? "stop.fill" : "mic.fill") }
                    Text(studio.actionTitle)
                }
                .font(.system(size: 15, weight: .semibold)).foregroundStyle(Color.ink)
                .frame(maxWidth: 275, minHeight: 48)
                .background(studio.active ? Color.coral : Color.sky, in: .capsule)
            }
            .disabled(recorder.isBusy && !studio.importing)
            if !studio.active {
                Button { importing = true } label: {
                    Label("Import audio", systemImage: "waveform.badge.plus")
                        .font(.headline).padding(.horizontal, 22)
                        .frame(height: 48).background(.white.opacity(0.075), in: .capsule)
                }.keyboardShortcut("o")
            }
        }.buttonStyle(.plain)
    }

    private var footer: some View {
        HStack {
            Label("On-device recognition", systemImage: "lock.fill")
            Spacer()
            if let message = studio.notice { Text(message).foregroundStyle(Color.sky).lineLimit(1) }
            else if studio.shortcut.error != nil {
                SettingsLink { Label("Shortcut unavailable", systemImage: "exclamationmark.triangle") }
            } else if studio.shortcut.isEnabled {
                Text(studio.holdToTalk ? "Hold to talk" : "Global shortcut")
                Text(studio.shortcut.display).fontWeight(.medium).foregroundStyle(Color.sky)
            }
        }.foregroundStyle(.secondary).font(.callout)
    }
}

private struct Waves: View {
    let recorder: Recorder
    var body: some View {
        Waveform(level: recorder.level, active: recorder.isRecording)
    }
}
