import Foundation

/// Run both decoders on the clips prepared by source/evaluate.py.
@main struct Evaluate {
    struct Clip: Decodable {
        let locale: String
        let file: String
        var name: String { "\(locale)-\(file)" }
    }

    struct Prediction: Encodable {
        let file: String
        let width: Int
        let greedy, beam: [Int]
        let sec1, secBeam: Double
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard (3...4).contains(args.count),
              let width = Int(args.count == 4 ? args[3] : "3"), [2, 3, 5].contains(width) else {
            throw WhistleError("Usage: Evaluate MODELS FLEURS_DIRECTORY [2|3|5]")
        }
        let models = URL(fileURLWithPath: args[1])
        let root = URL(fileURLWithPath: args[2])
        let manifest = try Data(contentsOf: root.appendingPathComponent("selection.json"))
        let clips = try JSONDecoder().decode([Clip].self, from: manifest)
        let selected = root.appendingPathComponent("selected")
        let runner = try Whistle(directory: models, computeUnits: .cpuOnly)
        let encoder = JSONEncoder()
        let clock = ProcessInfo.processInfo

        // Match the original trial order, ignoring any stale WAVs in selected/.
        for clip in clips.sorted(by: { $0.name < $1.name }) {
            guard !clip.name.contains("/") else { throw WhistleError("Expected a clip basename") }
            let language = String(clip.locale.prefix(2))
            let samples = try autoreleasepool { try WhistleAudio.read(selected.appendingPathComponent(clip.name)) }
            guard (320...128000).contains(samples.count), samples.allSatisfy(\.isFinite) else {
                throw WhistleError("Invalid evaluation audio in \(clip.name)")
            }
            let start = clock.systemUptime
            let greedy = try runner.transcribe(samples, language: language, beamWidth: 1)
            let middle = clock.systemUptime
            let beam = try runner.transcribe(samples, language: language, beamWidth: width)
            let end = clock.systemUptime
            let prediction = Prediction(file: clip.name, width: width, greedy: greedy.ids, beam: beam.ids,
                                        sec1: middle - start, secBeam: end - middle)
            print(String(decoding: try encoder.encode(prediction), as: UTF8.self))
        }
    }
}
