import CoreML
import Foundation

func timed<T>(_ operation: () throws -> T) rethrows -> (T, Double) {
    let start = DispatchTime.now().uptimeNanoseconds
    let result = try operation()
    return (result, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9)
}

func report(_ row: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: row, options: .sortedKeys)
    print(String(decoding: data, as: UTF8.self))
}

func compile(_ source: URL, into destination: URL, label: String) throws {
    let manager = FileManager.default
    for asset in ["mel.f32", "engrams.cq2", "tokenizer.json"] {
        try manager.copyItem(at: source.appendingPathComponent(asset),
                             to: destination.appendingPathComponent(asset))
    }
    var total = 0.0
    for name in ["Encoder", "Decoder"] {
        let package = source.appendingPathComponent(name + ".mlpackage")
        let (compiled, seconds) = try timed { try MLModel.compileModel(at: package) }
        defer { try? manager.removeItem(at: compiled) }
        total += seconds
        try manager.copyItem(at: compiled, to: destination.appendingPathComponent(name + ".mlmodelc"))
    }
    try report(["variant": label, "compileSeconds": total])
}

func benchmark(_ directory: URL, label: String, policy: String, audio: URL, repetition: String) throws {
    let units: MLComputeUnits
    switch policy {
    case "cpu": units = .cpuOnly
    case "ne": units = .cpuAndNeuralEngine
    case "all": units = .all
    default: throw WhistleError("Expected cpu, ne or all")
    }
    let samples = try WhistleAudio.read(audio)
    guard samples.count <= 128000 else { throw WhistleError("Choose a clip of at most eight seconds") }
    let duration = Double(samples.count) / 16000
    let (runner, load) = try timed { try Whistle(directory: directory, computeUnits: units) }
    func predict() throws -> Transcript {
        try autoreleasepool { try runner.transcribe(samples) }
    }
    let (first, cold) = try timed(predict)
    let (second, warm) = try timed(predict)
    var usage = rusage()
    guard getrusage(RUSAGE_SELF, &usage) == 0 else { throw WhistleError("Cannot read process RSS") }
    try report(["variant": label, "policy": policy, "clip": audio.lastPathComponent,
                "run": Int(repetition) ?? 0, "seconds": duration, "loadSeconds": load,
                "coldSeconds": cold, "warmSeconds": warm, "warmRTF": warm / duration,
                "peakRSSBytes": usage.ru_maxrss, "tokens": second.ids.count, "language": second.lang,
                "stable": first.ids == second.ids && first.lang == second.lang,
                "truncated": first.truncated || second.truncated])
}

do {
    let args = CommandLine.arguments
    if args.count == 5, args[1] == "compile" {
        try compile(URL(fileURLWithPath: args[2]), into: URL(fileURLWithPath: args[3]), label: args[4])
    } else if args.count == 6 {
        try benchmark(URL(fileURLWithPath: args[1]), label: args[2], policy: args[3],
                      audio: URL(fileURLWithPath: args[4]), repetition: args[5])
    } else {
        throw WhistleError("Use Benchmark/run.sh")
    }
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
