import Foundation

do {
    let args = CommandLine.arguments
    let units = args.count > 4 ? args[4] : "cpu"
    guard (3...5).contains(args.count), ["cpu", "all"].contains(units) else {
        throw WhistleError("Usage: whistle MODEL_DIR AUDIO [auto|en|de|fr|es|it|nl|pl] [cpu|all]")
    }
    let samples = try WhistleAudio.read(URL(fileURLWithPath: args[2]))
    if samples.count > 128000 {
        FileHandle.standardError.write(Data("Using only the first eight seconds.\n".utf8))
    }
    let start = ProcessInfo.processInfo.systemUptime
    let runner = try Whistle(directory: URL(fileURLWithPath: args[1]), computeUnits: units == "cpu" ? .cpuOnly : .all)
    let loaded = ProcessInfo.processInfo.systemUptime
    let result = try runner.transcribe(samples, language: args.count > 3 ? args[3] : "auto")
    let end = ProcessInfo.processInfo.systemUptime
    var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result)) as! [String: Any]
    json["loadSeconds"] = loaded - start
    json["inferenceSeconds"] = end - loaded
    print(String(decoding: try JSONSerialization.data(withJSONObject: json, options: .sortedKeys), as: UTF8.self))
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
