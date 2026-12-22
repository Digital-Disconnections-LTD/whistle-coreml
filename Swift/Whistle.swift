import CoreML
import Foundation

struct WhistleError: LocalizedError {
    let errorDescription: String?
    init(_ description: String) { errorDescription = description }
}

struct Transcript: Encodable {
    let lang: String
    let ids: [Int]
    let text: String
    let truncated: Bool  // Decoder reached its context limit before EOS.
}

struct Tokenizer: Decodable {
    let pieces: [String]
    let types: [Int]
    let add_dummy_prefix: Bool

    func decode(_ ids: [Int]) throws -> String {
        var bytes = [UInt8]()
        for i in ids {
            guard types.indices.contains(i), pieces.indices.contains(i)
            else { throw WhistleError("Missing token \(i)") }
            switch types[i] {
            case 1, 2: continue
            case 4:
                guard let byte = UInt8(pieces[i].dropFirst(3).prefix(2), radix: 16)
                else { throw WhistleError("Invalid byte token \(i)") }
                bytes.append(byte)
            default: bytes.append(contentsOf: pieces[i].utf8)
            }
        }
        var text = String(decoding: bytes, as: UTF8.self).replacingOccurrences(of: "▁", with: " ")
        if add_dummy_prefix && text.utf8.first == 32 { text.unicodeScalars.removeFirst() }
        return text
    }
}

func engramFeatures(_ tokens: [Int], tables: Data) -> [Float] {
    var result = [Float](repeating: 0, count: 4096)
    tables.withUnsafeBytes { raw in
        let rows = 4 * 18432
        for j in 0..<4 {
            let p = tokens.count - 1 - 3 * j
            for i in 0..<4 {
                let order = 2 + i / 2
                guard p >= order - 1 else { continue }
                var hash = 0x9E3779B9 &* UInt32(i + 1)
                for offset in 0..<order {
                    hash = (hash ^ UInt32(tokens[p - offset])) &* 0x01000193
                }
                let slot = Int((hash ^ (hash >> 15)) % 18432)
                for e in 0..<2 {
                    let block = 16 + e * rows * 34
                    let row = i * 18432 + slot
                    let norm = Float(raw.load(fromByteOffset: block + rows * 32 + row * 2, as: Float16.self))
                    let dst = ((e * 4 + j) * 4 + i) * 128
                    // Four two-bit indices per byte, least-significant first.
                    for k in 0..<128 {
                        let packed = raw[block + row * 32 + k / 4]
                        let index = Int((packed >> (2 * (k % 4))) & 3)
                        result[dst + k] = raw.load(fromByteOffset: index * 4, as: Float.self) * norm
                    }
                    // In-place normalized Walsh-Hadamard transform.
                    var half = 1
                    while half < 128 {
                        for base in stride(from: dst, to: dst + 128, by: half * 2) {
                            for k in base..<(base + half) {
                                let a = result[k], b = result[k + half]
                                result[k] = a + b
                                result[k + half] = a - b
                            }
                        }
                        half *= 2
                    }
                    for k in dst..<(dst + 128) { result[k] /= sqrt(128) }
                }
            }
        }
    }
    return result
}

private func tensor(_ shape: [Int], _ values: [Float]? = nil) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float32)
    let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
    if let values {
        precondition(values.count == array.count)
        pointer.update(from: values, count: array.count)
    } else {
        pointer.update(repeating: 0, count: array.count)
    }
    return array
}

private func output(_ provider: MLFeatureProvider, _ name: String, _ shape: [Int]) throws -> MLMultiArray {
    guard let value = provider.featureValue(for: name)?.multiArrayValue,
          value.dataType == .float32, value.shape.map(\.intValue) == shape
    else { throw WhistleError("Expected float32 \(name) \(shape)") }
    return value
}

private func appendCache(_ source: MLMultiArray, to cache: MLMultiArray, position: Int) {
    let strides = source.strides.map(\.intValue)
    let width = source.shape[3].intValue
    let src = source.dataPointer.assumingMemoryBound(to: Float.self)
    let dst = cache.dataPointer.assumingMemoryBound(to: Float.self)
    for head in 0..<16 {
        let offset = head / 2 * strides[0] + head % 2 * strides[1]
        let slot = (head * 96 + position) * width
        for i in 0..<width { dst[slot + i] = src[offset + i * strides[3]] }
    }
}

final class Whistle {
    static let languages = ["en", "de", "fr", "es", "it", "nl", "pl"]
    private let encoder: MLModel
    private let decoder: MLModel
    private let tokenizer: Tokenizer
    private let filters: [Double]
    private let tables: Data

    init(directory: URL, computeUnits: MLComputeUnits = .cpuOnly) throws {
        func load(_ name: String) throws -> MLModel {
            let config = MLModelConfiguration()
            config.computeUnits = computeUnits
            let compiled = directory.appendingPathComponent(name + ".mlmodelc")
            if FileManager.default.fileExists(atPath: compiled.path) {
                return try MLModel(contentsOf: compiled, configuration: config)
            }
            let package = directory.appendingPathComponent(name + ".mlpackage")
            let temp = try MLModel.compileModel(at: package)
            defer { try? FileManager.default.removeItem(at: temp) }
            return try MLModel(contentsOf: temp, configuration: config)
        }
        let data = try Data(contentsOf: directory.appendingPathComponent("mel.f32"))
        tables = try Data(contentsOf: directory.appendingPathComponent("engrams.cq2"), options: .mappedIfSafe)
        guard data.count == 257 * 80 * 4, tables.count == 16 + 2 * 4 * 18432 * 34
        else { throw WhistleError("Incorrect filter or engram file size") }
        filters = data.withUnsafeBytes { $0.bindMemory(to: Float.self).map(Double.init) }
        tokenizer = try JSONDecoder().decode(Tokenizer.self, from: Data(contentsOf: directory.appendingPathComponent("tokenizer.json")))
        encoder = try load("Encoder")
        decoder = try load("Decoder")
    }

    /// One eight-second window of mono 16 kHz PCM. Call off the main thread.
    func transcribe(_ samples: [Float], language: String = "auto") throws -> Transcript {
        let forced = Self.languages.firstIndex(of: language)
        guard language == "auto" || forced != nil else { throw WhistleError("Unknown language \(language)") }
        let mel = try tensor([800, 80], WhistleAudio.mel(samples, filters: filters))
        let encoded = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: ["mel": mel]))
        let keys = try tensor([8, 2, 96, 48])
        let values = try tensor([8, 2, 96, 64])
        let token = try MLMultiArray(shape: [1], dataType: .int32)
        let pos = try MLMultiArray(shape: [1], dataType: .int32)
        var inputs = [
            "cross_k": try output(encoded, "cross_k", [8, 8, 100, 48]),
            "cross_v": try output(encoded, "cross_v", [8, 8, 100, 64]),
            "past_k": keys, "past_v": values, "token": token, "pos": pos,
            "prev": try tensor([8, 2, 608])
        ]
        var tokens = [2]
        var mask = [Float](repeating: -10000, count: 96) + [0]
        var ended = false
        for t in 0..<96 {
            let next: Int = try autoreleasepool {
                token[0] = NSNumber(value: tokens[t])
                pos[0] = NSNumber(value: t)
                inputs["efeat"] = try tensor([2, 4, 512], engramFeatures(tokens, tables: tables))
                inputs["mask"] = try tensor([97], mask)
                let step = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
                inputs["prev"] = try output(step, "prev_out", [8, 2, 608])
                appendCache(try output(step, "new_k", [8, 2, 1, 48]), to: keys, position: t)
                appendCache(try output(step, "new_v", [8, 2, 1, 64]), to: values, position: t)
                let logits = try output(step, "logits", [8199])
                let range = t == 0 ? 8192..<8199 : 0..<8192
                let scores = logits.dataPointer.assumingMemoryBound(to: Float.self)
                let stride = logits.strides[0].intValue
                var best = range.lowerBound
                var minimum = Float.infinity
                for i in range {
                    guard scores[i * stride].isFinite else { throw WhistleError("Nonfinite logit at step \(t)") }
                    minimum = min(minimum, scores[i * stride])
                    if scores[i * stride] > scores[best * stride] { best = i }
                }
                // An overflowing half-precision normalization can produce all-zero logits.
                guard scores[best * stride] > minimum else {
                    throw WhistleError("Uniform logits at step \(t). Check model precision and compute units.")
                }
                if t == 0, let forced { return 8192 + forced }
                return best
            }
            if next == 1 { ended = true; break }
            tokens.append(next)
            mask[t] = 0
        }
        let ids = Array(tokens.dropFirst(2))
        return try Transcript(lang: Self.languages[tokens[1] - 8192], ids: ids,
                              text: tokenizer.decode(ids), truncated: !ended)
    }
}
