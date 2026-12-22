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

// Swift Float16 is unavailable on Intel macOS. Decode the IEEE-754
// sidecar explicitly there so the Mac app can build both architectures.
private func unpackHalf(_ bits: UInt16) -> Float {
    #if arch(x86_64)
    let sign = UInt32(bits >> 15) << 31
    let exponent = UInt32(bits >> 10) & 31
    let fraction = UInt32(bits & 1023)
    if exponent == 0 { return (sign == 0 ? 1 : -1) * Float(fraction) * 0x1p-24 }
    let biased = exponent == 31 ? 255 : exponent + 112
    return Float(bitPattern: sign | (biased << 23) | (fraction << 13))
    #else
    return Float(Float16(bitPattern: bits))
    #endif
}

private func updateEngrams(_ tokens: [Int], tables: Data, into features: MLMultiArray) {
    let result = features.dataPointer.assumingMemoryBound(to: Float.self)
    result.update(repeating: 0, count: 4096)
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
                    let norm = unpackHalf(raw.load(fromByteOffset: block + rows * 32 + row * 2, as: UInt16.self))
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

private func output(_ provider: MLFeatureProvider, _ name: String, _ shape: [Int],
                    type: MLMultiArrayDataType = .float32) throws -> MLMultiArray {
    guard let value = provider.featureValue(for: name)?.multiArrayValue,
          value.dataType == type, value.shape.map(\.intValue) == shape
    else { throw WhistleError("Expected \(type) \(name) \(shape)") }
    return value
}

private func cacheBytes(_ type: MLMultiArrayDataType) -> Int {
    type == .float16 ? MemoryLayout<UInt16>.stride : MemoryLayout<Float>.stride
}

private func appendCache(_ source: MLMultiArray, to cache: MLMultiArray, position: Int) {
    let strides = source.strides.map(\.intValue)
    let width = source.shape[3].intValue
    let bytes = cacheBytes(cache.dataType)
    let src = source.dataPointer, dst = cache.dataPointer
    for head in 0..<16 {
        let offset = head / 2 * strides[0] + head % 2 * strides[1]
        let slot = (head * 96 + position) * width
        if strides[3] == 1 {
            memcpy(dst + slot * bytes, src + offset * bytes, width * bytes)
        } else {
            for i in 0..<width {
                memcpy(dst + (slot + i) * bytes, src + (offset + i * strides[3]) * bytes, bytes)
            }
        }
    }
}

final class Whistle {
    static let languages = ["en", "de", "fr", "es", "it", "nl", "pl"]
    private let encoder: MLModel
    private let decoder: MLModel
    private let tokenizer: Tokenizer
    private let usesMask: Bool
    private let cacheType: MLMultiArrayDataType
    var cacheElementBytes: Int { cacheBytes(cacheType) }
    private let cancelled: @Sendable () -> Bool

    private func checkCancellation() throws {
        try Task.checkCancellation()
        if cancelled() { throw CancellationError() }
    }
    private let filters: [Double]
    private let tables: Data

    init(directory: URL, computeUnits: MLComputeUnits = .cpuOnly,
         decoderUnits: MLComputeUnits? = nil,
         cancelled: @escaping @Sendable () -> Bool = { false }) throws {
        self.cancelled = cancelled
        func load(_ name: String) throws -> MLModel {
            if cancelled() { throw CancellationError() }
            let config = MLModelConfiguration()
            config.computeUnits = name == "Decoder" ? (decoderUnits ?? computeUnits) : computeUnits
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
        encoder = try autoreleasepool { try load("Encoder") }
        decoder = try autoreleasepool { try load("Decoder") }
        let enc = encoder.modelDescription.outputDescriptionsByName
        let dec = decoder.modelDescription.inputDescriptionsByName
        let out = decoder.modelDescription.outputDescriptionsByName
        guard let type = enc["cross_k"]?.multiArrayConstraint?.dataType,
              type == .float16 || type == .float32,
              enc["cross_v"]?.multiArrayConstraint?.dataType == type,
              ["cross_k", "cross_v", "past_k", "past_v"].allSatisfy({ dec[$0]?.multiArrayConstraint?.dataType == type }),
              ["new_k", "new_v"].allSatisfy({ out[$0]?.multiArrayConstraint?.dataType == type })
        else { throw WhistleError("Mismatched cache types. Install both models from the same release.") }
        cacheType = type
        usesMask = encoder.modelDescription.inputDescriptionsByName["valid"] != nil
        guard usesMask == (decoder.modelDescription.inputDescriptionsByName["audio_mask"] != nil)
        else { throw WhistleError("Mismatched encoder and decoder. Install both from the same release.") }
    }

    private func makeCache(_ width: Int) throws -> MLMultiArray {
        let cache = try MLMultiArray(shape: [8, 2, 96, NSNumber(value: width)], dataType: cacheType)
        memset(cache.dataPointer, 0, cache.count * cacheBytes(cacheType))
        return cache
    }

    /// The original export treated all 800 frames as valid. New releases keep
    /// the same capacity, but isolate padding at every temporal operation.
    private func encode(_ samples: [Float]) throws -> [String: MLMultiArray] {
        try checkCancellation()
        let frames = usesMask ? min(800, samples.count / 160) : 800
        let mel = try tensor([800, 80], WhistleAudio.mel(samples, filters: filters, frames: frames))
        var inputs = ["mel": mel]
        if usesMask {
            inputs["valid"] = try tensor([800], (0..<800).map { $0 < frames ? 1 : 0 })
        }
        let encoded = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        var memory = [
            "cross_k": try output(encoded, "cross_k", [8, 8, 100, 48], type: cacheType),
            "cross_v": try output(encoded, "cross_v", [8, 8, 100, 64], type: cacheType)
        ]
        if usesMask {
            memory["audio_mask"] = try tensor([100], (0..<100).map { $0 * 8 < frames ? 0 : -10000 })
        }
        return memory
    }

    /// One eight-second window of mono 16 kHz PCM. Call off the main thread.
    func transcribe(_ samples: [Float], language: String = "auto", beamWidth: Int = 1) throws -> Transcript {
        // Bound the lifetime of autoreleased Core ML feature providers, even
        // for batch clients running a long loop outside an AppKit run loop.
        try autoreleasepool {
            try decodeWindow(samples, language: language, beamWidth: beamWidth)
        }
    }

    private func decodeWindow(_ samples: [Float], language: String, beamWidth: Int) throws -> Transcript {
        try checkCancellation()
        guard language == "auto" || Self.languages.contains(language) else { throw WhistleError("Unknown language") }
        guard (1...3).contains(beamWidth) || beamWidth == 5 else { throw WhistleError("Invalid beam settings") }
        guard samples.count >= 320, samples.prefix(128000).contains(where: { abs($0) > 1e-6 }) else {
            return Transcript(lang: "", ids: [], text: "", truncated: false)
        }
        if beamWidth != 1 {
            return try transcribeBeam(samples, language: language, width: beamWidth)
        }
        let forced = Self.languages.firstIndex(of: language)
        var inputs = try encode(samples)
        let keys = try makeCache(48)
        let values = try makeCache(64)
        let token = try MLMultiArray(shape: [1], dataType: .int32)
        let pos = try MLMultiArray(shape: [1], dataType: .int32)
        inputs["past_k"] = keys
        inputs["past_v"] = values
        inputs["token"] = token
        inputs["pos"] = pos
        inputs["prev"] = try tensor([8, 2, 608])
        var tokens = [2]
        let features = try tensor([2, 4, 512])
        let attention = try tensor([97], [Float](repeating: -10000, count: 96) + [0])
        inputs["efeat"] = features
        inputs["mask"] = attention
        var ended = false
        for t in 0..<96 {
            try checkCancellation()
            let next: Int = try autoreleasepool {
                token[0] = NSNumber(value: tokens[t])
                pos[0] = NSNumber(value: t)
                updateEngrams(tokens, tables: tables, into: features)
                let step = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
                inputs["prev"] = try output(step, "prev_out", [8, 2, 608])
                appendCache(try output(step, "new_k", [8, 2, 1, 48], type: cacheType), to: keys, position: t)
                appendCache(try output(step, "new_v", [8, 2, 1, 64], type: cacheType), to: values, position: t)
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
            attention[t] = 0
        }
        let ids = Array(tokens.dropFirst(2))
        return try Transcript(lang: Self.languages[tokens[1] - 8192], ids: ids,
                              text: tokenizer.decode(ids), truncated: !ended)
    }
}

// Widths 2 and 3 use a cumulative log-probability search with a 3-nat pruning threshold.
extension Whistle {
    private func transcribeBeam(_ samples: [Float], language: String, width: Int) throws -> Transcript {
        // Width 5 keeps completed sequences separately and ranks them by
        // mean log probability. Widths 2–3 prune early for smaller devices.
        let normalized = width == 5
        let fanout = normalized ? width + 1 : width
        let forced = Self.languages.firstIndex(of: language)
        let memory = try encode(samples)
        var finished = [(score: Double, tokens: [Int])]()
        let token = try MLMultiArray(shape: [1], dataType: .int32)
        let pos = try MLMultiArray(shape: [1], dataType: .int32)
        struct Beam {
            var score: Double
            var tokens: [Int]
            var prev, keys, values: MLMultiArray
        }
        // Fork a cache only when siblings actually diverge. The last reader
        // can extend its parent's buffers in place. This bounds live cache pairs
        // to the beam width, even with five hypotheses.
        func clone(_ src: MLMultiArray) throws -> MLMultiArray {
            let dst = try MLMultiArray(shape: src.shape, dataType: cacheType)
            // Both caches come from our own contiguous allocations.
            let d = src.shape[3].intValue
            guard src.dataType == cacheType, src.strides == dst.strides,
                  src.strides.map(\.intValue) == [192*d, 96*d, d, 1] else { throw WhistleError("Unexpected cache layout") }
            memcpy(dst.dataPointer, src.dataPointer, src.count * cacheBytes(cacheType))
            return dst
        }
        var beams = [try Beam(score: 0, tokens: [2], prev: tensor([8, 2, 608]),
                              keys: makeCache(48), values: makeCache(64))]
        let features = try tensor([2, 4, 512])
        let attention = try tensor([97], [Float](repeating: -10000, count: 96) + [0])
        for t in 0..<96 {
            try checkCancellation()
            pos[0] = NSNumber(value: t)
            var candidates = [Beam]()
            for (index, beam) in beams.enumerated() {
                try checkCancellation()
                if beam.tokens.last == 1 {
                    candidates.append(beam)
                    continue
                }
                try autoreleasepool {
                    token[0] = NSNumber(value: beam.tokens[t])
                    var inputs = memory
                    inputs["prev"] = beam.prev
                    inputs["past_k"] = beam.keys
                    inputs["past_v"] = beam.values
                    inputs["token"] = token
                    inputs["pos"] = pos
                    inputs["mask"] = attention
                    updateEngrams(beam.tokens, tables: tables, into: features)
                    inputs["efeat"] = features
                    let step = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
                    let shared = beams.dropFirst(index + 1).contains { $0.keys === beam.keys }
                    let keys = try shared ? clone(beam.keys) : beam.keys
                    let values = try shared ? clone(beam.values) : beam.values
                    appendCache(try output(step, "new_k", [8,2,1,48], type: cacheType), to: keys, position: t)
                    appendCache(try output(step, "new_v", [8,2,1,64], type: cacheType), to: values, position: t)
                    let prev = try output(step, "prev_out", [8,2,608])
                    let logits = try output(step, "logits", [8199])
                    let scores = logits.dataPointer.assumingMemoryBound(to: Float.self)
                    let stride = logits.strides[0].intValue
                    let range = t == 0 ? 8192..<8199 : 0..<8192
                    var best = [Int]()
                    var minimum = Float.infinity
                    for i in range {
                        let v = scores[i * stride]
                        guard v.isFinite else { throw WhistleError("Nonfinite logit") }
                        minimum = min(minimum, v)
                        if best.count == fanout && v <= scores[best[fanout - 1] * stride] { continue }
                        let index = best.firstIndex { scores[$0 * stride] < v } ?? best.count
                        best.insert(i, at: index)
                        if best.count > fanout { best.removeLast() }
                    }
                    let maximum = scores[best[0] * stride]
                    guard maximum > minimum else { throw WhistleError("Uniform logits") }
                    if t == 0 {
                        let lang = forced.map { 8192 + $0 } ?? best[0]
                        candidates.append(Beam(score: 0, tokens: [2,lang], prev: prev, keys: keys, values: values))
                        return
                    }
                    var total = 0.0
                    for i in range { total += exp(Double(scores[i * stride]) - Double(maximum)) }
                    let normalizer = Double(maximum) + log(total)
                    for i in best {
                        let score = beam.score + Double(scores[i * stride]) - normalizer
                        candidates.append(Beam(score: score, tokens: beam.tokens + [i],
                                               prev: prev, keys: keys, values: values))
                    }
                }
            }
            candidates.sort { $0.score > $1.score }
            if normalized {
                beams.removeAll(keepingCapacity: true)
                for item in candidates {
                    if item.tokens.last == 1 {
                        let length = max(1, item.tokens.count - 3)
                        finished.append((item.score / Double(length), item.tokens))
                    } else {
                        beams.append(item)
                        if beams.count == width { break }
                    }
                }
                if finished.count >= width || beams.isEmpty { break }
            } else {
                beams = candidates.prefix(width).filter { $0.score >= candidates[0].score - 3 }
                if beams[0].tokens.last == 1 { break }
            }
            attention[t] = 0
        }
        if normalized && finished.count < width {
            for item in beams.prefix(width - finished.count) {
                finished.append((item.score / Double(max(1, item.tokens.count - 2)), item.tokens))
            }
        }
        var tokens = finished.max(by: { $0.score < $1.score })?.tokens ?? beams[0].tokens
        let ended = tokens.last == 1
        if ended { tokens.removeLast() }
        let ids = Array(tokens.dropFirst(2))
        return try Transcript(lang: Self.languages[tokens[1] - 8192], ids: ids,
                              text: tokenizer.decode(ids), truncated: !ended)
    }
}
