import Foundation
import Darwin

/// A fresh process and a precompiled model directory isolate load and decode.
@main struct MemoryCheck {
    static func report(_ label: String) {
        var info = task_vm_info()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info>.stride / MemoryLayout<integer_t>.stride)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if status == KERN_SUCCESS {
            print("\(label),\(info.phys_footprint),\(info.resident_size),\(info.ledger_phys_footprint_peak)")
        }
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 5, let width = Int(args[3]), let runs = Int(args[4]), runs > 0 else {
            throw WhistleError("Usage: MemoryCheck COMPILED_MODELS WAV BEAM_WIDTH REPETITIONS")
        }
        let samples = try autoreleasepool { try WhistleAudio.read(URL(fileURLWithPath: args[2])) }
        print("phase,footprint_bytes,resident_bytes,lifetime_peak_footprint_bytes")
        report("start")
        try autoreleasepool {
            let model = try autoreleasepool { try Whistle(directory: URL(fileURLWithPath: args[1])) }
            report("load")
            var reference: [Int]?
            for i in 1...runs {
                let result = try model.transcribe(samples, language: "en", beamWidth: width)
                guard !result.truncated, reference == nil || reference == result.ids else {
                    throw WhistleError("Inconsistent transcription or token limit reached")
                }
                reference = result.ids
                if i == 1 || i.isMultiple(of: 10) || i == runs { report("decode_\(i)") }
            }
        }
        report("unload")
    }
}
