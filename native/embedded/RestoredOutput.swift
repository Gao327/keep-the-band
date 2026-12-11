import Foundation
import VocalEngine

enum RestorationMode: Int32 {
    case off = 0, direct = 1, protectedFlow = 2

    // The raw value is the segment index. The native probe also exposes the
    // historical flow models, whose DSP mode numbers remain stable.
    var dspMode: Int32 {
        switch self {
        case .off: return 0
        case .direct: return 1
        case .protectedFlow: return 4
        }
    }
}

final class RestoredOutput {
    private let state: OpaquePointer
    private var mix = [Float](repeating: 0, count: 1024)
    private var voice = [Float](repeating: 0, count: 1024)
    private var corrected = [Float](repeating: 0, count: 1024)
    private var delayed = [Float](repeating: 0, count: 1024)
    private var lastGain: Float?

    init(mode: RestorationMode) throws {
        guard let state = refine_create(mode.dspMode) else {
            throw ModelError(message: "无法启动伴奏修复模型。")
        }
        self.state = state
    }

    deinit { refine_destroy(state) }

    func process(_ separator: OpaquePointer, _ pcm: Data, level: RemovalLevel,
                 mode: AdaptiveMode) throws -> Data {
        guard pcm.count == 4096 else { throw ModelError(message: "每次推理需要 512 个立体声采样帧。") }
        var error = [CChar](repeating: 0, count: 1024)
        let capacity = error.count
        let ok = pcm.withUnsafeBytes { input in
            vocal_process_components(separator, input.baseAddress!, nil, 1, mode.rawValue,
                                     &mix, &voice, &error, capacity)
        }
        guard ok != 0 else { throw ModelError(message: "人声分离失败：\(String(cString: error))") }
        let status = refine_process_512(state, mix, voice, &corrected, &delayed)
        guard status >= 0 else { throw ModelError(message: "伴奏修复失败。") }
        let target = level.gain
        let previous = lastGain ?? target
        lastGain = target
        // Apply slider changes on the playback timeline, after the lookahead.
        for frame in 0..<512 {
            let blend = min(Float(frame + 1) / 441, 1)
            let gain = previous + (target - previous) * blend
            let i = frame * 2
            delayed[i] -= gain * corrected[i]
            delayed[i + 1] -= gain * corrected[i + 1]
        }
        return delayed.withUnsafeBytes { Data($0) }
    }
}
