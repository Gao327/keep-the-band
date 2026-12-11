// StemgenRT's independent vocal-only partition, run entirely inside the Mac app.
import CryptoKit
import Foundation
import VocalEngine

// Keep the native API's fixed diagnostics localizable and preserve third-party
// ONNX Runtime messages verbatim when no app-specific explanation is available.
func modelRuntimeError(_ context: String, _ error: [CChar]) -> AppTextError {
    let detail = String(cString: error)
    switch detail {
    case "Insufficient memory": return AppTextError("error.model.memory")
    case "Insufficient adaptation memory": return AppTextError("error.model.adaptationMemory")
    case "Insufficient model-state memory": return AppTextError("error.model.stateMemory")
    case "Removal gain must be between zero and one": return AppTextError("error.model.gain")
    case "Unknown vocal adaptation mode": return AppTextError("error.model.mode")
    default:
        let prefix = "ONNX Runtime C API v", suffix = " unavailable"
        if detail.hasPrefix(prefix), detail.hasSuffix(suffix),
           let version = Int(detail.dropFirst(prefix.count).dropLast(suffix.count)) {
            return AppTextError("error.model.apiVersion", version)
        }
        return AppTextError(context, detail)
    }
}

enum RemovalLevel: Int, CaseIterable {
    case half = 50, balanced = 75, full = 100
    var gain: Float { Float(rawValue) / 100 }
}

enum AdaptiveMode: Int32, CaseIterable {
    case manual = 0, local = 1, profile = 2
}

final class EmbeddedWorker {
    private let modelURL: URL?
    private let restoration: RestorationMode
    private var restoredOutput: RestoredOutput?
    private let lock = NSLock()
    private var stream: OpaquePointer?
    private var stopped = false

    init(restoration: RestorationMode = .off) {
        self.restoration = restoration
        modelURL = Bundle.main.url(forResource: "vocals", withExtension: "onnx")
    }

    func start() throws {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped, stream == nil else { throw AppTextError("error.model.started") }
        guard let url = modelURL else { throw AppTextError("error.model.missing") }
        let bytes: Data
        do {
            bytes = try Data(contentsOf: url, options: .mappedIfSafe)
        } catch let error as NSError {
            throw AppTextError("error.model.read", error.domain, String(error.code))
        }
        let expected = "f29a3d8fa596ce4672dd4dc77ccf224f2538389940264aad46ab8168311c2148"
        guard bytes.count == 11_019_332,
              SHA256.hash(data: bytes).map({ String(format: "%02x", $0) }).joined() == expected else {
            throw AppTextError("error.model.checksum")
        }
        var error = [CChar](repeating: 0, count: 1024)
        let capacity = error.count
        guard let handle = vocal_create(url.path, &error, capacity) else {
            throw modelRuntimeError("error.model.start", error)
        }
        do {
            _ = try Self.run(handle, Data(repeating: 0, count: 4096), level: .full)
            vocal_reset(handle)
            if restoration != .off {
                restoredOutput = try RestoredOutput(mode: restoration)
            }
            stream = handle
        } catch {
            vocal_destroy(handle)
            throw error
        }
    }

    private static func run(_ handle: OpaquePointer, _ pcm: Data, level: RemovalLevel,
                            mode: AdaptiveMode = .manual) throws -> Data {
        guard pcm.count == 4096 else { throw AppTextError("error.model.frameCount") }
        var output = Data(count: 4096)
        var error = [CChar](repeating: 0, count: 1024)
        let capacity = error.count
        let succeeded = pcm.withUnsafeBytes { input in
            output.withUnsafeMutableBytes { result in
                vocal_process_adaptive(handle, input.baseAddress!, result.baseAddress!, level.gain,
                                       mode.rawValue, &error, capacity)
            }
        }
        guard succeeded != 0 else { throw modelRuntimeError("error.model.separate", error) }
        return output
    }

    func process(_ pcm: Data, level: RemovalLevel, mode: AdaptiveMode = .manual) throws -> Data {
        lock.lock()
        defer { lock.unlock() }
        guard let handle = stream else { throw AppTextError("error.model.inactive") }
        if let restoredOutput {
            return try restoredOutput.process(handle, pcm, level: level, mode: mode)
        }
        return try Self.run(handle, pcm, level: level, mode: mode)
    }

    func stop() {
        lock.lock()
        defer { lock.unlock() }
        stopped = true
        restoredOutput = nil
        if let handle = stream {
            vocal_destroy(handle)
            stream = nil
        }
    }

    deinit { stop() }
}
