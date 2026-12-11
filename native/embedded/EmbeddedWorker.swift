// StemgenRT's independent vocal-only partition, run entirely inside the Mac app.
import CryptoKit
import Foundation
import VocalEngine

struct ModelError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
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
        guard !stopped, stream == nil else { throw ModelError(message: "伴奏引擎已经停止或启动。") }
        guard let url = modelURL else { throw ModelError(message: "应用缺少人声模型文件。") }
        let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
        let expected = "f29a3d8fa596ce4672dd4dc77ccf224f2538389940264aad46ab8168311c2148"
        guard bytes.count == 11_019_332,
              SHA256.hash(data: bytes).map({ String(format: "%02x", $0) }).joined() == expected else {
            throw ModelError(message: "人声模型校验失败，请重新解压完整应用。")
        }
        var error = [CChar](repeating: 0, count: 1024)
        let capacity = error.count
        guard let handle = vocal_create(url.path, &error, capacity) else {
            throw ModelError(message: "模型启动失败：\(String(cString: error))")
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
        guard pcm.count == 4096 else { throw ModelError(message: "每次推理需要 512 个立体声采样帧。") }
        var output = Data(count: 4096)
        var error = [CChar](repeating: 0, count: 1024)
        let capacity = error.count
        let succeeded = pcm.withUnsafeBytes { input in
            output.withUnsafeMutableBytes { result in
                vocal_process_adaptive(handle, input.baseAddress!, result.baseAddress!, level.gain,
                                       mode.rawValue, &error, capacity)
            }
        }
        guard succeeded != 0 else { throw ModelError(message: "人声分离失败：\(String(cString: error))") }
        return output
    }

    func process(_ pcm: Data, level: RemovalLevel, mode: AdaptiveMode = .manual) throws -> Data {
        lock.lock()
        defer { lock.unlock() }
        guard let handle = stream else { throw ModelError(message: "伴奏引擎尚未启动。") }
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
