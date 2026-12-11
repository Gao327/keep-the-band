import Foundation
import VocalEngine

private struct AdaptiveCheckError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

// Probes from adaptive.py, using identical dyadic-valued input. The first
// phrase is dominated by backing, the second by the candidate vocal, and the
// final phrase has a different spectrum and a strong residual.
private func checkAdaptiveReference() throws {
    guard let state = adaptive_vocal_create() else {
        throw AdaptiveCheckError("Adaptive controller allocation failed")
    }
    defer { adaptive_vocal_destroy(state) }
    let probeHops = [2, 51, 143, 161, 270, 299]
    let expected: [[Float]] = [
        [-0.002675634, -0.006726477, -0.002675634, -0.006726477],
        [0.039613504, -0.018341772, 0.039613504, -0.018341772],
        [-0.098902680, 0.077120103, -0.099154837, 0.077215903],
        [0.037245087, -0.015002538, 0.037251994, -0.015098398],
        [0.061383855, 0.014644385, 0.061445590, 0.014551382],
        [0.007298375, -0.043872330, 0.007208067, -0.043829195]
    ]
    var maxError: Float = 0, different = false
    var mix = [Float](repeating: 0, count: 256), vocal = mix, local = mix, profile = mix
    // A second pass after reset checks that the first song's profile is discarded.
    for pass in 0..<2 {
        if pass == 1 { adaptive_vocal_reset(state) }
        for h in 0..<300 {
            for i in 0..<128 {
                let n = h*128+i
                let core = h < 160 ? n*3%257-128 : n*11%193-96
                let vs: Float = h < 30 ? 32768 : 4096
                let rs: Float = h >= 30 && h < 160 ? 65536 : 1024
                vocal[i] = Float(4*core + 2*(n*37%127-63))/vs
                vocal[128+i] = Float(3*core - (n*41%193-96))/vs
                mix[2*i] = vocal[i] + Float(n*193%997-498)/rs
                mix[2*i+1] = vocal[128+i] + Float(n*179%983-491)/rs
            }
            adaptive_vocal_process(state, mix, vocal, &local, &profile)
            guard local.allSatisfy({ $0.isFinite }), profile.allSatisfy({ $0.isFinite }) else {
                throw AdaptiveCheckError("Non-finite adaptive samples")
            }
            if h < 30 && local != profile {
                throw AdaptiveCheckError("Profile affected output before a trusted passage")
            }
            if let probe = probeHops.firstIndex(of: h) {
                let sample = [local[37], local[128+103], profile[37], profile[128+103]]
                for j in sample.indices { maxError = max(maxError, abs(sample[j] - expected[probe][j])) }
                different = different || abs(sample[0]-sample[2]) > 0.0001
            }
        }
    }
    guard different, maxError < 0.000002 else {
        throw AdaptiveCheckError("Adaptive reference mismatch: \(maxError)")
    }
    print("PASS · local and trusted-profile reference, no-evidence fallback and reset, max error \(maxError)")
}

func adaptiveSelfTest() throws {
    try checkAdaptiveReference()
    let modes = AdaptiveMode.allCases
    let controls = modes.map { _ in EmbeddedWorker() }
    let switching = EmbeddedWorker()
    defer { controls.forEach { $0.stop() }; switching.stop() }
    for worker in controls + [switching] { try worker.start() }
    let sequence: [AdaptiveMode] = [.manual, .local, .profile, .local, .manual, .profile, .manual]
    var maxError: Float = 0
    for packet in 0..<(sequence.count*5) {
        let section = packet/5, target = sequence[section]
        let earlier = packet.isMultiple(of: 5) && section > 0 ? sequence[section-1] : target
        var input = [Float](repeating: 0, count: 1024)
        for j in input.indices {
            let n = packet*512+j/2
            let core = Float(n*33%229-114) / 1024
            input[j] = j.isMultiple(of: 2) ? core+Float(n*7%277-138)/700 : core-Float(n*3%281-140)/850
        }
        let pcm = input.withUnsafeBytes { Data($0) }
        let expected = try zip(controls, modes).map { worker, mode in
            try worker.process(pcm, level: .balanced, mode: mode)
                .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let actual = try switching.process(pcm, level: .balanced, mode: target)
        try actual.withUnsafeBytes { bytes in
            for i in input.indices {
                let sample = bytes.loadUnaligned(fromByteOffset: i*4, as: Float.self)
                guard sample.isFinite else { throw AdaptiveCheckError("Non-finite switched audio") }
                let to = expected[Int(target.rawValue)][i], from = expected[Int(earlier.rawValue)][i]
                let amount = min(1, Float(i/2+1)/441)
                maxError = max(maxError, abs(sample - (from + (to-from)*amount)))
            }
        }
    }
    guard maxError < 0.000002 else { throw AdaptiveCheckError("Live mode transition error \(maxError)") }
    print("PASS · 3 streaming modes on the same ONNX audio, live transitions max error \(maxError)")
}
