import Foundation
import VocalEngine

private struct RestorationCheckError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

private let packetFrames = 512
private let packetSamples = 2 * packetFrames
private let separatorDelay = 128
private let restorationDelay = 25 * packetFrames

private func restorationInput(packets: Int) -> [Float] {
    var input = [Float]()
    input.reserveCapacity(packets * packetSamples)
    for frame in 0..<(packets * packetFrames) {
        let phase = 2 * Double.pi * Double(frame) / 44_100
        let voice = 0.15 * sin(214 * phase + 1.3 * sin(4 * phase)) + 0.08 * sin(428 * phase)
        let transient = frame % 1709 < 60 ? 0.09 : 0.0
        input.append(Float(voice + 0.12 * sin(181 * phase) + transient))
        input.append(Float(voice + 0.10 * sin(283 * phase) - transient))
    }
    return input
}

private func checkedSamples(_ bytes: Data) throws -> [Float] {
    guard bytes.count == packetSamples * MemoryLayout<Float>.size else {
        throw RestorationCheckError("Restoration returned \(bytes.count) bytes for 512 stereo frames")
    }
    let samples = bytes.withUnsafeBytes { raw in
        (0..<packetSamples).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
    }
    guard samples.allSatisfy({ $0.isFinite }) else {
        throw RestorationCheckError("Restoration returned non-finite audio")
    }
    return samples
}

private func checkRestorationMix(_ mode: RestorationMode, input: [Float]) throws -> [Float] {
    let full = EmbeddedWorker(restoration: mode), mixed = EmbeddedWorker(restoration: mode)
    defer { full.stop(); mixed.stop() }
    try full.start()
    try mixed.start()

    let extraFrames = mode == .off ? 0 : restorationDelay
    let delaySamples = 2 * (separatorDelay + extraFrames)
    let levels: [RemovalLevel] = [.balanced, .full, .half, .balanced, .half, .full]
    let adaptation: [AdaptiveMode] = [.manual, .local, .profile, .manual]
    var previousGain = levels[0].gain
    var maxError: Float = 0, primingPeak: Float = 0
    var backing = [Float]()
    backing.reserveCapacity(input.count)
    for packet in 0..<(input.count / packetSamples) {
        let offset = packet * packetSamples
        let pcm = input[offset..<(offset + packetSamples)].withUnsafeBytes { Data($0) }
        let level = levels[(packet / 5) % levels.count]
        let adaptiveMode = adaptation[(packet / 20) % adaptation.count]
        let reference = try checkedSamples(full.process(pcm, level: .full, mode: adaptiveMode))
        let output = try checkedSamples(mixed.process(pcm, level: level, mode: adaptiveMode))
        for i in output.indices {
            let delayedIndex = offset + i - delaySamples
            let dry: Float = delayedIndex >= 0 ? input[delayedIndex] : 0
            let ramp = min(1, Float(i / 2 + 1) / 441)
            let gain = previousGain + (level.gain - previousGain) * ramp
            let expected = dry + gain * (reference[i] - dry)
            maxError = max(maxError, abs(output[i] - expected))
            // The first STFT window can anticipate the onset. Before the
            // first valid restoration packet, the worker must return silence.
            if offset + i < 2 * extraFrames {
                primingPeak = max(primingPeak, abs(reference[i]), abs(output[i]))
            }
        }
        previousGain = level.gain
        backing.append(contentsOf: reference)
    }
    guard maxError < 0.000002, primingPeak == 0 else {
        throw RestorationCheckError("\(mode): mixing error \(maxError), priming peak \(primingPeak)")
    }
    print("PASS · \(mode), 50/75/100% with 441-frame ramps, dry delay \(delaySamples / 2) frames, max error \(maxError)")
    return backing
}

// Supply known, aligned components so the test isolates the decision to
// protect an instrument from errors made earlier by the vocal separator.
private func checkInstrumentProtection() throws {
    guard let state = refine_create(RestorationMode.protectedFlow.dspMode) else {
        throw RestorationCheckError("Instrument protection unavailable")
    }
    defer { refine_destroy(state) }
    guard let oldFlow = refine_create(3) else { throw RestorationCheckError("Original flow unavailable") }
    defer { refine_destroy(oldFlow) }
    let packets = 260
    var mix = [Float](repeating: 0, count: packetSamples)
    var vocal = mix, corrected = mix, previous = mix, delayed = mix
    var source = [Float]()
    source.reserveCapacity(packets * packetSamples)
    var cleanMatches = 0, vocalEnergy = 0.0, vocalFrames = 0
    var guardedLeak = 0.0, previousLeak = 0.0, leakFrames = 0
    for packet in 0..<packets {
        for frame in 0..<packetFrames {
            let n = packet * packetFrames + frame
            let phase = Double(n) * 2 * Double.pi / 44_100
            let envelope = 0.7 + 0.3 * sin(4 * phase)
            let note = 177 * phase + 0.9 * sin(5 * phase)
            let singer = packet >= 90 && packet < 170
                ? Float(envelope * (0.3 * sin(note) + 0.16 * sin(2 * note) + 0.1 * sin(3 * note))) : 0
            let left = Float(0.065 * sin(330 * phase) + 0.035 * sin(523 * phase))
            let right = Float(0.075 * sin(247 * phase) + 0.03 * sin(415 * phase))
            let shimmer = Float((n * 641 % 4093) - 2046) / 98_304
            mix[2 * frame] = left + shimmer + singer
            mix[2 * frame + 1] = right - shimmer + singer
            // The last instrumental section has a small, nonzero false vocal
            // estimate to measure whether the learned gate reduces false changes.
            vocal[2 * frame] = packet >= 170 ? 0.01 * mix[2 * frame] : singer
            vocal[2 * frame + 1] = packet >= 170 ? 0.01 * mix[2 * frame + 1] : singer
        }
        source.append(contentsOf: mix)
        let status = refine_process_512(state, mix, vocal, &corrected, &delayed)
        let oldStatus = refine_process_512(oldFlow, mix, vocal, &previous, nil)
        guard status >= 0, status == oldStatus else {
            throw RestorationCheckError("Instrument protection packet or alignment failure")
        }
        guard status == 1 else { continue }
        let sourcePacket = packet - restorationDelay / packetFrames
        let offset = sourcePacket * packetSamples
        // Allow the model to see both sides of each transition.
        if (0..<55).contains(sourcePacket) {
            for i in corrected.indices {
                let rendered = delayed[i] - corrected[i]
                if rendered.bitPattern == source[offset + i].bitPattern { cleanMatches += 1 }
            }
        } else if (120..<140).contains(sourcePacket) {
            for sample in corrected { vocalEnergy += Double(sample) * Double(sample) }
            vocalFrames += packetFrames
        } else if (210..<235).contains(sourcePacket) {
            for i in corrected.indices {
                guardedLeak += Double(corrected[i]) * Double(corrected[i])
                previousLeak += Double(previous[i]) * Double(previous[i])
            }
            leakFrames += packetFrames
        }
    }
    let vocalRMS = sqrt(vocalEnergy / Double(2 * max(vocalFrames, 1)))
    guard cleanMatches == 55 * packetSamples, vocalFrames == 20 * packetFrames, vocalRMS > 0.02,
          leakFrames == 25 * packetFrames, previousLeak > 0, guardedLeak < previousLeak else {
        throw RestorationCheckError("Instrument protection: exact samples \(cleanMatches), active vocal RMS \(vocalRMS), leak energies \(guardedLeak)/\(previousLeak)")
    }
    print("PASS · \(cleanMatches / 2) exact instrumental frames, active vocal RMS \(vocalRMS), false-vocal correction RMS ratio \(sqrt(guardedLeak / previousLeak))")
}

func restorationSelfTest() throws {
    try checkInstrumentProtection()
    let input = restorationInput(packets: 88)
    let off = try checkRestorationMix(.off, input: input)
    let direct = try checkRestorationMix(.direct, input: input)
    let flow = try checkRestorationMix(.protectedFlow, input: input)

    // Align the bypass to the two restored outputs before measuring whether
    // each mode actually applied a correction. This guards against a no-op
    // or mapping both picker segments to the same model.
    let extraSamples = 2 * restorationDelay
    var directError = 0.0, flowError = 0.0, betweenModes = 0.0
    for i in extraSamples..<input.count {
        let dryBacking = Double(off[i - extraSamples])
        let a = Double(direct[i]), b = Double(flow[i])
        directError += (a - dryBacking) * (a - dryBacking)
        flowError += (b - dryBacking) * (b - dryBacking)
        betweenModes += (a - b) * (a - b)
    }
    let count = Double(input.count - extraSamples)
    let rms = [directError, flowError, betweenModes].map { sqrt($0 / count) }
    guard rms.allSatisfy({ $0 > 0.00001 }) else {
        throw RestorationCheckError("Expected distinct bypass, regression and flow outputs, RMS differences \(rms)")
    }
    print("PASS · distinct regression and flow, RMS differences from aligned bypass and each other \(rms)")
}
