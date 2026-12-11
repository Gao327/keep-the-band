import Foundation

private struct PitchCheckError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
    init(_ message: String) { self.message = message }
}

// Feed the same 512-frame, interleaved packets as the live separator, without a
// speaker, capture permission, or a device clock.
private func renderPitchPackets(_ processor: PlaybackPitch, _ input: [Float]) throws -> [Float] {
    let packetSamples = 512 * 2
    var output: [Float] = []
    output.reserveCapacity(input.count)
    for start in stride(from: 0, to: input.count, by: packetSamples) {
        let end = min(start + packetSamples, input.count)
        let packet = input[start..<end].withUnsafeBytes { Data($0) }
        let rendered = try processor.process(packet)
        guard rendered.count == packet.count else { throw PitchCheckError("Pitch output frame count changed") }
        rendered.withUnsafeBytes { raw in
            for offset in stride(from: 0, to: raw.count, by: MemoryLayout<Float>.size) {
                output.append(raw.loadUnaligned(fromByteOffset: offset, as: Float.self))
            }
        }
    }
    guard output.allSatisfy({ $0.isFinite }) else { throw PitchCheckError("Non-finite pitch output") }
    return output
}

private let checkRate = 44_100.0
private func tone(_ hz: Double, frame: Int) -> Float {
    Float(0.25 * sin(2 * .pi * hz * Double(frame) / checkRate))
}

// Measure the period from many interpolated rising zero crossings. Only use the
// settled part of the held note, so a previous key cannot bias the measurement.
private func frequency(_ signal: [Float], channel: Int) throws -> Double {
    let frames = signal.count / 2
    var crossings: [Double] = []
    for i in (frames / 2 + 1)..<frames {
        let a = Double(signal[2 * (i - 1) + channel])
        let b = Double(signal[2 * i + channel])
        if a <= 0 && b > 0 { crossings.append(Double(i - 1) - a / (b - a)) }
    }
    guard let first = crossings.first, let last = crossings.last, crossings.count > 30 else {
        throw PitchCheckError("Missing sustained tone on channel \(channel + 1)")
    }
    return Double(crossings.count - 1) * checkRate / (last - first)
}

private func checkBeatSpacing() throws {
    let beatSamples = 22_050 // 120 BPM
    let beatCount = 5
    let processor = PlaybackPitch()
    processor.setPitch(semitones: 5)
    let count = beatSamples * (beatCount + 1)
    var input = [Float](repeating: 0, count: count * 2)
    for beat in 0..<beatCount {
        let start = beatSamples / 2 + beat * beatSamples
        for i in 0..<6_144 {
            let envelope = min(1, Float(min(i, 6_143 - i)) / 220)
            let sample = envelope * tone(440, frame: i)
            input[2 * (start + i)] = sample
            input[2 * (start + i) + 1] = sample
        }
    }
    let output = try renderPitchPackets(processor, input)
    // Energy centroids let brief attack smearing and a constant DSP delay
    // cancel out. Lost beats or a resampling-based tempo change still fail.
    var centers: [Double] = []
    for beat in 0..<beatCount {
        var energy = 0.0, moment = 0.0
        let start = beat * beatSamples + beatSamples / 4
        for frame in start..<(start + beatSamples) {
            let sample = Double(output[2 * frame])
            energy += sample * sample
            moment += sample * sample * Double(frame)
        }
        guard energy > 2 else { throw PitchCheckError("Expected beat \(beat + 1) is missing") }
        centers.append(moment / energy)
    }
    let spacing = zip(centers.dropFirst(), centers).map { $0 - $1 }
    let maxError = spacing.map { abs($0 - Double(beatSamples)) / checkRate }.max()!
    guard maxError < 0.012 else { throw PitchCheckError("Tempo error \(maxError) seconds per beat") }
    print(String(format: "PASS · 120 BPM, five beats, max spacing error %.2f ms", maxError * 1000))
}

func runPitchSelfTest() throws {
    let processor = PlaybackPitch()
    let pitches = [0, 1, 5, -1, -12, 12, 0]
    let frames = 512 * 80
    let tones = [330.0, 523.25]
    var maxCents = 0.0, maxStep: Float = 0
    var previousSample: Float = 0
    for (index, semitones) in pitches.enumerated() {
        processor.setPitch(semitones: semitones)
        var input: [Float] = []
        input.reserveCapacity(frames * 2)
        for frame in (index * frames)..<((index + 1) * frames) {
            input.append(tone(tones[0], frame: frame))
            input.append(tone(tones[1], frame: frame))
        }
        let output = try renderPitchPackets(processor, input)
        if index == 0 && output != input { throw PitchCheckError("Neutral output differs from the input") }
        for frame in 0..<frames {
            let sample = output[2 * frame]
            maxStep = max(maxStep, abs(sample - previousSample))
            previousSample = sample
        }
        for (channel, base) in tones.enumerated() {
            let measured = try frequency(output, channel: channel)
            let expected = base * pow(2, Double(semitones) / 12)
            let cents = abs(1200 * log2(measured / expected))
            guard cents < 12 else {
                throw PitchCheckError("Pitch \(semitones), channel \(channel + 1): \(measured) Hz, expected \(expected) Hz")
            }
            maxCents = max(maxCents, cents)
        }
    }
    guard maxStep < 0.20 else { throw PitchCheckError("Discontinuity during live pitch changes: \(maxStep)") }
    print(String(format: "PASS · stereo, 0/+1/+5/-1/-12/+12/0 on one stream, max pitch error %.2f cents, max sample step %.4f", maxCents, maxStep))
    try checkBeatSpacing()
}
