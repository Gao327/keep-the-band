// Playback and the capture tap live in the same native process. The tap excludes
// this process, so the mix played here cannot be captured again.
import AVFAudio
import AudioToolbox
import CoreAudio
import Foundation
import os.lock
import VocalEngine

// A fixed-size stereo ring. Only the non-realtime writer waits for the lock.
// The realtime reader emits silence if the buffer is busy or needs priming.
final class TapPlaybackRing {
    let capacity: Int
    let primeFrames: Int
    private let samples: UnsafeMutablePointer<Float>
    private let lock: UnsafeMutablePointer<os_unfair_lock_s>
    private var readAt = 0
    private var available = 0
    private var primed = false
    private var drops = 0

    init(capacity: Int = 8192, primeFrames: Int = 1024) {
        precondition(primeFrames > 0 && capacity >= primeFrames)
        self.capacity = capacity
        self.primeFrames = primeFrames
        samples = .allocate(capacity: capacity * 2)
        lock = .allocate(capacity: 1)
        lock.initialize(to: os_unfair_lock_s())
    }

    deinit {
        samples.deallocate()
        lock.deinitialize(count: 1)
        lock.deallocate()
    }

    var droppedBlocks: Int {
        os_unfair_lock_lock(lock)
        defer { os_unfair_lock_unlock(lock) }
        return drops
    }

    func reset() {
        os_unfair_lock_lock(lock)
        defer { os_unfair_lock_unlock(lock) }
        readAt = 0
        available = 0
        primed = false
        drops = 0
    }

    func write(_ data: Data) throws -> Bool {
        let bytesPerFrame = 2 * MemoryLayout<Float>.size
        guard data.count % bytesPerFrame == 0 else {
            throw AppTextError("error.playback.stereoFrames")
        }
        let frames = data.count / bytesPerFrame
        guard frames <= capacity else {
            throw AppTextError("error.playback.blockSize", capacity)
        }
        if frames == 0 { return true }
        os_unfair_lock_lock(lock)
        defer { os_unfair_lock_unlock(lock) }
        guard frames <= capacity - available else {
            drops += 1
            return false
        }
        let writeAt = (readAt + available) % capacity
        let front = min(frames, capacity - writeAt)
        data.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            memcpy(samples.advanced(by: 2 * writeAt), src, front * bytesPerFrame)
            if front < frames {
                memcpy(samples, src.advanced(by: front * bytesPerFrame), (frames - front) * bytesPerFrame)
            }
        }
        available += frames
        return true
    }

    // The source node was configured with a two-plane Float32 format.
    // Return the number of populated frames; the rest of both planes is zeroed.
    func read(into left: UnsafeMutablePointer<Float>, _ right: UnsafeMutablePointer<Float>, frames: Int) -> Int {
        let byteCount = frames * MemoryLayout<Float>.size
        guard os_unfair_lock_trylock(lock) else {
            memset(left, 0, byteCount)
            memset(right, 0, byteCount)
            return 0
        }
        defer { os_unfair_lock_unlock(lock) }
        if !primed { primed = available >= min(capacity, max(primeFrames, frames)) }
        let count = primed ? min(frames, available) : 0
        var pos = readAt
        for frame in 0..<count {
            left[frame] = samples[pos * 2]
            right[frame] = samples[pos * 2 + 1]
            pos += 1
            if pos == capacity { pos = 0 }
        }
        readAt = pos
        available -= count
        if count < frames {
            let remaining = (frames - count) * MemoryLayout<Float>.size
            memset(left.advanced(by: count), 0, remaining)
            memset(right.advanced(by: count), 0, remaining)
            primed = false
        }
        return count
    }
}

// The session's non-render worker owns the DSP. Only the requested pitch is
// shared with the UI thread. A steady zero setting returns the input Data itself.
final class PlaybackPitch {
    private let settingLock = NSLock()
    private var requested = 0
    private var shifter: OpaquePointer?
    private var active = false
    private var hasPlayed = false

    func setPitch(semitones: Int) {
        settingLock.lock()
        requested = min(12, max(-12, semitones))
        settingLock.unlock()
    }

    func prepare() throws {
        if shifter == nil { shifter = pitch_create() }
        guard shifter != nil else { throw AppTextError("error.playback.pitchSetup") }
    }

    func process(_ interleaved: Data) throws -> Data {
        guard interleaved.count.isMultiple(of: 2 * MemoryLayout<Float>.size) else {
            throw AppTextError("error.playback.pitchFrames")
        }
        if interleaved.isEmpty { return interleaved }
        settingLock.lock()
        let semitones = requested
        settingLock.unlock()
        let previouslyPlaying = hasPlayed
        hasPlayed = true
        if semitones == 0 && !active { return interleaved }
        try prepare()
        var output = Data(count: interleaved.count)
        let result = interleaved.withUnsafeBytes { source in
            output.withUnsafeMutableBytes { dest in
                pitch_process(shifter, source.baseAddress, dest.baseAddress, source.count / 8,
                              Int32(semitones), previouslyPlaying)
            }
        }
        guard result >= 0 else { throw AppTextError("error.playback.pitchProcess") }
        active = result != 0
        return output
    }

    func reset() {
        if let shifter { pitch_reset(shifter) }
        active = false
        hasPlayed = false
    }

    deinit { if let shifter { pitch_destroy(shifter) } }
}

final class TapPlayback {
    private let ring = TapPlaybackRing()
    private let pitch = PlaybackPitch()
    private var engine: AVAudioEngine?
    // A notification can originate on an AVFAudio thread. Make the fault visible
    // on the worker, so its teardown also destroys the tap and restores dry audio.
    private let configurationLock = NSLock()
    private var configurationChanged = false
    private var observer: NSObjectProtocol?
    var droppedBlocks: Int { ring.droppedBlocks }

    func setPitch(semitones: Int) { pitch.setPitch(semitones: semitones) }

    // Call start, enqueue, checkHealth and stop from a serial non-render context.
    func start() throws {
        guard engine == nil else { throw AppTextError("error.playback.started") }
        // AVAudioEngine can raise an Objective-C exception when Core Audio's
        // device or Audio Component service is unavailable (e.g. headless).
        var defaultDevice = AudioObjectID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout.size(ofValue: defaultDevice))
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil,
                &size, &defaultDevice) == noErr, defaultDevice != kAudioObjectUnknown else {
            throw AppTextError("error.playback.defaultDevice")
        }
        var hal = AudioComponentDescription(componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_HALOutput, componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0, componentFlagsMask: 0)
        guard AudioComponentFindNext(nil, &hal) != nil else {
            throw AppTextError("error.playback.outputService")
        }
        let candidate = AVAudioEngine()
        let output = candidate.outputNode.inputFormat(forBus: 0)
        guard output.sampleRate > 0, output.channelCount > 0 else {
            throw AppTextError("error.playback.noDevice")
        }
        guard let stereo = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 2) else {
            throw AppTextError("error.playback.outputFormat")
        }
        let ring = self.ring
        ring.reset()
        try pitch.prepare()
        pitch.reset()
        let source = AVAudioSourceNode(format: stereo) { isSilence, _, frameCount, outputBuffers in
            let buffers = UnsafeMutableAudioBufferListPointer(outputBuffers)
            let frames = Int(frameCount)
            let bytes = frames * MemoryLayout<Float>.size
            guard buffers.count == 2, buffers[0].mNumberChannels == 1, buffers[1].mNumberChannels == 1,
                  Int(buffers[0].mDataByteSize) >= bytes, Int(buffers[1].mDataByteSize) >= bytes,
                  let left = buffers[0].mData, let right = buffers[1].mData else {
                for buffer in buffers {
                    if let data = buffer.mData { memset(data, 0, Int(buffer.mDataByteSize)) }
                }
                isSilence.pointee = true
                return kAudio_ParamError
            }
            let written = ring.read(into: left.assumingMemoryBound(to: Float.self),
                                    right.assumingMemoryBound(to: Float.self), frames: frames)
            isSilence.pointee = ObjCBool(written == 0)
            return noErr
        }
        candidate.attach(source)
        candidate.connect(source, to: candidate.mainMixerNode, format: stereo)
        candidate.prepare()
        do {
            try candidate.start()
        } catch let error as NSError {
            throw AppTextError("error.playback.startSystem", error.domain, String(error.code))
        }
        engine = candidate
        configurationLock.lock()
        configurationChanged = false
        configurationLock.unlock()
        observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange,
            object: candidate, queue: nil) { [weak self] _ in
                guard let self = self else { return }
                self.configurationLock.lock()
                self.configurationChanged = true
                self.configurationLock.unlock()
        }
    }

    func checkHealth() throws {
        configurationLock.lock()
        let changed = configurationChanged
        configurationLock.unlock()
        guard !changed, engine?.isRunning == true else {
            throw AppTextError("error.playback.changed")
        }
    }

    @discardableResult
    func enqueue(_ interleaved: Data) throws -> Bool {
        try checkHealth()
        return try ring.write(pitch.process(interleaved))
    }

    func stop() {
        if let observer = observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        engine?.stop()
        engine = nil
    }

    deinit { stop() }
}
