import AVFoundation
import CoreAudio
import Darwin
import Foundation

private struct CaptureError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
    init(_ text: String) { message = text }
}

private func checkCapture(_ code: OSStatus, _ task: String) throws {
    guard code == noErr else { throw CaptureError("\(task)（Core Audio \(code)）") }
}

private func capAddress(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                               mElement: kAudioObjectPropertyElementMain)
}

private func capRead<T>(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector,
                        into value: inout T) throws {
    var addr = capAddress(selector)
    var size = UInt32(MemoryLayout<T>.size)
    try withUnsafeMutablePointer(to: &value) { ptr in
        try checkCapture(AudioObjectGetPropertyData(id, &addr, 0, nil, &size, ptr),
                         "无法读取音频设备格式或状态")
    }
}

// Only the consumer queue touches the converter. Core Audio may request input
// several times per conversion. Give it each block exactly once and keep its
// filter history across callbacks (48 kHz devices commonly need conversion).
final class TapRateConverter {
    private let converter: AVAudioConverter?
    private let input: AVAudioPCMBuffer?
    private let output: AVAudioPCMBuffer?
    static let chunk = 1024

    init(rate: Double) throws {
        guard rate.isFinite, (8000...384000).contains(rate) else {
            throw CaptureError("音频设备返回了无法处理的采样率")
        }
        if rate == 44100 {
            converter = nil; input = nil; output = nil
            return
        }
        guard let from = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                                       channels: 2, interleaved: true),
              let to = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100,
                                     channels: 2, interleaved: true),
              let transform = AVAudioConverter(from: from, to: to),
              let i = AVAudioPCMBuffer(pcmFormat: from, frameCapacity: AVAudioFrameCount(Self.chunk)),
              let o = AVAudioPCMBuffer(pcmFormat: to,
                frameCapacity: AVAudioFrameCount(ceil(Double(Self.chunk) * 44100 / rate) + 128)) else {
            throw CaptureError("无法创建本机 44.1 kHz 立体声采样率转换器")
        }
        transform.primeMethod = .none
        converter = transform; input = i; output = o
    }

    func deliver(_ samples: UnsafePointer<Float>, frames: Int,
                 to receive: (Data) -> Void) throws {
        guard let converter, let input, let output else {
            receive(Data(bytes: samples, count: frames * 8))
            return
        }
        input.frameLength = AVAudioFrameCount(frames)
        memcpy(input.mutableAudioBufferList.pointee.mBuffers.mData!, samples, frames * 8)
        var supplied = false
        while true {
            var error: NSError?
            output.frameLength = 0
            let status = converter.convert(to: output, error: &error) { _, state in
                if supplied { state.pointee = .noDataNow; return nil }
                supplied = true
                state.pointee = .haveData
                return input
            }
            guard status != .error else {
                throw error ?? CaptureError("音频采样率转换未成功")
            }
            if output.frameLength > 0 {
                receive(Data(bytes: output.audioBufferList.pointee.mBuffers.mData!,
                             count: Int(output.frameLength) * 8))
            }
            if status != .haveData || output.frameLength == 0 { break }
        }
        guard supplied else { throw CaptureError("转换器未接收输入音频") }
    }
}

// A bounded, preallocated single-producer/single-consumer sample ring. The IO
// callback only copies samples, publishes its cursor, and signals the worker.
// Darwin's atomic barriers are available on the full macOS 14.2 target range.
private final class CaptureFIFO {
    static let capacity = 16384  // power of two, stereo frames
    private let storage = UnsafeMutablePointer<Float>.allocate(capacity: capacity * 2)
    private let read = UnsafeMutablePointer<Int64>.allocate(capacity: 1)
    private let write = UnsafeMutablePointer<Int64>.allocate(capacity: 1)
    private let fault = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
    private let scratch = UnsafeMutablePointer<Float>.allocate(capacity: TapRateConverter.chunk * 2)
    private let converter: TapRateConverter
    let event: DispatchSourceUserDataAdd
    let queue = DispatchQueue(label: "accompaniment.tap.delivery", qos: .userInitiated)
    private let onAudio: (Data) -> Void
    private let onFailure: (String) -> Void
    private var ended = false                    // consumer queue only

    init(rate: Double, onAudio: @escaping (Data) -> Void,
         onFailure: @escaping (String) -> Void) throws {
        converter = try TapRateConverter(rate: rate)
        self.onAudio = onAudio
        self.onFailure = onFailure
        read.initialize(to: 0); write.initialize(to: 0); fault.initialize(to: 0)
        event = DispatchSource.makeUserDataAddSource(queue: queue)
        event.setEventHandler { [weak self] in self?.drain() }
        event.resume()
    }

    func fail(_ text: String) {
        // Called on consumer queue only. Stop producing even if HAL keeps
        // invoking its callback until the lifecycle queue tears down the tap.
        _ = OSAtomicCompareAndSwap32Barrier(0, 3, fault)
        guard !ended else { return }
        ended = true
        onFailure(text)
    }

    private func ioFault(_ code: Int32) {
        if OSAtomicCompareAndSwap32Barrier(0, code, fault) { event.add(data: 1) }
    }

    func push(_ raw: UnsafePointer<AudioBufferList>) {
        guard OSAtomicAdd32Barrier(0, fault) == 0 else { return }
        let list = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: raw))
        guard !list.isEmpty else { return }
        let first = list[0]
        guard first.mDataByteSize > 0 else { return }
        let planar = list.count == 2 && first.mNumberChannels == 1 && list[1].mNumberChannels == 1
        let packed = list.count == 1 && first.mNumberChannels == 2
        let stride = packed ? 8 : 4
        guard (planar || packed), Int(first.mDataByteSize) % stride == 0,
              let base = first.mData,
              !planar || (list[1].mData != nil && list[1].mDataByteSize == first.mDataByteSize)
            else { ioFault(2); return }
        let frames = Int(first.mDataByteSize) / stride
        let w = OSAtomicAdd64Barrier(0, write)
        let room = Self.capacity - Int(w - OSAtomicAdd64Barrier(0, read))
        guard frames <= room else { ioFault(1); return }
        let index = Int(w) & (Self.capacity - 1)
        if packed {
            let n = min(frames, Self.capacity - index)
            memcpy(storage + 2 * index, base, n * 8)
            if n < frames { memcpy(storage, base.advanced(by: n * 8), (frames - n) * 8) }
        } else {
            let left = base.assumingMemoryBound(to: Float.self)
            let right = list[1].mData!.assumingMemoryBound(to: Float.self)
            for frame in 0..<frames {
                let i = 2 * ((index + frame) & (Self.capacity - 1))
                storage[i] = left[frame]; storage[i + 1] = right[frame]
            }
        }
        _ = OSAtomicAdd64Barrier(Int64(frames), write)
        event.add(data: 1)
    }

    private func drain() {
        while !ended {
            let status = OSAtomicAdd32Barrier(0, fault)
            if status == 4 { return }  // owner is stopping normally
            if status != 0 {
                fail(status == 1 ? "处理跟不上音频输入，已停止处理以恢复原声。"
                                 : "音频输入格式发生变化，请重新开始。")
                return
            }
            let r = OSAtomicAdd64Barrier(0, read)
            let frames = min(TapRateConverter.chunk, Int(OSAtomicAdd64Barrier(0, write) - r))
            guard frames > 0 else { return }
            let index = Int(r) & (Self.capacity - 1)
            let n = min(frames, Self.capacity - index)
            memcpy(scratch, storage + 2 * index, n * 8)
            if n < frames { memcpy(scratch + 2 * n, storage, (frames - n) * 8) }
            _ = OSAtomicAdd64Barrier(Int64(frames), read)
            do { try converter.deliver(scratch, frames: frames, to: onAudio) }
            catch { fail(error.localizedDescription); return }
        }
    }

    func stop() {
        _ = OSAtomicCompareAndSwap32Barrier(0, 4, fault)
        queue.sync { ended = true; event.cancel() }
    }

    deinit {
        read.deallocate(); write.deallocate(); fault.deallocate()
        storage.deallocate(); scratch.deallocate()
    }
}

@available(macOS 14.2, *)
final class TapCapture {
    private var tap = AudioObjectID(kAudioObjectUnknown)
    private var aggregate = AudioObjectID(kAudioObjectUnknown)
    private var proc: AudioDeviceIOProcID?
    private var started = false
    private var fifo: CaptureFIFO?
    private var listeners = [(AudioObjectID, AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)]()

    // Call start/stop from a single owner queue. Start the native player first
    // so the current process has a HAL audio process object to exclude.
    func start(onAudio: @escaping (Data) -> Void,
               onFailure: @escaping (String) -> Void) throws {
        guard tap == kAudioObjectUnknown else { throw CaptureError("已经开始音频捕获") }
        do {
            let system = AudioObjectID(kAudioObjectSystemObject)
            var defaultDevice = AudioObjectID(kAudioObjectUnknown)
            try capRead(system, kAudioHardwarePropertyDefaultOutputDevice, into: &defaultDevice)
            guard defaultDevice != kAudioObjectUnknown else { throw CaptureError("未找到系统输出设备") }
            var addr = capAddress(kAudioHardwarePropertyTranslatePIDToProcessObject)
            var pid = getpid()
            var own = AudioObjectID(kAudioObjectUnknown)
            var size = UInt32(MemoryLayout.size(ofValue: own))
            try checkCapture(AudioObjectGetPropertyData(system, &addr, UInt32(MemoryLayout.size(ofValue: pid)),
                                                        &pid, &size, &own), "无法识别伴奏播放进程")
            guard own != kAudioObjectUnknown else {
                throw CaptureError("无法从系统音频中排除本程序，请确认输出设备已连接后重试。")
            }
            let description = CATapDescription(stereoGlobalTapButExcludeProcesses: [own])
            description.name = "伴奏 · 系统音频"
            description.isPrivate = true
            description.muteBehavior = .mutedWhenTapped
            try checkCapture(AudioHardwareCreateProcessTap(description, &tap),
                "无法捕获系统音频。请在“系统设置 → 隐私与安全性 → 屏幕与系统音频录制”中允许本程序，随后重新打开")
            var format = AudioStreamBasicDescription()
            try capRead(tap, kAudioTapPropertyFormat, into: &format)
            guard format.mFormatID == kAudioFormatLinearPCM,
                  format.mFormatFlags & kAudioFormatFlagIsFloat != 0,
                  format.mFormatFlags & kAudioFormatFlagIsBigEndian == 0,
                  format.mBitsPerChannel == 32, format.mChannelsPerFrame == 2 else {
                throw CaptureError("当前输出设备的捕获格式无法转换为 32 位浮点立体声")
            }
            let spec: [String: Any] = [
                kAudioAggregateDeviceNameKey: "伴奏 · 私有音频捕获",
                kAudioAggregateDeviceUIDKey: "accompaniment.private." + UUID().uuidString,
                kAudioAggregateDeviceIsPrivateKey: true,
                kAudioAggregateDeviceIsStackedKey: false,
                kAudioAggregateDeviceTapAutoStartKey: false,
                kAudioAggregateDeviceTapListKey: [[kAudioSubTapUIDKey: description.uuid.uuidString,
                                                   kAudioSubTapDriftCompensationKey: true]]
            ]
            try checkCapture(AudioHardwareCreateAggregateDevice(spec as CFDictionary, &aggregate),
                             "无法创建私有音频捕获设备")
            // A new aggregate can take a moment to become alive on some Macs.
            var alive: UInt32 = 0
            for _ in 0..<50 {
                try? capRead(aggregate, kAudioDevicePropertyDeviceIsAlive, into: &alive)
                if alive != 0 { break }
                usleep(10_000)
            }
            guard alive != 0 else { throw CaptureError("私有音频设备未就绪，请重试。") }

            // The IOProc is clocked by its aggregate. HAL can adapt the tap
            // to that device's rate; use the aggregate rate for the samples
            // actually delivered to our callback.
            var callbackRate: Float64 = 0
            try capRead(aggregate, kAudioDevicePropertyNominalSampleRate, into: &callbackRate)
            let ring = try CaptureFIFO(rate: callbackRate, onAudio: onAudio, onFailure: onFailure)
            fifo = ring
            let startingRate = format.mSampleRate
            let initialOutput = defaultDevice
            try watch(system, kAudioHardwarePropertyDefaultOutputDevice, ring) {
                var current = AudioObjectID(kAudioObjectUnknown)
                try capRead(system, kAudioHardwarePropertyDefaultOutputDevice, into: &current)
                if current != initialOutput { ring.fail("系统输出设备已更换，请重新启动伴奏。") }
            }
            let tapID = tap
            try watch(tap, kAudioTapPropertyFormat, ring) {
                var current = AudioStreamBasicDescription()
                try capRead(tapID, kAudioTapPropertyFormat, into: &current)
                if current.mSampleRate != startingRate || current.mChannelsPerFrame != 2 ||
                    current.mFormatFlags != format.mFormatFlags || current.mBitsPerChannel != 32 {
                    ring.fail("输出设备音频格式已更改，请重新启动伴奏。")
                }
            }
            let aggregateID = aggregate
            let initialCallbackRate = callbackRate
            try watch(aggregate, kAudioDevicePropertyNominalSampleRate, ring) {
                var current: Float64 = 0
                try capRead(aggregateID, kAudioDevicePropertyNominalSampleRate, into: &current)
                if current != initialCallbackRate { ring.fail("设备采样率已更改，请重新启动伴奏。") }
            }
            try watch(aggregate, kAudioDevicePropertyDeviceIsAlive, ring) {
                var current: UInt32 = 0
                try capRead(aggregateID, kAudioDevicePropertyDeviceIsAlive, into: &current)
                if current == 0 { ring.fail("系统音频设备已断开。") }
            }
            try checkCapture(AudioDeviceCreateIOProcIDWithBlock(&proc, aggregate, nil) { _, data, _, _, _ in
                ring.push(data)
            }, "无法创建音频输入回调")
            guard let proc else { throw CaptureError("系统未返回有效的音频回调") }
            try checkCapture(AudioDeviceStart(aggregate, proc),
                "系统未允许读取音频。请检查系统音频录制权限及输出设备，然后重试")
            started = true
        } catch {
            stop()
            throw error
        }
    }

    private func watch(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector, _ ring: CaptureFIFO,
                       _ validate: @escaping () throws -> Void) throws {
        var addr = capAddress(selector)
        let callback: AudioObjectPropertyListenerBlock = { _, _ in
            do { try validate() } catch { ring.fail(error.localizedDescription) }
        }
        try checkCapture(AudioObjectAddPropertyListenerBlock(id, &addr, ring.queue, callback),
                         "无法监测音频设备的变更")
        listeners.append((id, addr, callback))
    }

    func stop() {
        if started { _ = AudioDeviceStop(aggregate, proc); started = false }
        if let proc { _ = AudioDeviceDestroyIOProcID(aggregate, proc); self.proc = nil }
        if let fifo {
            for (id, address, handler) in listeners {
                var addr = address
                _ = AudioObjectRemovePropertyListenerBlock(id, &addr, fifo.queue, handler)
            }
            listeners.removeAll()
            fifo.stop()
            self.fifo = nil
        }
        if aggregate != kAudioObjectUnknown {
            _ = AudioHardwareDestroyAggregateDevice(aggregate)
            aggregate = kAudioObjectUnknown
        }
        if tap != kAudioObjectUnknown {
            _ = AudioHardwareDestroyProcessTap(tap)
            tap = kAudioObjectUnknown
        }
    }

    deinit { stop() }
}
