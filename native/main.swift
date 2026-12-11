import AppKit
import Foundation

private struct LiveError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

// Lifetime is serialized on the controller's lifecycle queue. Capture delivers on
// a separate bounded serial non-realtime queue and stop() drains that queue.
private final class LiveSession {
    private let tap = TapCapture()
    private let output = TapPlayback()
    private let model: EmbeddedWorker
    private let fault: (String) -> Void
    private var pending = Data()
    private let lock = NSLock()
    private var accepting = false
    private var heard = false
    private var failed = false
    private var removal: (level: RemovalLevel, mode: AdaptiveMode)
    init(level: RemovalLevel, mode: AdaptiveMode, semitones: Int, restoration: RestorationMode,
         onFault: @escaping (String) -> Void) {
        model = EmbeddedWorker(restoration: restoration)
        removal = (level, mode)
        fault = onFault
        output.setPitch(semitones: semitones)
    }
    func select(level: RemovalLevel, mode: AdaptiveMode) {
        lock.lock(); defer { lock.unlock() }
        removal = (level, mode)
    }
    func setPitch(semitones: Int) {
        output.setPitch(semitones: semitones)
    }
    private func activeRemoval() -> (level: RemovalLevel, mode: AdaptiveMode)? {
        lock.lock(); defer { lock.unlock() }
        return accepting ? removal : nil
    }
    private func report(_ text: String) {
        lock.lock()
        let send = accepting && !failed
        failed = true
        lock.unlock()
        if send { fault(text) }
    }
    var hasAudio: Bool {
        lock.lock(); defer { lock.unlock() }
        return heard
    }
    func start() throws {
        try model.start()
        try output.start() // Register our playback PID with Core Audio before exclusion.
        lock.lock(); accepting = true; lock.unlock()
        try tap.start(onAudio: { [weak self] pcm in self?.consume(pcm) },
                      onFailure: { [weak self] text in self?.report(text) })
    }
    private func consume(_ pcm: Data) {
        guard activeRemoval() != nil else { return }
        pending.append(pcm)
        var index = pending.startIndex
        let end = pending.endIndex
        do {
            while end - index >= 4096 {
                guard let removal = activeRemoval() else { return }
                let packet = pending.subdata(in: index..<(index + 4096))
                index += 4096
                let backing = try model.process(packet, level: removal.level, mode: removal.mode)
                guard backing.count == 4096 else { throw LiveError("模型返回了不完整的音频块。") }
                _ = try output.enqueue(backing)
                if !hasAudio {
                    let present = packet.withUnsafeBytes { buf in
                        stride(from: 0, to: buf.count, by: 32).contains {
                            abs(buf.loadUnaligned(fromByteOffset: $0, as: Float.self)) > 0.0001
                        }
                    }
                    if present { lock.lock(); heard = true; lock.unlock() }
                }
            }
            pending = Data(pending[index..<end])
        } catch { report(error.localizedDescription) }
    }
    func check() throws { try output.checkHealth() }
    func stop() {
        lock.lock(); accepting = false; lock.unlock()
        // The tap stops the original mute and drains its serial onAudio worker.
        // Keep the model and playback alive until an in-flight block has finished.
        tap.stop()
        model.stop()
        output.stop()
    }
}

private func selfTest() throws {
    let model = EmbeddedWorker()
    try model.start()
    defer { model.stop() }
    let expected: [Float] = [
        0.17264128, 0.065552585, 0.032395322, 0.0092782155, 0.073172174, 0.074056424,
        0.015696324, 0.0067582205, -0.053583384, -0.083102524, 0.04694064, 0.05055642,
        -0.016757265, -0.016550928, 0.018498272, 0.016752854, 0.0023446381, -0.0060252026,
        0.0027143806, 0.00038369
    ]
    var largest: Float = 0, checked = 0, power: Double = 0
    var source: [Float] = [], fullRemoval: [Float] = []
    for n in 0..<24 {
        var x: [Float] = []
        for t in (n * 512)..<((n + 1) * 512) {
            let center = (t * 937 + 7) % 8191 - 4095
            x.append(Float((t * 641 + 5) % 4093 - 2046 + center) / 16384)
            x.append(Float((t * 389 + 11) % 4091 - 2045 + center) / 16384)
        }
        source.append(contentsOf: x)
        let y = try model.process(x.withUnsafeBytes { Data($0) }, level: .full)
        guard y.count == 4096 else { throw LiveError("Unexpected output size.") }
        try y.withUnsafeBytes { bytes in
            for i in 0..<1024 {
                let s = bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
                guard s.isFinite else { throw LiveError("Non-finite output.") }
                fullRemoval.append(s)
                power += Double(s) * Double(s)
                if [0,1,4,11,23].contains(n) && [304,305,722,723].contains(i) {
                    largest = max(largest, abs(expected[checked] - s))
                    checked += 1
                }
            }
        }
    }
    let rms = sqrt(power / Double(24 * 1024))
    guard checked == 20, largest < 0.00005, abs(rms - 0.0281988118) < 0.00002 else {
        throw LiveError("Parity failed. max=\(largest), RMS=\(rms)")
    }
    print("PASS · 12288 stereo frames, max probe error \(largest), RMS \(rms)")
    model.stop()

    // Check both channels against a delayed dry/full-removal blend at every frame,
    // including startup, packet boundaries, and every frame in each live transition.
    let switching = EmbeddedWorker()
    try switching.start()
    defer { switching.stop() }
    let levels: [RemovalLevel] = [.half, .balanced, .full, .half]
    var previous = levels[0]
    var mixError: Float = 0
    for packet in 0..<24 {
        let level = levels[packet / 6]
        let start = packet * 1024
        let data = source[start..<(start + 1024)].withUnsafeBytes { Data($0) }
        let mixed = try switching.process(data, level: level)
        try mixed.withUnsafeBytes { bytes in
            for i in 0..<1024 {
                let sample = bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
                guard sample.isFinite else { throw LiveError("Non-finite mixed output.") }
                let index = start + i
                let dry: Float = index >= 256 ? source[index - 256] : 0
                let progress = min(Float(i / 2 + 1) / 441, 1)
                let gain = previous.gain + progress * (level.gain - previous.gain)
                let expectedMix = (1 - gain) * dry + gain * fullRemoval[index]
                mixError = max(mixError, abs(sample - expectedMix))
            }
        }
        previous = level
    }
    guard mixError < 0.000002 else { throw LiveError("Removal mix failed. max=\(mixError)") }
    print("PASS · 50/75/100% levels and live 10 ms gain ramps, max mix error \(mixError)")
}

private final class Controller: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let lifecycle = DispatchQueue(label: "org.accompanimentlab.session", qos: .userInitiated)
    private var session: LiveSession?
    private var window: NSWindow!
    private let status = NSTextField(labelWithString: "已就绪")
    private let explanation = NSTextField(wrappingLabelWithString: "")
    private var action: NSButton!
    private var privacy: NSButton!
    private var level: RemovalLevel = .balanced
    private var adaptiveMode: AdaptiveMode = .manual
    private let strengthLabel = NSTextField(labelWithString: "去人声强度")
    private let restoration = NSSegmentedControl(labels: ["关闭", "回归", "生成式（乐器保护）"], trackingMode: .selectOne,
                                                  target: nil, action: nil)
    private let pitchRange = -12...12
    private var semitones = 0
    private let pitchValue = NSTextField(labelWithString: "")
    private lazy var pitchDown = NSButton(title: "−", target: self, action: #selector(stepPitch(_:)))
    private lazy var pitchUp = NSButton(title: "+", target: self, action: #selector(stepPitch(_:)))
    private lazy var pitchReset = NSButton(title: "回原调", target: self, action: #selector(resetPitch))
    private var timer: Timer?
    private var generation = 0
    private var terminating = false
    private enum Mode { case ready, starting, playing, stopping }
    private var mode: Mode = .ready {
        didSet { restoration.isEnabled = mode == .ready }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        let bar = NSMenu()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "退出伴奏", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let item = bar.addItem(withTitle: "伴奏", action: nil, keyEquivalent: "")
        item.submenu = appMenu
        NSApp.mainMenu = bar
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 432, height: 374),
                          styleMask: [.titled,.closable,.miniaturizable], backing: .buffered, defer: false)
        window.title = "伴奏 · 实时去人声"
        window.isReleasedWhenClosed = false
        window.delegate = self
        status.font = .systemFont(ofSize: 24, weight: .semibold)
        explanation.font = .systemFont(ofSize: 14)
        explanation.textColor = .secondaryLabelColor
        explanation.preferredMaxLayoutWidth = 372
        explanation.setContentCompressionResistancePriority(.required, for: .vertical)
        action = NSButton(title: "开始去人声", target: self, action: #selector(toggle))
        action.bezelStyle = .rounded
        action.keyEquivalent = "\r"
        privacy = NSButton(title: "隐私设置…", target: self, action: #selector(openPrivacy))
        privacy.bezelStyle = .rounded
        privacy.isHidden = true
        let levels = RemovalLevel.allCases
        let strength = NSSegmentedControl(labels: levels.map { "\($0.rawValue)%" }, trackingMode: .selectOne,
                                          target: self, action: #selector(selectLevel(_:)))
        strength.selectedSegment = levels.firstIndex(of: level)!
        strength.setAccessibilityLabel("去人声强度")
        let settings = NSStackView(views: [strengthLabel, strength])
        settings.spacing = 12
        let modes = NSSegmentedControl(labels: ["固定", "按片段", "片段＋音色"], trackingMode: .selectOne,
                                       target: self, action: #selector(changeAdaptive(_:)))
        modes.selectedSegment = Int(adaptiveMode.rawValue)
        modes.setAccessibilityLabel("去人声模式")
        let modeHelp = ["按所选强度去人声。", "按各频段的人声占比调整去人声强度。",
                        "在按片段调节的基础上，从较清晰的原唱片段持续更新音色参考。"]
        for (index, help) in modeHelp.enumerated() { modes.setToolTip(help, forSegment: index) }
        modes.setAccessibilityHelp("按片段会按各频段的人声占比调节；片段加音色还会参考原唱的音色。")
        let modeRow = NSStackView(views: [NSTextField(labelWithString: "去人声模式"), modes])
        modeRow.spacing = 12
        let restorationLabel = "输出修复（实验）"
        restoration.selectedSegment = Int(RestorationMode.off.rawValue)
        restoration.setAccessibilityLabel(restorationLabel)
        let restorationHelp = "开启修复会额外预读约 0.3 秒。请在开始去人声前选择。"
        let protectedHelp = "模型按片段判断是否需要去人声。判断为纯伴奏时保留原音，有歌声时逐渐恢复去声和修复。"
        restoration.setAccessibilityHelp("回归直接预测各频带增益。" + protectedHelp + restorationHelp)
        restoration.setToolTip("直接播放去人声后的伴奏。", forSegment: Int(RestorationMode.off.rawValue))
        restoration.setToolTip("用回归模型直接预测各频带增益。" + restorationHelp,
                               forSegment: Int(RestorationMode.direct.rawValue))
        restoration.setToolTip(protectedHelp + restorationHelp, forSegment: Int(RestorationMode.protectedFlow.rawValue))
        let restorationRow = NSStackView(views: [NSTextField(labelWithString: restorationLabel), restoration])
        restorationRow.spacing = 12
        pitchDown.tag = -1
        pitchDown.setAccessibilityLabel("降低一个半音")
        pitchUp.tag = 1
        pitchUp.setAccessibilityLabel("升高一个半音")
        for button in [pitchDown, pitchUp, pitchReset] { button.bezelStyle = .rounded }
        pitchValue.font = .monospacedDigitSystemFont(ofSize: 13, weight: .medium)
        pitchValue.alignment = .center
        pitchValue.widthAnchor.constraint(equalToConstant: 74).isActive = true
        let pitchControls = NSStackView(views: [pitchDown, pitchValue, pitchUp, pitchReset])
        pitchControls.spacing = 6
        let pitchRow = NSStackView(views: [NSTextField(labelWithString: "伴奏升降调"), pitchControls])
        pitchRow.spacing = 12
        updatePitchControls()
        let buttons = NSStackView(views: [action, privacy])
        buttons.spacing = 12
        let stack = NSStackView(views: [status, explanation, modeRow, settings, restorationRow, pitchRow, buttons])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 14
        stack.translatesAutoresizingMaskIntoConstraints = false
        let view = window.contentView!
        view.addSubview(stack)
        NSLayoutConstraint.activate([stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 26),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -26),
            stack.centerYAnchor.constraint(equalTo: view.centerYAnchor)])
        setReady()
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        return true
    }
    @objc private func openPrivacy() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
    }
    private func setReady(_ message: String? = nil) {
        mode = .ready
        status.stringValue = message == nil ? "已就绪" : "已停止"
        explanation.stringValue = message ?? "在播放器里放歌，然后开始去人声。伴奏会从当前耳机或扬声器播放。"
        action.title = "开始去人声"; action.isEnabled = true
        privacy.isHidden = message == nil
    }
    @objc private func toggle() {
        switch mode {
        case .ready: startSession()
        case .playing: stopSession()
        case .starting, .stopping: break
        }
    }
    @objc private func selectLevel(_ sender: NSSegmentedControl) {
        let levels = RemovalLevel.allCases
        guard levels.indices.contains(sender.selectedSegment) else { return }
        level = levels[sender.selectedSegment]
        session?.select(level: level, mode: adaptiveMode)
    }
    @objc private func changeAdaptive(_ sender: NSSegmentedControl) {
        guard let selection = AdaptiveMode(rawValue: Int32(sender.selectedSegment)) else { return }
        adaptiveMode = selection
        strengthLabel.stringValue = selection == .manual ? "去人声强度" : "基础强度"
        session?.select(level: level, mode: adaptiveMode)
    }
    @objc private func stepPitch(_ sender: NSButton) {
        setPitch(semitones + sender.tag)
    }
    @objc private func resetPitch() {
        setPitch(0)
    }
    private func setPitch(_ value: Int) {
        guard pitchRange.contains(value), semitones != value else { return }
        semitones = value
        updatePitchControls()
        session?.setPitch(semitones: value)
    }
    private func updatePitchControls() {
        switch semitones {
        case 0: pitchValue.stringValue = "原调（0）"
        case 1...: pitchValue.stringValue = "+\(semitones) 半音"
        default: pitchValue.stringValue = "−\(-semitones) 半音"
        }
        pitchDown.isEnabled = semitones > pitchRange.lowerBound
        pitchUp.isEnabled = semitones < pitchRange.upperBound
        pitchReset.isEnabled = semitones != 0
    }
    private func startSession() {
        guard let selection = RestorationMode(rawValue: Int32(restoration.selectedSegment)) else { return }
        generation += 1
        let token = generation
        mode = .starting
        action.isEnabled = false
        privacy.isHidden = true
        status.stringValue = "正在准备…"
        explanation.stringValue = "首次使用请允许 macOS 的系统音频录制请求。"
        let current = LiveSession(level: level, mode: adaptiveMode, semitones: semitones,
                                  restoration: selection) { [weak self] text in
            DispatchQueue.main.async {
                guard let self = self, self.generation == token else { return }
                self.stopSession(text)
            }
        }
        session = current
        lifecycle.async { [weak self] in
            do {
                try current.start()
                DispatchQueue.main.async {
                    guard let self = self, self.generation == token else { return }
                    self.mode = .playing
                    self.action.title = "停止并恢复原声"; self.action.isEnabled = true
                    self.status.stringValue = "等待音乐"
                    self.explanation.stringValue = "请在浏览器或播放器中播放音乐。若始终没有声音，请检查系统录音权限。"
                    self.privacy.isHidden = false
                    self.timer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
                        guard let self = self, self.generation == token else { return }
                        if current.hasAudio {
                            self.status.stringValue = "正在去人声"
                            self.explanation.stringValue = "系统播放的声音正在本机处理中。关闭窗口即可恢复原声。"
                            self.privacy.isHidden = true
                        }
                        self.lifecycle.async {
                            do { try current.check() } catch {
                                DispatchQueue.main.async { if self.generation == token { self.stopSession(error.localizedDescription) } }
                            }
                        }
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self = self, self.generation == token else { return }
                    self.stopSession(error.localizedDescription)
                }
            }
        }
    }
    private func stopSession(_ message: String? = nil) {
        guard let current = session, mode != .stopping else { return }
        generation += 1
        mode = .stopping
        action.isEnabled = false
        status.stringValue = "正在恢复原声…"
        timer?.invalidate(); timer = nil
        lifecycle.async { [weak self] in
            current.stop()
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.session = nil
                if self.terminating { NSApp.reply(toApplicationShouldTerminate: true) }
                else { self.setReady(message) }
            }
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard session != nil else { return .terminateNow }
        terminating = true
        stopSession()
        return .terminateLater
    }
}

if CommandLine.arguments.contains("--self-test") {
    do { try selfTest() } catch { fputs(error.localizedDescription + "\n", stderr); exit(1) }
} else if CommandLine.arguments.contains("--pitch-self-test") {
    do { try runPitchSelfTest() } catch { fputs(error.localizedDescription + "\n", stderr); exit(1) }
} else if CommandLine.arguments.contains("--adaptive-self-test") {
    do { try adaptiveSelfTest() } catch { fputs(error.localizedDescription + "\n", stderr); exit(1) }
} else if CommandLine.arguments.contains("--restoration-self-test") {
    do { try restorationSelfTest() } catch { fputs(error.localizedDescription + "\n", stderr); exit(1) }
} else {
    let app = NSApplication.shared
    let controller = Controller()
    app.delegate = controller
    withExtendedLifetime(controller) { app.run() }
}
