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
    private let fault: (Error) -> Void
    private var pending = Data()
    private let lock = NSLock()
    private var accepting = false
    private var heard = false
    private var failed = false
    private var removal: (level: RemovalLevel, mode: AdaptiveMode)
    init(level: RemovalLevel, mode: AdaptiveMode, semitones: Int, restoration: RestorationMode,
         onFault: @escaping (Error) -> Void) {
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
    private func report(_ error: Error) {
        lock.lock()
        let send = accepting && !failed
        failed = true
        lock.unlock()
        if send { fault(error) }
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
                      onFailure: { [weak self] error in self?.report(error) })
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
                guard backing.count == 4096 else { throw AppTextError("ui.incompletePacket") }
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
        } catch { report(error) }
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
    private let status = NSTextField(labelWithString: "")
    private let explanation = NSTextField(wrappingLabelWithString: "")
    private let appMenuItem = NSMenuItem()
    private let quitItem = NSMenuItem(title: "", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    private lazy var action = NSButton(title: "", target: self, action: #selector(toggle))
    private lazy var privacy = NSButton(title: "", target: self, action: #selector(openPrivacy))
    private let languageLabel = NSTextField(labelWithString: "")
    private let languagePicker = NSPopUpButton(frame: .zero, pullsDown: false)
    private let languages: [AppLanguage] = [.system, .english, .simplifiedChinese]
    private let modeLabel = NSTextField(labelWithString: "")
    private let strengthLabel = NSTextField(labelWithString: "")
    private let restorationLabel = NSTextField(labelWithString: "")
    private let pitchLabel = NSTextField(labelWithString: "")
    private let modes = NSSegmentedControl()
    private let strength = NSSegmentedControl()
    private let restoration = NSSegmentedControl()
    private var level: RemovalLevel = .balanced
    private var adaptiveMode: AdaptiveMode = .manual
    private let pitchRange = -12...12
    private var semitones = 0
    private let pitchValue = NSTextField(labelWithString: "")
    private lazy var pitchDown = NSButton(title: "−", target: self, action: #selector(stepPitch(_:)))
    private lazy var pitchUp = NSButton(title: "+", target: self, action: #selector(stepPitch(_:)))
    private lazy var pitchReset = NSButton(title: "", target: self, action: #selector(resetPitch))
    private var timer: Timer?
    private var generation = 0
    private var terminating = false
    private var lastError: Error?
    private enum Mode { case ready, starting, waiting, playing, stopping }
    private var mode: Mode = .ready {
        didSet { refreshStatus() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        buildInterface()
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func buildInterface() {
        let bar = NSMenu()
        let appMenu = NSMenu()
        appMenu.addItem(quitItem)
        bar.addItem(appMenuItem)
        appMenuItem.submenu = appMenu
        NSApp.mainMenu = bar
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 620, height: 418),
                          styleMask: [.titled,.closable,.miniaturizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.delegate = self
        status.font = .systemFont(ofSize: 24, weight: .semibold)
        explanation.font = .systemFont(ofSize: 14)
        explanation.textColor = .secondaryLabelColor
        explanation.preferredMaxLayoutWidth = 568
        explanation.setContentCompressionResistancePriority(.required, for: .vertical)
        for button in [action, privacy, pitchDown, pitchUp, pitchReset] { button.bezelStyle = .rounded }
        action.keyEquivalent = "\r"
        for control in [strength, modes, restoration] {
            control.segmentCount = 3
            control.trackingMode = .selectOne
            control.segmentDistribution = .fit
        }
        for (index, level) in RemovalLevel.allCases.enumerated() {
            strength.setLabel("\(level.rawValue)%", forSegment: index)
        }
        strength.target = self
        strength.action = #selector(selectLevel(_:))
        strength.selectedSegment = RemovalLevel.allCases.firstIndex(of: level)!
        modes.target = self
        modes.action = #selector(changeAdaptive(_:))
        modes.selectedSegment = Int(adaptiveMode.rawValue)
        restoration.selectedSegment = Int(RestorationMode.off.rawValue)
        pitchDown.tag = -1
        pitchUp.tag = 1
        pitchValue.font = .monospacedDigitSystemFont(ofSize: 13, weight: .medium)
        pitchValue.alignment = .center
        pitchValue.widthAnchor.constraint(greaterThanOrEqualToConstant: 104).isActive = true
        languagePicker.target = self
        languagePicker.action = #selector(changeLanguage(_:))
        // Empty menu item titles are deduplicated by NSPopUpButton.
        languagePicker.addItems(withTitles: ["System", "English", "简体中文"])

        let pitchControls = NSStackView(views: [pitchDown, pitchValue, pitchUp, pitchReset])
        pitchControls.spacing = 6
        let rows: [[NSView]] = [[languageLabel, languagePicker], [modeLabel, modes], [strengthLabel, strength],
                    [restorationLabel, restoration], [pitchLabel, pitchControls], [action, privacy]]
        let controls = rows.map { views -> NSStackView in
            let row = NSStackView(views: views)
            row.spacing = 12
            return row
        }
        let stack = NSStackView(views: [status, explanation] + controls)
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 14
        stack.translatesAutoresizingMaskIntoConstraints = false
        let view = window.contentView!
        view.addSubview(stack)
        NSLayoutConstraint.activate([stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 26),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -26),
            explanation.widthAnchor.constraint(equalTo: stack.widthAnchor),
            stack.centerYAnchor.constraint(equalTo: view.centerYAnchor)])
        refreshLanguage()
    }

    @objc private func changeLanguage(_ sender: NSPopUpButton) {
        guard languages.indices.contains(sender.indexOfSelectedItem) else { return }
        L10n.preference = languages[sender.indexOfSelectedItem]
        refreshLanguage()
    }

    private func refreshLanguage() {
        window.title = L10n.text("ui.window")
        appMenuItem.title = L10n.text("ui.appName")
        appMenuItem.submenu?.title = appMenuItem.title
        quitItem.title = L10n.text("ui.quit")
        languageLabel.stringValue = L10n.text("ui.language")
        languagePicker.setAccessibilityLabel(languageLabel.stringValue)
        languagePicker.item(at: 0)?.title = L10n.text("ui.language.system")
        languagePicker.selectItem(at: languages.firstIndex(of: L10n.preference)!)
        modeLabel.stringValue = L10n.text("ui.mode")
        modes.setAccessibilityLabel(modeLabel.stringValue)
        modes.setAccessibilityHelp(L10n.text("ui.mode.help"))
        for (index, key) in ["ui.mode.fixed", "ui.mode.segment", "ui.mode.timbre"].enumerated() {
            modes.setLabel(L10n.text(key), forSegment: index)
            modes.setToolTip(L10n.text(key + ".help"), forSegment: index)
        }
        updateStrengthLabel()
        restorationLabel.stringValue = L10n.text("ui.restoration")
        restoration.setAccessibilityLabel(restorationLabel.stringValue)
        restoration.setAccessibilityHelp(L10n.text("ui.restoration.help"))
        for (index, key) in ["ui.restoration.off", "ui.restoration.regression", "ui.restoration.protected"].enumerated() {
            restoration.setLabel(L10n.text(key), forSegment: index)
            restoration.setToolTip(L10n.text(key + ".help"), forSegment: index)
        }
        pitchLabel.stringValue = L10n.text("ui.pitch")
        pitchDown.setAccessibilityLabel(L10n.text("ui.pitch.down"))
        pitchUp.setAccessibilityLabel(L10n.text("ui.pitch.up"))
        pitchReset.title = L10n.text("ui.pitch.reset")
        updatePitchControls()
        privacy.title = L10n.text("ui.privacy")
        refreshStatus()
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
    private func refreshStatus() {
        restoration.isEnabled = mode == .ready
        action.isEnabled = mode == .ready || mode == .waiting || mode == .playing
        action.title = L10n.text(mode == .ready || mode == .starting ? "ui.start" : "ui.stop")
        privacy.isHidden = mode != .waiting && !(mode == .ready && lastError != nil)
        switch mode {
        case .ready:
            status.stringValue = L10n.text(lastError == nil ? "ui.status.ready" : "ui.status.stopped")
            explanation.stringValue = lastError?.localizedDescription ?? L10n.text("ui.detail.ready")
        case .starting:
            status.stringValue = L10n.text("ui.status.starting")
            explanation.stringValue = L10n.text("ui.detail.starting")
        case .waiting:
            status.stringValue = L10n.text("ui.status.waiting")
            explanation.stringValue = L10n.text("ui.detail.waiting")
        case .playing:
            status.stringValue = L10n.text("ui.status.playing")
            explanation.stringValue = L10n.text("ui.detail.playing")
        case .stopping:
            status.stringValue = L10n.text("ui.status.stopping")
            explanation.stringValue = ""
        }
    }

    private func updateStrengthLabel() {
        strengthLabel.stringValue = L10n.text(adaptiveMode == .manual ? "ui.strength" : "ui.strength.base")
        strength.setAccessibilityLabel(strengthLabel.stringValue)
    }
    @objc private func toggle() {
        switch mode {
        case .ready: startSession()
        case .waiting, .playing: stopSession()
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
        updateStrengthLabel()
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
        if semitones == 0 {
            pitchValue.stringValue = L10n.text("ui.pitch.original")
        } else {
            let amount = (semitones > 0 ? "+" : "−") + String(abs(semitones))
            let key = abs(semitones) == 1 ? "ui.pitch.one" : "ui.pitch.many"
            pitchValue.stringValue = L10n.format(key, amount)
        }
        pitchDown.isEnabled = semitones > pitchRange.lowerBound
        pitchUp.isEnabled = semitones < pitchRange.upperBound
        pitchReset.isEnabled = semitones != 0
    }
    private func startSession() {
        guard let selection = RestorationMode(rawValue: Int32(restoration.selectedSegment)) else { return }
        generation += 1
        let token = generation
        lastError = nil
        mode = .starting
        let current = LiveSession(level: level, mode: adaptiveMode, semitones: semitones,
                                  restoration: selection) { [weak self] error in
            DispatchQueue.main.async {
                guard let self = self, self.generation == token else { return }
                self.stopSession(error)
            }
        }
        session = current
        lifecycle.async { [weak self] in
            do {
                try current.start()
                DispatchQueue.main.async {
                    guard let self = self, self.generation == token else { return }
                    self.mode = .waiting
                    self.timer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
                        guard let self = self, self.generation == token else { return }
                        if self.mode == .waiting && current.hasAudio { self.mode = .playing }
                        self.lifecycle.async {
                            do { try current.check() } catch {
                                DispatchQueue.main.async { if self.generation == token { self.stopSession(error) } }
                            }
                        }
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self = self, self.generation == token else { return }
                    self.stopSession(error)
                }
            }
        }
    }
    private func stopSession(_ error: Error? = nil) {
        guard let current = session, mode != .stopping else { return }
        generation += 1
        mode = .stopping
        timer?.invalidate(); timer = nil
        lifecycle.async { [weak self] in
            current.stop()
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.session = nil
                if self.terminating { NSApp.reply(toApplicationShouldTerminate: true) }
                else {
                    self.lastError = error
                    self.mode = .ready
                }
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

// Exercise the same controls and actions as the window without starting audio capture.
private extension Controller {
    func languageSelfTest() throws {
        let domain = "org.accompanimentlab.tap.ui-tests." + UUID().uuidString
        let defaults = UserDefaults(suiteName: domain)!
        defer { defaults.removePersistentDomain(forName: domain) }
        L10n.useTemporaryPreferencesForTesting(defaults)
        L10n.preference = .english
        buildInterface()

        func require(_ condition: Bool, _ message: String) throws {
            guard condition else { throw LiveError("UI language test failed: " + message) }
        }
        func choose(_ language: AppLanguage) throws {
            languagePicker.selectItem(at: languages.firstIndex(of: language)!)
            try require(NSApp.sendAction(languagePicker.action!, to: languagePicker.target, from: languagePicker),
                        "language picker action")
            try require(L10n.preference == language, "language preference")
        }
        try require(status.stringValue == "Ready" && action.title == "Start vocal removal", "English startup")
        strength.selectedSegment = 2
        selectLevel(strength)
        modes.selectedSegment = Int(AdaptiveMode.profile.rawValue)
        changeAdaptive(modes)
        restoration.selectedSegment = Int(RestorationMode.protectedFlow.rawValue)
        stepPitch(pitchUp)
        let originalSession = LiveSession(level: level, mode: adaptiveMode, semitones: semitones,
                                          restoration: .protectedFlow, onFault: { _ in })
        session = originalSession
        let states: [(Mode, String, String)] = [(.ready, "Ready", "已就绪"),
            (.starting, "Getting ready…", "正在准备…"), (.waiting, "Waiting for music", "等待音乐"),
            (.playing, "Removing vocals", "正在去人声"), (.stopping, "Restoring original audio…", "正在恢复原声…")]
        for (state, english, chinese) in states {
            mode = state
            for (language, title) in [(AppLanguage.simplifiedChinese, chinese), (.english, english)] {
                try choose(language)
                try require(mode == state && status.stringValue == title && session === originalSession,
                            "status or session changed")
                try require(level == .full && strength.selectedSegment == 2 && adaptiveMode == .profile
                            && modes.selectedSegment == 2 && restoration.selectedSegment == 2 && semitones == 1,
                            "settings changed")
                try require(restoration.isEnabled == (state == .ready)
                            && action.isEnabled == (state == .waiting || state == .playing || state == .ready)
                            && privacy.isHidden == (state != .waiting), "state-dependent controls")
                try require(modes.accessibilityLabel() == (language == .english ? "Vocal removal mode" : "去人声模式")
                            && strength.accessibilityLabel() == (language == .english ? "Base strength" : "基础强度")
                            && pitchValue.stringValue == (language == .english ? "+1 semitone" : "+1 半音")
                            && modes.toolTip(forSegment: 0) == L10n.text("ui.mode.fixed.help"), "labels and tooltips")
                window.contentView?.layoutSubtreeIfNeeded()
                for control in [languagePicker, modes, strength, restoration, action] as [NSControl] {
                    guard let row = control.superview as? NSStackView else { throw LiveError("Missing control row") }
                    let width = row.fittingSize.width
                    try require(width <= explanation.preferredMaxLayoutWidth, "row needs \(width) points")
                    for visible in row.arrangedSubviews where !visible.isHidden {
                        let required = visible.intrinsicContentSize.width
                        try require(visible.frame.width + 1 >= required, "clipped control: \(type(of: visible))")
                    }
                }
            }
        }
        session = nil
        lastError = AppTextError("ui.incompletePacket")
        mode = .ready
        try require(explanation.stringValue == "The model returned an incomplete audio block.", "English error")
        try choose(.simplifiedChinese)
        try require(status.stringValue == "已停止" && explanation.stringValue == "模型返回了不完整的音频块。"
                    && !privacy.isHidden, "retranslation of a displayed error")
        try choose(.system)
        try require(languagePicker.indexOfSelectedItem == 0 && languagePicker.itemTitle(at: 1) == "English"
                    && languagePicker.itemTitle(at: 2) == "简体中文", "discoverable language choices")
        print("PASS · English and Simplified Chinese controls, playback states, settings, errors and row layout")
    }
}

if CommandLine.arguments.contains("--ui-language-self-test") {
    _ = NSApplication.shared
    do { try Controller().languageSelfTest() } catch { fputs(error.localizedDescription + "\n", stderr); exit(1) }
} else if CommandLine.arguments.contains("--self-test") {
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
