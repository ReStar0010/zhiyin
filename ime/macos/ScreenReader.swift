import ApplicationServices
import Carbon
import Cocoa

/// Reads the text above an empty text field as the user starts a message in
/// it, so that the engine ranks its words higher: an answer often repeats
/// them (zhiyin/engine/on_screen.py).
///
/// Off unless the user turns it on in the input menu, and it needs the
/// Accessibility permission. The text goes to the ranking daemon and is kept
/// in memory only; how many characters were read is all that is shown.
/// Password fields are never read, nor the apps in `neverRead` and those the
/// user excluded.
///
/// Electron and Chromium apps describe their windows only once asked, and
/// then go on doing so until they quit: see `wake`.
enum ScreenReader {
    static let enabledKey = "ReadScreen"
    private static let excludedKey = "ReadScreenExcluded"  // bundle identifiers
    private static let neverRead: Set<String> = [
        "com.apple.Passwords", "com.apple.keychainaccess", "com.1password.1password",
        "com.agilebits.onepassword7", "com.bitwarden.desktop", "org.keepassxc.keepassxc",
        "com.dashlane.Dashlane", "com.lastpass.LastPass", "in.sinew.Enpass-Desktop",
    ]
    private static let timeLimit: TimeInterval = 0.08  // T3 Code takes about 0.01
    /// Between two readings of an app: a second message begun sooner, even in
    /// another of its chats, keeps the text read for the first.
    private static let pause: TimeInterval = 3

    private static let queue = DispatchQueue(label: "org.zhiyin.screen", qos: .userInitiated)

    // On the main thread only.
    /// The app whose text the daemon has or is about to get, and when it was
    /// last read; nil after `forget`, which makes readings still under way
    /// come to nothing.
    private static var current: (app: pid_t, readAt: Date)?
    /// Whether the daemon may hold text: also at the start, as it outlives us.
    private static var sentText = true
    private static var woken: Set<pid_t> = []  // apps that `wake` was tried on
    /// What the last reading found, for the menu: "T3 Code：812 字".
    private(set) static var lastResult: String?

    static var enabled: Bool { UserDefaults.standard.bool(forKey: enabledKey) }
    static var permitted: Bool { AXIsProcessTrusted() }

    /// Turning it on asks for the permission, if it is missing.
    static func toggle() {
        let on = !enabled
        UserDefaults.standard.set(on, forKey: enabledKey)
        if on {
            let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
            _ = AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary)
        } else {
            forget()
            lastResult = nil
        }
    }

    static func excludes(_ bundleID: String) -> Bool {
        neverRead.contains(bundleID)
            || (UserDefaults.standard.stringArray(forKey: excludedKey) ?? []).contains(bundleID)
    }

    /// Whether the user may choose for this app: the built-in ones stay excluded.
    static func canChoose(_ bundleID: String) -> Bool { !neverRead.contains(bundleID) }

    static func toggleExcluded(_ bundleID: String) {
        var excluded = UserDefaults.standard.stringArray(forKey: excludedKey) ?? []
        if let index = excluded.firstIndex(of: bundleID) {
            excluded.remove(at: index)
        } else {
            excluded.append(bundleID)
            forget()
        }
        UserDefaults.standard.set(excluded, forKey: excludedKey)
    }

    /// The user starts typing into an empty text field of the app. Returns at
    /// once; the text reaches the daemon a few keys later at most.
    static func messageStarts(in bundleID: String?) {
        guard enabled else { return }
        guard let bundleID, !excludes(bundleID), !IsSecureEventInputEnabled(), permitted,
              let app = NSWorkspace.shared.frontmostApplication, app.bundleIdentifier == bundleID
        else {
            forget()  // what was above another field is not above this one
            return
        }
        let pid = app.processIdentifier
        if let current, current.app == pid, Date().timeIntervalSince(current.readAt) < pause { return }
        forget()
        current = (pid, Date())
        read(app)
    }

    private static func forget() {
        current = nil
        send("")
    }

    private static func read(_ app: NSRunningApplication) {
        let pid = app.processIdentifier
        queue.async {
            let text = textAboveField(of: pid)
            DispatchQueue.main.async {
                guard current?.app == pid else { return }  // forgotten meanwhile, or in another app now
                lastResult = "\(app.localizedName ?? "?")：\(text.count) 字"
                if !text.isEmpty {
                    send(text)
                } else if woken.insert(pid).inserted {
                    wake(app)
                }
            }
        }
    }

    /// Nothing was read, maybe because the app is only starting to describe
    /// its window (being asked makes Electron and Chromium start). Looks
    /// again after a second, then once more with Electron's own switch on,
    /// AXManualAccessibility; other apps ignore it. Once per run of the
    /// app, or again if the user left it meanwhile.
    private static func wake(_ app: NSRunningApplication) {
        let pid = app.processIdentifier
        for (delay, switchOn) in [(1.0, false), (1.5, true), (4.0, false)] {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                guard current?.app == pid, NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else {
                    woken.remove(pid)  // left meanwhile: try again next time
                    return
                }
                if sentText { return }  // awake
                if switchOn {
                    queue.async {
                        AXUIElementSetAttributeValue(
                            AXUIElementCreateApplication(pid), "AXManualAccessibility" as CFString, kCFBooleanTrue)
                    }
                } else {
                    read(app)
                }
            }
        }
    }

    private static func send(_ text: String) {
        if text.isEmpty && !sentText { return }
        sentText = !text.isEmpty
        EngineClient.shared.send(["op": "screen", "text": text])
    }

    // MARK: - On `queue` only

    /// An app that hangs must not hold up the queue: each question to it
    /// waits this long at most (the system-wide element sets it for all).
    private static let limitWaiting: Void = {
        AXUIElementSetMessagingTimeout(AXUIElementCreateSystemWide(), 0.1)
    }()

    private static func textAboveField(of pid: pid_t) -> String {
        _ = limitWaiting
        let app = AXNode(element: AXUIElementCreateApplication(pid))
        _ = app.role  // this is what makes Electron and Chromium start describing their windows
        guard let field = app.node("AXFocusedUIElement"),
              field.value("AXSubrole") as? String != "AXSecureTextField"
        else { return "" }
        return ScreenText.above(field, until: Date().addingTimeInterval(timeLimit))
    }
}

private struct AXNode: ScreenNode {
    let element: AXUIElement

    func value(_ attribute: String) -> CFTypeRef? {
        var value: CFTypeRef?
        let error = AXUIElementCopyAttributeValue(element, attribute as CFString, &value)
        return error == .success ? value : nil
    }

    func node(_ attribute: String) -> AXNode? {
        guard let value = value(attribute), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return AXNode(element: value as! AXUIElement)
    }

    var role: String { value("AXRole") as? String ?? "" }
    var text: String? { value("AXValue") as? String }
    var parent: AXNode? { node("AXParent") }
    var children: [AXNode] {
        (value("AXChildren") as? [AXUIElement] ?? []).map(AXNode.init)
    }
    var frame: CGRect? {
        var frame = CGRect.zero
        if read("AXFrame", .cgRect, into: &frame) { return frame }
        // Not every app has that one.
        let whole = read("AXPosition", .cgPoint, into: &frame.origin) && read("AXSize", .cgSize, into: &frame.size)
        return whole ? frame : nil
    }
    private func read<T: BitwiseCopyable>(_ attribute: String, _ type: AXValueType, into result: inout T) -> Bool {
        guard let value = value(attribute), CFGetTypeID(value) == AXValueGetTypeID() else { return false }
        return AXValueGetValue(value as! AXValue, type, &result)
    }
    func isSame(as other: AXNode) -> Bool { CFEqual(element, other.element) }
}
