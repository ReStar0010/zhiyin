import Carbon
import Foundation

/// What the release build does besides typing: the command-line modes the
/// installer, the uninstaller and the login agent run (see main.swift). The
/// login agent itself, /Library/LaunchAgents/org.zhiyin.engine.app.plist,
/// is installed and removed by the package's scripts.
enum Setup {
    /// The input sources of this bundle (the input method, and its modes if
    /// it had any): those the user has enabled, or with `all` every
    /// registered one.
    private static func inputSources(_ bundleID: String, all: Bool) -> [TISInputSource] {
        let filter = [kTISPropertyBundleID as String: bundleID] as CFDictionary
        guard let list = TISCreateInputSourceList(filter, all)?.takeRetainedValue()
            as? [TISInputSource] else { return [] }
        return list
    }

    private static func property(_ source: TISInputSource, _ key: CFString) -> AnyObject? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue()
    }

    /// `Zhiyin --register`: adds 知音 to the user's input sources. If it is
    /// there already (every update), this does nothing: registering or
    /// enabling it again gains nothing, and on macOS 26 enabling opens System
    /// Settings, where the user has to confirm. For the same reason a noErr
    /// from TISEnableInputSource means only that macOS was asked. A bundle
    /// macOS has not seen before (a first install) may be listed only after
    /// the user logs out and in. Returns 0 when 知音 was there or both calls
    /// answered noErr, 1 otherwise.
    static func register() -> Int32 {
        let bundle = Bundle.main
        guard let bundleID = bundle.bundleIdentifier else {
            print("no bundle identifier")
            return 1
        }
        // The list, not kTISPropertyInputSourceIsEnabled, which can stay true
        // for an input source macOS has dropped.
        if !inputSources(bundleID, all: false).isEmpty {
            print("\(bundleID) is already among the input sources")
            return 0
        }
        let status = TISRegisterInputSource(bundle.bundleURL as CFURL)
        print("TISRegisterInputSource(\(bundle.bundlePath)): \(status)")
        if status != noErr { return 1 }
        let sources = inputSources(bundleID, all: true)
        if sources.isEmpty {
            print("no input source of \(bundleID) is registered yet: log out and back in")
            return 1
        }
        var failed = false
        for source in sources {
            let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
            let capable = property(source, kTISPropertyInputSourceIsEnableCapable) as? Bool ?? false
            if !capable {
                print("\(id): cannot be enabled on its own")
                continue
            }
            let result = TISEnableInputSource(source)
            print("TISEnableInputSource(\(id)): \(result)")
            failed = failed || result != noErr
        }
        return failed ? 1 : 0
    }

    /// `Zhiyin --register-later`: the one-shot launchd job postinstall
    /// starts in the user's login session (org.zhiyin.register). It waits
    /// for the installer to finish, which registers the app with Launch
    /// Services only after postinstall, and then does what --register does,
    /// once: a second TISEnableInputSource would ask the user again. Last,
    /// it starts the input method, which macOS does not always start again
    /// by itself after an update stopped it.
    static func registerLater() -> Int32 {
        Thread.sleep(forTimeInterval: 10)
        let status = register()
        _ = run("/usr/bin/open", ["-g", Bundle.main.bundlePath])
        return status
    }

    /// Runs a program and waits for it; its exit status, or 1 if it could
    /// not be started.
    private static func run(_ path: String, _ arguments: [String]) -> Int32 {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = arguments
        do {
            try process.run()
        } catch {
            print("\(path): \(error.localizedDescription)")
            return 1
        }
        process.waitUntilExit()
        return process.terminationStatus
    }

    /// `Zhiyin --unregister`, run by release/uninstall.sh as the user:
    /// disables the input sources.
    static func unregister() -> Int32 {
        if let bundleID = Bundle.main.bundleIdentifier {
            for source in inputSources(bundleID, all: true) {
                let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
                print("TISDisableInputSource(\(id)): \(TISDisableInputSource(source))")
            }
        }
        return 0
    }

    /// `Zhiyin --run-daemon`, the login agent's program: becomes the ranking
    /// daemon (execve, so launchd watches the daemon itself), started the
    /// way the input method starts it, with its output in server.log.
    /// Returns only if that fails.
    static func runDaemon() -> Int32 {
        guard let command = DaemonCommand.current else {
            print("no daemon command")
            return 1
        }
        let argv = [command.executable] + command.arguments + ["--redirect-output"]
        let env = command.environment.map { "\($0.key)=\($0.value)" }
        var cArgv: [UnsafeMutablePointer<CChar>?] = argv.map { strdup($0) } + [nil]
        var cEnv: [UnsafeMutablePointer<CChar>?] = env.map { strdup($0) } + [nil]
        execve(command.executable, &cArgv, &cEnv)
        perror("execve \(command.executable)")
        return 1
    }
}
