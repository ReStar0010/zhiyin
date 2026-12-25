#!/usr/bin/env swift
// Clean-room MIT macOS InputMethodKit / Carbon TIS black-box benchmark runner.
// Drives any installed macOS Input Method (e.g. Project Key, macOS built-in Zhuyin,
// Zhiyin.app) on frozen TSV files exported by `evals/sentence_eval.py export-tsv`,
// recording committed outputs, commit latency, and process RSS for `import-tsv`.
//
// Usage:
//   swiftc -O tools/macos_ime_bench.swift -o build/macos_ime_bench
//   build/macos_ime_bench --list
//   build/macos_ime_bench --source ProjectKey --process ProjectKey \
//       --in build/reranker_01b/sentence_eval/tsv/input_no_ctx_tones.tsv \
//       --out build/reranker_01b/sentence_eval/tsv/pk_no_ctx_tones.tsv

import ApplicationServices
import Carbon
import Cocoa
import Foundation

private let dachenKeyCode: [Character: CGKeyCode] = [
    "1": 18, "2": 19, "3": 20, "4": 21, "5": 23, "6": 22, "7": 26, "8": 28, "9": 25, "0": 29,
    "-": 27,
    "q": 12, "w": 13, "e": 14, "r": 15, "t": 17, "y": 16, "u": 32, "i": 34, "o": 31, "p": 35,
    "a": 0,  "s": 1,  "d": 2,  "f": 3,  "g": 5,  "h": 4,  "j": 38, "k": 40, "l": 37, ";": 41,
    "z": 6,  "x": 7,  "c": 8,  "v": 9,  "b": 11, "n": 45, "m": 46, ",": 43, ".": 47, "/": 44,
    " ": 49,
]
private let returnKeyCode: CGKeyCode = 36
private let escapeKeyCode: CGKeyCode = 53

struct InputRow {
    let caseId: String
    let context: String
    let dachenKeys: String
    let target: String
}

func stringProp(_ src: TISInputSource, _ key: CFString) -> String {
    guard let ptr = TISGetInputSourceProperty(src, key) else { return "" }
    return Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
}

func boolProp(_ src: TISInputSource, _ key: CFString) -> Bool {
    guard let ptr = TISGetInputSourceProperty(src, key) else { return false }
    return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(ptr).takeUnretainedValue())
}

func allInputSources() -> [TISInputSource] {
    let props = [kTISPropertyInputSourceIsSelectCapable as String: true] as CFDictionary
    guard let list = TISCreateInputSourceList(props, true)?.takeRetainedValue() as? [TISInputSource] else {
        return []
    }
    return list
}

func listSources() {
    for src in allInputSources() {
        let id = stringProp(src, kTISPropertyInputSourceID)
        let name = stringProp(src, kTISPropertyLocalizedName)
        let enabled = boolProp(src, kTISPropertyInputSourceIsEnabled)
        print("\(id)\t\(name)\tenabled=\(enabled)")
    }
}

func findSource(_ query: String) -> TISInputSource? {
    let q = query.lowercased()
    for src in allInputSources() {
        let id = stringProp(src, kTISPropertyInputSourceID)
        let name = stringProp(src, kTISPropertyLocalizedName)
        if id.lowercased() == q || id.lowercased().contains(q) || name.lowercased().contains(q) {
            return src
        }
    }
    return nil
}

func sampleProcessRssMb(_ procName: String) -> Double {
    guard !procName.isEmpty else { return 0.0 }
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
    task.arguments = ["-x", procName]
    let pipe = Pipe()
    task.standardOutput = pipe
    try? task.run()
    task.waitUntilExit()
    let pids = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
        .split(whereSeparator: \.isNewline).map(String.init) ?? []
    guard !pids.isEmpty else { return 0.0 }

    let ps = Process()
    ps.executableURL = URL(fileURLWithPath: "/bin/ps")
    ps.arguments = ["-o", "rss=", "-p", pids.joined(separator: ",")]
    let psPipe = Pipe()
    ps.standardOutput = psPipe
    try? ps.run()
    ps.waitUntilExit()
    let lines = String(data: psPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
        .split(whereSeparator: \.isNewline) ?? []
    var totalKb = 0.0
    for l in lines {
        totalKb += Double(l.trimmingCharacters(in: .whitespaces)) ?? 0.0
    }
    return totalKb / 1024.0
}

func pumpRunLoop(ms: Int) {
    let deadline = Date().addingTimeInterval(Double(ms) / 1000.0)
    while Date() < deadline {
        RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.004))
    }
}

func postKey(_ code: CGKeyCode, delayMs: Int) {
    guard let src = CGEventSource(stateID: .hidSystemState),
          let down = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: true),
          let up = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: false) else {
        return
    }
    down.flags = []
    up.flags = []
    down.post(tap: .cghidEventTap)
    pumpRunLoop(ms: max(1, delayMs / 2))
    up.post(tap: .cghidEventTap)
    pumpRunLoop(ms: max(1, delayMs - delayMs / 2))
}

func loadTsv(_ path: String, limit: Int?) throws -> [InputRow] {
    let raw = try String(contentsOfFile: path, encoding: .utf8)
    var rows: [InputRow] = []
    for (idx, line) in raw.components(separatedBy: .newlines).enumerated() {
        if line.isEmpty || (idx == 0 && line.hasPrefix("case_id\t")) { continue }
        let cols = line.components(separatedBy: "\t")
        guard cols.count >= 7 else { continue }
        let ctx = cols[3].replacingOccurrences(of: "\\n", with: "\n")
        rows.append(InputRow(caseId: cols[0], context: ctx, dachenKeys: cols[5], target: cols[6]))
        if let lim = limit, rows.count >= lim { break }
    }
    return rows
}

var listOnly = false
var sourceQuery = ""
var inPath = ""
var outPath = ""
var procName = ""
var keyDelayMs = 8
var commitWaitMs = 160
var rowLimit: Int? = nil

var i = 1
let args = CommandLine.arguments
while i < args.count {
    switch args[i] {
    case "--list": listOnly = true
    case "--source": i += 1; sourceQuery = args[i]
    case "--in": i += 1; inPath = args[i]
    case "--out": i += 1; outPath = args[i]
    case "--process": i += 1; procName = args[i]
    case "--key-delay-ms": i += 1; keyDelayMs = Int(args[i]) ?? 8
    case "--wait-ms": i += 1; commitWaitMs = Int(args[i]) ?? 160
    case "--limit": i += 1; rowLimit = Int(args[i])
    default:
        fputs("Unknown arg: \(args[i])\n", stderr)
        exit(2)
    }
    i += 1
}

if listOnly {
    listSources()
    exit(0)
}

guard !sourceQuery.isEmpty, !inPath.isEmpty, !outPath.isEmpty else {
    fputs("Usage: macos_ime_bench --list | --source ID --in FILE.tsv --out OUT.tsv [--process NAME]\n", stderr)
    exit(2)
}

guard AXIsProcessTrusted() else {
    fputs("ERROR: Accessibility permission required to post CGEvent keystrokes.\n", stderr)
    exit(1)
}

guard let targetSource = findSource(sourceQuery) else {
    fputs("ERROR: Input source matching '\(sourceQuery)' not found. Run with --list.\n", stderr)
    exit(1)
}

let origSource = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue()
defer {
    if let orig = origSource { TISSelectInputSource(orig) }
}

let rows = try loadTsv(inPath, limit: rowLimit)
let app = NSApplication.shared
app.setActivationPolicy(.regular)

let win = NSWindow(
    contentRect: NSRect(x: 120, y: 120, width: 640, height: 260),
    styleMask: [.titled],
    backing: .buffered,
    defer: false
)
win.title = "Zhiyin Clean-Room IME Benchmark Harness"
let textView = NSTextView(frame: NSRect(x: 0, y: 0, width: 640, height: 260))
textView.isRichText = false
textView.isAutomaticQuoteSubstitutionEnabled = false
textView.isAutomaticDashSubstitutionEnabled = false
textView.isAutomaticTextReplacementEnabled = false
textView.isAutomaticSpellingCorrectionEnabled = false
win.contentView = textView
win.makeKeyAndOrderFront(nil)
win.makeFirstResponder(textView)
app.activate(ignoringOtherApps: true)
pumpRunLoop(ms: 300)

TISEnableInputSource(targetSource)
let status = TISSelectInputSource(targetSource)
guard status == noErr else {
    fputs("ERROR: TISSelectInputSource failed with status \(status)\n", stderr)
    exit(1)
}
pumpRunLoop(ms: 500)

// Two warm-up probes outside the test set
for probe in ["su3cl3 ", "5j/4u; "] {
    textView.string = ""
    textView.setSelectedRange(NSRange(location: 0, length: 0))
    pumpRunLoop(ms: 60)
    for ch in probe {
        if let kc = dachenKeyCode[ch] { postKey(kc, delayMs: keyDelayMs) }
    }
    postKey(returnKeyCode, delayMs: keyDelayMs)
    pumpRunLoop(ms: commitWaitMs)
}

var outLines = ["case_id\tpred\tlatency_ms\trss_mb"]
var peakRss = 0.0

for (idx, row) in rows.enumerated() {
    postKey(escapeKeyCode, delayMs: 4)
    textView.unmarkText()
    textView.string = row.context
    let prefixLen = (row.context as NSString).length
    textView.setSelectedRange(NSRange(location: prefixLen, length: 0))
    pumpRunLoop(ms: 40)

    let t0 = CFAbsoluteTimeGetCurrent()
    for ch in row.dachenKeys {
        guard let kc = dachenKeyCode[ch] else {
            fputs("WARN: unmapped Dachen char '\(ch)' in \(row.caseId)\n", stderr)
            continue
        }
        postKey(kc, delayMs: keyDelayMs)
    }
    postKey(returnKeyCode, delayMs: keyDelayMs)
    pumpRunLoop(ms: commitWaitMs)
    let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    if textView.hasMarkedText() {
        textView.unmarkText()
        pumpRunLoop(ms: 30)
    }
    let fullNs = textView.string as NSString
    let pred = fullNs.length >= prefixLen ? fullNs.substring(from: prefixLen) : textView.string
    let cleanPred = pred.replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: "")

    if idx % 10 == 0 {
        peakRss = max(peakRss, sampleProcessRssMb(procName))
    }
    outLines.append(String(format: "%@\t%@\t%.1f\t%.1f", row.caseId, cleanPred, elapsedMs, peakRss))
    if (idx + 1) % 20 == 0 || idx + 1 == rows.count {
        fputs("[macos_ime_bench] \(idx + 1)/\(rows.count) (\(row.caseId) -> \(cleanPred), rss=\(String(format: "%.1f", peakRss))MB)\n", stderr)
    }
}

let outDir = (outPath as NSString).deletingLastPathComponent
try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
try (outLines.joined(separator: "\n") + "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
if let orig = origSource { TISSelectInputSource(orig) }
exit(0)
