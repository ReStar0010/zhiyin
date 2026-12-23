import Foundation

/// The selected text and the explanation shown beside it are deliberately separate.
/// In particular, a full-width space inserts just U+3000, never its name.
struct Punctuation: Equatable {
    let text: String
    let name: String

    // Read the local input method's data once, without linking a private framework.
    // Resource names are not a public API, so keep a standalone fallback.
    private static func table<Value: Decodable>(_ file: String) -> [String: Value] {
        let directory = "/System/Library/PrivateFrameworks/CoreChineseEngine.framework/Resources"
        let url = URL(fileURLWithPath: directory).appendingPathComponent(file)
        guard let data = try? Data(contentsOf: url) else { return [:] }
        return (try? PropertyListDecoder().decode([String: Value].self, from: data)) ?? [:]
    }

    static let primary = [
        "<": "，", ">": "。", "?": "？", "!": "！", ":": "：", "\"": "、", "\\": "、",
        "[": "「", "]": "」", "{": "『", "}": "』", "(": "（", ")": "）",
    ]
    private static let fallback = [
        "，": ["、", "　", "《", "〈", "＜"],
        "。": ["⋯⋯", "　", "・", "·", "．", "》", "〉", "＞"],
        "？": ["/", "／", "÷"], "！": ["１"], "：": ["；"], "、": ["\\", "＼", "｜"],
        "「": ["『", "【", "〖", "〔", "［", "｛"], "」": ["』", "】", "〗", "〕", "］", "｝"],
        "『": ["「", "【", "〖", "〔", "［", "｛"], "』": ["」", "】", "〗", "〕", "］", "｝"],
        "（": ["９"], "）": ["０"],
    ]
    private static let fallbackNames = [
        "，": "全形逗號", "、": "頓號", "　": "全形空格", "《": "左雙書名號", "〈": "左書名號", "＜": "全形小於",
        "。": "句號", "⋯⋯": "刪節號", "・": "全形間隔號", "·": "間隔號", "．": "全形西式句點",
        "》": "右雙書名號", "〉": "右書名號", "＞": "全形大於", "？": "全形問號", "！": "全形驚嘆號",
        "：": "全形冒號", "；": "全形分號", "／": "全形斜線", "/": "斜線", "÷": "除號",
        "\\": "反斜線", "＼": "全形反斜線", "｜": "全形豎線", "「": "左引號", "」": "右引號",
        "『": "左雙引號", "』": "右雙引號", "【": "左方頭括號", "】": "右方頭括號",
        "〖": "左空心方頭括號", "〗": "右空心方頭括號", "〔": "左六角括號", "〕": "右六角括號",
        "［": "全形左中括號", "］": "全形右中括號", "｛": "全形左大括號", "｝": "全形右大括號",
        "（": "全形左括號", "）": "全形右括號", "１": "全形數字一", "９": "全形數字九", "０": "全形數字零",
    ]

    private static let alternatives: [String: [String]] = table("CIMPunctuationCandidates.plist")
    private static let names: [String: String] = table("CIMPunctuationDescription_zh_Hant.strings")

    static func candidates(for first: String) -> [Punctuation] {
        let rest = alternatives[first] ?? fallback[first] ?? []
        return ([first] + rest).map { mark in
            Punctuation(text: mark, name: names[mark] ?? fallbackNames[mark] ?? mark)
        }
    }
}
