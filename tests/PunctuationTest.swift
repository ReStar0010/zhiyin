import Cocoa
import InputMethodKit

final class BlankDocument: NSObject, IMKTextInput {
    var text = ""
    var marked = ""
    func string(_ value: Any?) -> String { (value as? NSAttributedString)?.string ?? value as? String ?? "" }
    func insertText(_ value: Any!, replacementRange: NSRange) {
        text += string(value)
        marked = ""
    }
    func setMarkedText(_ value: Any!, selectionRange: NSRange, replacementRange: NSRange) {
        marked = string(value)
    }
    func selectedRange() -> NSRange { NSRange(location: length(), length: 0) }
    func markedRange() -> NSRange {
        NSRange(location: marked.isEmpty ? NSNotFound : length(), length: marked.utf16.count)
    }
    func attributedSubstring(from range: NSRange) -> NSAttributedString! {
        NSAttributedString(string: (text as NSString).substring(with: range))
    }
    func length() -> Int { text.utf16.count }
    func characterIndex(
        for point: NSPoint, tracking mappingMode: IMKLocationToOffsetMappingMode,
        inMarkedRange: UnsafeMutablePointer<ObjCBool>!
    ) -> Int { 0 }
    func attributes(forCharacterIndex index: Int, lineHeightRectangle lineRect: UnsafeMutablePointer<NSRect>!)
        -> [AnyHashable: Any]!
    {
        lineRect.pointee = NSRect(x: 280, y: 500, width: 1, height: 20)
        return [:]
    }
    func validAttributesForMarkedText() -> [Any]! { [] }
    func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String!) {}
    func selectMode(_ modeIdentifier: String!) {}
    func supportsUnicode() -> Bool { true }
    func bundleIdentifier() -> String! { "org.example.PunctuationTest" }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String! { "BlankDocument" }
    func string(from range: NSRange, actualRange: NSRangePointer!) -> String! {
        (text as NSString).substring(with: range)
    }
    func firstRect(forCharacterRange aRange: NSRange, actualRange: NSRangePointer!) -> NSRect { .zero }
}

// Keep the test client away from the live ranking socket.
guard let home = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"],
    URL(fileURLWithPath: NSHomeDirectory()).resolvingSymlinksInPath()
        == URL(fileURLWithPath: home).resolvingSymlinksInPath()
else {
    fatalError("Run via tests/test_punctuation.py with a temporary home")
}
NSApplication.shared.setActivationPolicy(.accessory)
// cfprefsd can outlive the temporary home. Reset only the test executable's settings.
func resetPreferences() {
    UserDefaults.standard.removeObject(forKey: Settings.punctuationCandidatesKey)
    UserDefaults.standard.removeObject(forKey: Settings.numberPicksMarkKey)
}
resetPreferences()
defer { resetPreferences() }
let document = BlankDocument()
let controller = ZhiyinInputController()

let candidates = "標點符號選字"
let numbers = "用數字鍵選標點"
func toggle(_ title: String) {
    guard let item = controller.menu().item(withTitle: title), let action = item.action else {
        fatalError("Missing menu action for \(title)")
    }
    precondition(NSApp.sendAction(action, to: controller, from: item))
}

func press(_ chars: String, code: UInt16, flags: NSEvent.ModifierFlags = [], handled: Bool = true) {
    let event = NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
        windowNumber: 0, context: nil, characters: chars, charactersIgnoringModifiers: chars,
        isARepeat: false, keyCode: code)!
    let consumed = controller.handle(event, client: document)
    precondition(consumed == handled, "unexpected handling of key \(code)")
}

func expect(_ text: String, marked: String = "", line: UInt = #line) {
    precondition(
        document.text == text && document.marked == marked,
        "line \(line): inserted [\(document.text)], marked [\(document.marked)]")
}

func comma() { press("<", code: 43, flags: .shift) }

precondition(controller.menu().item(withTitle: candidates)?.state == .off)
precondition(controller.menu().item(withTitle: numbers) == nil)
comma()
expect("，")
press("\r", code: 36, handled: false)
document.text = ""

toggle(candidates)
precondition(controller.menu().item(withTitle: candidates)?.state == .on)
precondition(controller.menu().item(withTitle: numbers)?.state == .on)
comma()
expect("", marked: "，")
press("\r", code: 36)
expect("，")
press("\r", code: 36, handled: false)
expect("，")

comma()
press("\t", code: 48)
expect("，", marked: "、")
press("\u{3}", code: 76, flags: .numericPad)
expect("，、")

comma()
press("3", code: 20)
expect("，、\u{3000}")
comma()
press("4", code: 21)
expect("，、\u{3000}《")

press("?", code: 44, flags: .shift)
press("!", code: 18, flags: .shift)
expect("，、\u{3000}《？", marked: "！")
press("\r", code: 36)
expect("，、\u{3000}《？！")

for (key, code) in [("\u{1b}", UInt16(53)), ("\u{7f}", UInt16(51))] {
    comma()
    press(key, code: code)
    expect("，、\u{3000}《？！")
}

toggle(numbers)
comma()
press("1", code: 18)
expect("，、\u{3000}《？！，", marked: "ㄅ")
press("\u{1b}", code: 53)

// Turning the list off restores the original key map, including ASCII parentheses.
toggle(candidates)
document.text = ""
precondition(ZhiyinInputController().menu().item(withTitle: candidates)?.state == .off)
precondition(controller.menu().item(withTitle: numbers) == nil)
press("(", code: 25, flags: .shift, handled: false)
press(")", code: 29, flags: .shift, handled: false)
comma()
press(">", code: 47, flags: .shift)
press("?", code: 44, flags: .shift)
press(":", code: 41, flags: .shift)
press("\"", code: 39, flags: .shift)
press("!", code: 18, flags: .shift)
press("[", code: 33)
press("]", code: 30)
press("{", code: 33, flags: .shift)
press("}", code: 30, flags: .shift)
press("\\", code: 42)
expect("，。？：、！「」『』、")
press("\r", code: 36, handled: false)

toggle(candidates)
precondition(ZhiyinInputController().menu().item(withTitle: candidates)?.state == .on)
precondition(controller.menu().item(withTitle: numbers)?.state == .off)
document.text = ""
press("(", code: 25, flags: .shift)
expect("", marked: "（")
press(")", code: 29, flags: .shift)
expect("（", marked: "）")
press("\r", code: 36)
expect("（）")

// Switching the list off mid-selection accepts the highlighted mark exactly once.
comma()
press("\t", code: 48)
expect("（）", marked: "、")
toggle(candidates)
expect("（）、")
press("\r", code: 36, handled: false)
expect("（）、")
print("OK")
