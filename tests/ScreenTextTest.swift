// Tests of ime/macos/ScreenText.swift on made-up windows: tests/test_screen_text.py builds and runs it.
import CoreGraphics
import Foundation

final class FakeNode: ScreenNode {
    let role: String, text: String?, frame: CGRect?, children: [FakeNode]
    private(set) weak var parent: FakeNode?

    init(_ role: String, _ text: String? = nil, x: CGFloat = 0, width: CGFloat = 0, _ children: [FakeNode] = []) {
        self.role = role
        self.text = text
        self.frame = width > 0 ? CGRect(x: x, y: 0, width: width, height: 20) : nil
        self.children = children
        children.forEach { $0.parent = self }
    }
    func isSame(as other: FakeNode) -> Bool { self === other }
}

func said(_ text: String, x: CGFloat = 300, width: CGFloat = 500) -> FakeNode {
    FakeNode("AXGroup", x: x, width: width, [FakeNode("AXStaticText", text)])
}

func check(_ name: String, _ got: String, _ expected: String) {
    guard got != expected else { return }
    print("\(name): got \(got.debugDescription), expected \(expected.debugDescription)")
    exit(1)
}

func read(_ field: FakeNode, seconds: TimeInterval = 5) -> String {
    ScreenText.above(field, until: Date().addingTimeInterval(seconds))
}

// A chat window: a list of chats, the messages, the field with a button before it.
let field = FakeNode("AXTextArea", x: 310, width: 480, [FakeNode("AXStaticText", "草稿")])
let window = FakeNode("AXWindow", x: 0, width: 1000, [
    FakeNode("AXGroup", x: 0, width: 1000, [
        FakeNode("AXGroup", x: 0, width: 250, [FakeNode("AXStaticText", "別的對話")]),
        FakeNode("AXGroup", x: 250, width: 750, [  // wider than the field, so looked into
            said("第一則"), said("旁邊", x: 850, width: 150), said("第二則"),
            FakeNode("AXTextField", "搜尋字", x: 300, width: 500, [FakeNode("AXStaticText", "搜尋字")]),
        ]),
        FakeNode("AXGroup", x: 300, width: 500, [
            FakeNode("AXButton", x: 300, width: 40, [FakeNode("AXStaticText", "附加檔案")]),
            field,
            FakeNode("AXStaticText", "下面的說明", x: 300, width: 500),
        ]),
    ]),
])
let app = FakeNode("AXApplication", nil, [FakeNode("AXWindow", x: 0, width: 1000, [said("別的視窗")]), window])
check("the messages alone, in order", read(field), "第一則\n第二則")
check("no time", read(field, seconds: -1), "")

let long = FakeNode("AXTextArea", x: 300, width: 500)
let much = FakeNode("AXWindow", x: 0, width: 1000,
                    [said("最舊"), said(String(repeating: "舊", count: 1000)), said(String(repeating: "新", count: 1000)), long])
check("the nearest \(ScreenText.wanted) characters", read(long),
      String(repeating: "舊", count: ScreenText.wanted - 1001) + "\n" + String(repeating: "新", count: 1000))

let bare = FakeNode("AXTextArea")
let unknown = FakeNode("AXWindow", nil, [said("甲"), bare])
check("a field that does not say where it is", read(bare), "")
withExtendedLifetime([app, much, unknown]) { print("OK") }
