import CoreGraphics
import Foundation

/// An element of a window as Accessibility shows it (ScreenReader.swift), or
/// a made-up one in tests/ScreenTextTest.swift.
protocol ScreenNode {
    var role: String { get }
    /// What a piece of text says.
    var text: String? { get }
    var frame: CGRect? { get }
    var parent: Self? { get }
    var children: [Self] { get }
    func isSame(as other: Self) -> Bool
}

/// Finds the text above a text field: in a chat, the last messages.
enum ScreenText {
    static let wanted = 1400  // characters; SCREEN_CHARS in zhiyin/engine/tuning.py
    private static let maxLevels = 60
    /// Never read: what the user wrote in other fields, and the names of controls.
    private static let skippedRoles: Set<String> = [
        "AXTextField", "AXTextArea", "AXComboBox", "AXButton", "AXPopUpButton", "AXMenuButton",
        "AXCheckBox", "AXRadioButton", "AXMenuBar", "AXMenu", "AXToolbar",
    ]

    /// Up to `wanted` characters of the text nearest before `field` in its
    /// window, in reading order, looking no longer than until `deadline`.
    ///
    /// Climbs from the field to the window and at each level goes through
    /// what precedes it, last first. Only what lies above or below the field
    /// counts: a list of other chats beside it is not what the user answers.
    static func above<Node: ScreenNode>(_ field: Node, until deadline: Date) -> String {
        guard let column = field.frame, column.width > 0 else { return "" }
        var pieces: [String] = []  // last first
        var count = 0
        var done: Bool { count >= wanted || Date() >= deadline }

        // `inColumn`: a node around this one was found to lie in the field's
        // column, so it needs no look at its frame (a call to the app each).
        func collect(_ node: Node, inColumn: Bool) {
            if done { return }
            let role = node.role
            if skippedRoles.contains(role) { return }
            var inColumn = inColumn
            if !inColumn, let frame = node.frame, frame.width > 0 {
                if frame.maxX <= column.minX || frame.minX >= column.maxX { return }
                inColumn = frame.width <= 1.5 * column.width  // wider: it may hold other columns too
            }
            if role == "AXStaticText" {
                if let text = node.text, !text.isEmpty {
                    pieces.append(text)
                    count += text.count
                }
                return
            }
            for child in node.children.reversed() { collect(child, inColumn: inColumn) }
        }

        var node = field
        for _ in 0..<maxLevels {
            guard !done, let parent = node.parent, parent.role != "AXApplication" else { break }
            let siblings = parent.children
            if let own = siblings.firstIndex(where: { $0.isSame(as: node) }) {
                for sibling in siblings[..<own].reversed() { collect(sibling, inColumn: false) }
            }
            if parent.role == "AXWindow" { break }
            node = parent
        }
        return String(pieces.reversed().joined(separator: "\n").suffix(wanted))
    }
}
