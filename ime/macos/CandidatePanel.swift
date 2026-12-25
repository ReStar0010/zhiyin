import Cocoa

/// A borderless panel under the caret: one page of candidates, one a line,
/// the highlighted one inverted, then the page number or a status. The typed
/// Zhuyin is not repeated: the marked text shows it, and a long one made the
/// panel as wide as itself.
final class CandidatePanel {
    private let panel: NSPanel
    private let label = NSTextField(labelWithString: "")
    private let padding: CGFloat = 6
    private var rows: [PunctuationRow] = []
    private var pickMark: ((Int) -> Void)?

    init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 200, height: 40),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered, defer: true)
        panel.level = .popUpMenu
        panel.hasShadow = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let box = NSVisualEffectView()
        box.material = .menu
        box.blendingMode = .behindWindow
        box.state = .active
        box.wantsLayer = true
        box.layer?.cornerRadius = 8
        box.layer?.masksToBounds = true
        label.font = NSFont.systemFont(ofSize: 16)
        label.translatesAutoresizingMaskIntoConstraints = false
        box.addSubview(label)
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: padding),
            label.topAnchor.constraint(equalTo: box.topAnchor, constant: padding),
        ])
        panel.contentView = box
    }

    /// - Parameters:
    ///   - page: the candidates of the current page
    ///   - selected: index into `page` to highlight, or nil (e.g. while a new
    ///     ranking is pending — kept undimmed to avoid per-keystroke flicker)
    ///   - footer: e.g. "1/3", or a status such as "載入中…"
    ///   - caret: the caret's rectangle in screen coordinates
    func show(page: [String], selected: Int?, footer: String, caret: NSRect) {
        clearMarks()
        label.isHidden = false
        let text = NSMutableAttributedString()
        let dim: [NSAttributedString.Key: Any] = [
            .foregroundColor: NSColor.secondaryLabelColor,
            // Same-width digits: ⇧1..⇧4 line up, and the page number (2/12, 9/12)
            // keeps its width as you turn pages.
            .font: NSFont.monospacedDigitSystemFont(ofSize: 13, weight: .regular),
        ]
        for (i, word) in page.enumerated() {
            if i > 0 { text.append(NSAttributedString(string: "\n")) }
            text.append(NSAttributedString(string: "⇧\(i + 1) ", attributes: dim))
            var attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 16),
                .foregroundColor: NSColor.labelColor,
            ]
            if i == selected {
                attrs[.backgroundColor] = NSColor.selectedContentBackgroundColor
                attrs[.foregroundColor] = NSColor.alternateSelectedControlTextColor
            }
            text.append(NSAttributedString(string: word, attributes: attrs))
        }
        if !footer.isEmpty {
            if !page.isEmpty { text.append(NSAttributedString(string: "\n")) }
            text.append(NSAttributedString(string: footer, attributes: dim))
        }
        label.attributedStringValue = text
        label.sizeToFit()
        let size = NSSize(width: label.frame.width + 2 * padding,
                          height: label.frame.height + 2 * padding)

        present(size: size, caret: caret)
    }

    func showMarks(_ marks: [Punctuation], selected: Int, caret: NSRect, pick: @escaping (Int) -> Void) {
        label.isHidden = true
        if rows.map(\.mark) != marks {
            clearMarks()
            rows = marks.enumerated().map { index, mark in
                let row = PunctuationRow(mark: mark, index: index)
                row.target = self
                row.action = #selector(chooseMark(_:))
                panel.contentView?.addSubview(row)
                return row
            }
        }
        pickMark = pick
        let width = rows.map(\.requiredWidth).max() ?? 110
        let height = PunctuationRow.height
        for (i, row) in rows.enumerated() {
            row.frame = NSRect(x: 0, y: CGFloat(rows.count - 1 - i) * height,
                               width: width, height: height)
            row.state = i == selected ? .on : .off
            row.separator = i > 0 && i != selected && i != selected + 1
            row.needsDisplay = true
        }
        present(size: NSSize(width: width, height: CGFloat(rows.count) * height), caret: caret)
    }

    @objc private func chooseMark(_ sender: PunctuationRow) {
        pickMark?(sender.tag)
    }

    private func clearMarks() {
        pickMark = nil
        rows.forEach { $0.removeFromSuperview() }
        rows.removeAll()
    }

    private func present(size: NSSize, caret: NSRect) {
        // Below the caret; above it when that would leave the screen.
        let screen = NSScreen.screens.first { $0.frame.intersects(caret) } ?? NSScreen.main
        let bounds = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        var origin = NSPoint(x: caret.minX, y: caret.minY - size.height - 4)
        if origin.y < bounds.minY { origin.y = caret.maxY + 4 }
        origin.x = min(max(origin.x, bounds.minX), bounds.maxX - size.width)
        // Avoid redundant window redraws / re-ordering on every keystroke,
        // which can flash the visual-effect backdrop white.
        let newFrame = NSRect(origin: origin, size: size)
        if panel.frame != newFrame {
            panel.setFrame(newFrame, display: false)
        }
        if !panel.isVisible {
            panel.orderFrontRegardless()
        }
    }

    func hide() {
        panel.orderOut(nil)
        clearMarks()
    }
}

/// A non-activating button keeps keyboard focus in the document.
private final class PunctuationRow: NSButton {
    static let height: CGFloat = 28
    private static let nameFont = NSFont.systemFont(ofSize: 12)
    let mark: Punctuation
    let requiredWidth: CGFloat
    var separator = false

    init(mark: Punctuation, index: Int) {
        self.mark = mark
        let labelWidth = (mark.name as NSString).size(withAttributes: [.font: Self.nameFont]).width
        requiredWidth = max(112, 42 + ceil(labelWidth) + 10)
        super.init(frame: .zero)
        tag = index
        isBordered = false
        refusesFirstResponder = true
        setAccessibilityLabel("\(index + 1) \(mark.name)")
    }

    required init?(coder: NSCoder) { fatalError("Punctuation rows are created in code") }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let active = state == .on || isHighlighted
        if active {
            NSColor.selectedContentBackgroundColor.setFill()
            NSBezierPath(roundedRect: bounds.insetBy(dx: 1, dy: 2), xRadius: 12, yRadius: 12).fill()
        } else if separator {
            NSColor.labelColor.withAlphaComponent(0.12).setFill()
            NSRect(x: 7, y: isFlipped ? 0 : bounds.maxY - 0.5, width: bounds.width - 14, height: 0.5).fill()
        }
        func drawText(_ string: String, x: CGFloat, font: NSFont, color: NSColor) {
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font, .foregroundColor: active ? NSColor.alternateSelectedControlTextColor : color,
            ]
            let s = string as NSString
            let y = floor((bounds.height - s.size(withAttributes: attrs).height) / 2)
            s.draw(at: NSPoint(x: x, y: y), withAttributes: attrs)
        }
        let detail = NSColor.labelColor.withAlphaComponent(0.72)
        drawText(String(tag + 1), x: 5, font: .monospacedDigitSystemFont(ofSize: 9, weight: .regular),
                 color: detail)
        // Leave a gap before the description even for a two-character ellipsis.
        drawText(mark.text, x: 14, font: .systemFont(ofSize: mark.text.count > 1 ? 12 : 16), color: .labelColor)
        drawText(mark.name, x: 42, font: Self.nameFont, color: detail)
    }
}
