import AppKit
import CoreImage

// Draws 知音's application icon (高山流水: moonlit Song-style mountains, an
// S-shaped waterfall, and seven gold guqin strings for the river) and writes
// it in the format each platform wants, chosen by the output's extension:
//
//   .icns  macOS app icon: the art on Apple's macOS 11 icon grid (an 824 px
//          body with a shadow on a 1024 px canvas, so Finder and the
//          installer show it at the size of the system's icons), all ten
//          iconset sizes, packed by iconutil
//   .ico   Windows (PIME): the art edge to edge, frames 16 to 256 px
//   .png   Linux (IBus): the art edge to edge, 256 px
//
// The menu bar icon is a different thing: make_icon.swift draws that one.
// Nothing here is random at run time, and CoreImage runs on the CPU, so the
// same macOS gives the same pixels.
//
// Usage: swift make_app_icon.swift OUT.icns|OUT.ico|OUT.png ...

let S: CGFloat = 1024
let fullRect = CGRect(x: 0, y: 0, width: S, height: S)
let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
let ciContext = CIContext(options: [
    .workingColorSpace: colorSpace, .outputColorSpace: colorSpace, .useSoftwareRenderer: true,
])

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
    mutating func nextCGFloat() -> CGFloat { CGFloat(next() >> 11) / CGFloat(1 << 53) }
}

func makeContext(_ size: Int = 1024) -> CGContext {
    CGContext(
        data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
        space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
}

func rgba(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: colorSpace, components: [r / 255, g / 255, b / 255, a])!
}

// The macOS icon outline: a superellipse |x|^5 + |y|^5 = 1.
func squircle(_ rect: CGRect, exponent n: CGFloat = 5, steps: Int = 360) -> CGPath {
    let path = CGMutablePath()
    let p = 2 / n
    for i in 0..<steps {
        let t = CGFloat(i) / CGFloat(steps) * 2 * .pi
        let c = cos(t), s = sin(t)
        let pt = CGPoint(
            x: rect.midX + rect.width / 2 * (c >= 0 ? 1 : -1) * pow(abs(c), p),
            y: rect.midY + rect.height / 2 * (s >= 0 ? 1 : -1) * pow(abs(s), p))
        if i == 0 { path.move(to: pt) } else { path.addLine(to: pt) }
    }
    path.closeSubpath()
    return path
}

func blur(_ image: CGImage, _ radius: Double) -> CGImage {
    let f = CIFilter(name: "CIGaussianBlur")!
    f.setValue(CIImage(cgImage: image), forKey: kCIInputImageKey)
    f.setValue(radius, forKey: kCIInputRadiusKey)
    return ciContext.createCGImage(f.outputImage!.cropped(to: fullRect), from: fullRect)!
}

func linear(_ ctx: CGContext, _ colors: [CGColor], _ locs: [CGFloat], _ a: CGPoint, _ b: CGPoint) {
    let g = CGGradient(colorsSpace: colorSpace, colors: colors as CFArray, locations: locs)!
    ctx.drawLinearGradient(g, start: a, end: b, options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
}

func radial(_ ctx: CGContext, _ colors: [CGColor], _ locs: [CGFloat], _ c: CGPoint, _ r: CGFloat, from: CGPoint? = nil) {
    let g = CGGradient(colorsSpace: colorSpace, colors: colors as CFArray, locations: locs)!
    ctx.drawRadialGradient(g, startCenter: from ?? c, startRadius: 0, endCenter: c, endRadius: r, options: [.drawsAfterEndLocation])
}

func screen(_ ctx: CGContext, _ images: CGImage...) {
    ctx.saveGState()
    ctx.setBlendMode(.screen)
    for img in images { ctx.draw(img, in: fullRect) }
    ctx.restoreGState()
}

// A smooth curve through the points (quadratic segments between midpoints).
func addSmooth(_ path: CGMutablePath, _ pts: [CGPoint], move: Bool) {
    if move { path.move(to: pts[0]) } else { path.addLine(to: pts[0]) }
    if pts.count == 2 { path.addLine(to: pts[1]); return }
    for i in 1..<(pts.count - 1) {
        path.addQuadCurve(
            to: CGPoint(x: (pts[i].x + pts[i + 1].x) / 2, y: (pts[i].y + pts[i + 1].y) / 2), control: pts[i])
    }
    path.addLine(to: pts.last!)
}

struct Mountain {
    let full: CGPath, lit: CGPath, shade: CGPath, rim: CGPath
}

// A mountain from its left slope (base to summit), right slope (summit to
// base) and the crease between its moonlit and shaded faces (summit down).
func mountain(left: [CGPoint], right: [CGPoint], crease: [CGPoint], base: CGFloat, rim: [CGPoint]? = nil) -> Mountain {
    let full = CGMutablePath()
    addSmooth(full, left, move: true)
    addSmooth(full, right, move: false)
    full.addLine(to: CGPoint(x: right.last!.x, y: base))
    full.addLine(to: CGPoint(x: left[0].x, y: base))
    full.closeSubpath()

    let lit = CGMutablePath()
    addSmooth(lit, left, move: true)
    addSmooth(lit, crease, move: false)
    lit.addLine(to: CGPoint(x: crease.last!.x, y: base))
    lit.addLine(to: CGPoint(x: left[0].x, y: base))
    lit.closeSubpath()

    let shade = CGMutablePath()
    addSmooth(shade, right, move: true)
    shade.addLine(to: CGPoint(x: right.last!.x, y: base))
    shade.addLine(to: CGPoint(x: crease.last!.x, y: base))
    addSmooth(shade, Array(crease.reversed()), move: false)
    shade.closeSubpath()

    let rimPath = CGMutablePath()
    addSmooth(rimPath, rim ?? left, move: true)
    return Mountain(full: full, lit: lit, shade: shade, rim: rimPath)
}

// Moonlight along the ridge that faces the moon, inside the silhouette,
// fading with distance from the moon.
func moonlitRim(_ ctx: CGContext, _ m: Mountain, moon: CGPoint, color c: (CGFloat, CGFloat, CGFloat), intensity: CGFloat, reach: CGFloat) {
    let wide = makeContext()
    wide.addPath(m.rim)
    wide.setLineCap(.round); wide.setLineJoin(.round); wide.setLineWidth(20)
    wide.setStrokeColor(rgba(c.0, c.1, c.2, intensity * 0.44))
    wide.strokePath()
    let crisp = makeContext()
    crisp.addPath(m.rim)
    crisp.setLineCap(.round); crisp.setLineJoin(.round); crisp.setLineWidth(4.2)
    crisp.setStrokeColor(rgba(min(255, c.0 + 28), min(255, c.1 + 22), min(255, c.2 + 18), intensity * 0.82))
    crisp.strokePath()
    let both = makeContext()
    both.draw(blur(wide.makeImage()!, 9), in: fullRect)
    both.draw(blur(crisp.makeImage()!, 1.5), in: fullRect)

    let falloff = makeContext()
    radial(falloff, [rgba(255, 255, 255, 1), rgba(255, 255, 255, 0.72), rgba(255, 255, 255, 0.04)], [0, 0.56, 1], moon, reach)
    let masked = makeContext()
    masked.clip(to: fullRect, mask: falloff.makeImage()!)
    masked.draw(both.makeImage()!, in: fullRect)

    ctx.saveGState()
    ctx.addPath(m.full)
    ctx.clip()
    screen(ctx, masked.makeImage()!)
    ctx.restoreGState()
}

func paint(
    _ ctx: CGContext, _ m: Mountain,
    lit: ([CGColor], [CGFloat], CGPoint, CGPoint), shade: ([CGColor], [CGFloat], CGPoint, CGPoint),
    moon: CGPoint, rim: (CGFloat, CGFloat, CGFloat), intensity: CGFloat, reach: CGFloat
) {
    for (face, g) in [(m.lit, lit), (m.shade, shade)] {
        ctx.saveGState()
        ctx.addPath(face)
        ctx.clip()
        linear(ctx, g.0, g.1, g.2, g.3)
        ctx.restoreGState()
    }
    moonlitRim(ctx, m, moon: moon, color: rim, intensity: intensity, reach: reach)
}

// A soft bank of mist made of blurred ellipses.
func mist(_ ctx: CGContext, center: CGPoint, rx: CGFloat, ry: CGFloat, color c: (CGFloat, CGFloat, CGFloat), alpha: CGFloat, seed: UInt64) {
    var rng = SplitMix64(state: seed)
    let m = makeContext()
    for i in 0..<8 {
        let frac = CGFloat(i) / 7 - 0.5
        let ox = center.x + frac * rx * 0.95 + (rng.nextCGFloat() - 0.5) * rx * 0.25
        let oy = center.y + (rng.nextCGFloat() - 0.5) * ry * 0.45
        let w = rx * (0.48 + rng.nextCGFloat() * 0.42)
        let h = ry * (0.42 + rng.nextCGFloat() * 0.36)
        m.addPath(CGPath(ellipseIn: CGRect(x: ox - w, y: oy - h, width: w * 2, height: h * 2), transform: nil))
        m.setFillColor(rgba(c.0, c.1, c.2, alpha * 0.30))
        m.fillPath()
    }
    ctx.draw(blur(m.makeImage()!, 26), in: fullRect)
}

func skyAndMoon(_ ctx: CGContext, moon: CGPoint, radius: CGFloat, warmth w: CGFloat) {
    linear(ctx, [rgba(6, 11, 25), rgba(11, 23, 48), rgba(17 + w * 8, 37, 68), rgba(7, 14, 26)],
           [0, 0.38, 0.74, 1], CGPoint(x: 512, y: 1024), CGPoint(x: 512, y: 0))

    var rng = SplitMix64(state: 0x202677E5)
    for _ in 0..<16 {
        let x = 95 + rng.nextCGFloat() * 834, y = 700 + rng.nextCGFloat() * 240
        if hypot(x - moon.x, y - moon.y) > radius * 2.4 {
            let r = 1 + rng.nextCGFloat(), a = 0.10 + rng.nextCGFloat() * 0.18
            ctx.setFillColor(rgba(235, 245, 255, a))
            ctx.fillEllipse(in: CGRect(x: x - r, y: y - r, width: r * 2, height: r * 2))
        }
    }

    ctx.saveGState()
    ctx.setBlendMode(.screen)
    radial(ctx, [rgba(72 + w * 60, 146 + w * 20, 192 - w * 40, 0.22), rgba(28, 64, 108, 0.08), rgba(0, 0, 0, 0)], [0, 0.55, 1], moon, 540)
    radial(ctx, [rgba(248, 236 - w * 10, 198 - w * 25, 0.34), rgba(156 + w * 60, 214 - w * 20, 224 - w * 70, 0.12), rgba(0, 0, 0, 0)], [0, 0.48, 1], moon, 280)
    radial(ctx, [rgba(255, 249, 230, 0.62), rgba(252, 236, 192, 0.22), rgba(0, 0, 0, 0)], [0, 0.55, 1], moon, radius * 1.85)
    ctx.restoreGState()

    let disc = makeContext()
    disc.addPath(CGPath(ellipseIn: CGRect(x: moon.x - radius, y: moon.y - radius, width: radius * 2, height: radius * 2), transform: nil))
    disc.clip()
    radial(disc, [rgba(255, 254, 248), rgba(253, 245, 222 - w * 14), rgba(238, 224 - w * 12, 192 - w * 22)], [0, 0.68, 1],
           moon, radius, from: CGPoint(x: moon.x - radius * 0.22, y: moon.y + radius * 0.22))
    ctx.draw(blur(disc.makeImage()!, 1.1), in: fullRect)
}

func riverFloor(_ ctx: CGContext) {
    let shape = CGMutablePath()
    shape.move(to: .zero)
    shape.addLine(to: CGPoint(x: 0, y: 254))
    shape.addCurve(to: CGPoint(x: S, y: 250), control1: CGPoint(x: 340, y: 270), control2: CGPoint(x: 690, y: 242))
    shape.addLine(to: CGPoint(x: S, y: 0))
    shape.closeSubpath()
    let layer = makeContext()
    layer.addPath(shape)
    layer.clip()
    linear(layer, [rgba(9, 22, 38, 0.98), rgba(6, 14, 26), rgba(4, 9, 17)], [0, 0.45, 1], CGPoint(x: 512, y: 266), CGPoint(x: 512, y: 0))
    ctx.draw(blur(layer.makeImage()!, 7), in: fullRect)
}

// The waterfall between two edges (top to bottom), glowing, with strands,
// fading in at the top and out into the river at the bottom.
func waterfall(left: [CGPoint], right: [CGPoint], plunge: CGPoint, fadeTop: CGFloat, fadeBottom: CGFloat, warmth: CGFloat) -> CGImage {
    let body = CGMutablePath()
    addSmooth(body, left, move: true)
    addSmooth(body, Array(right.reversed()), move: false)
    body.closeSubpath()

    let raw = makeContext()
    let glow = makeContext()
    glow.addPath(body)
    glow.setFillColor(rgba(72, 232, 218, 0.90))
    glow.fillPath()
    raw.draw(blur(glow.makeImage()!, 22), in: fullRect)
    raw.draw(blur(glow.makeImage()!, 7.5), in: fullRect)

    let top = max(left[0].y, right[0].y), bottom = min(left.last!.y, right.last!.y)
    raw.saveGState()
    raw.addPath(body)
    raw.clip()
    linear(raw, [rgba(214, 246, 252, 0.92), rgba(255, 255, 255, 0.98), rgba(154, 246, 236, 0.96),
                 rgba(86 + warmth * 150, 226 - warmth * 24, 214 - warmth * 90, 0.92)],
           [0, 0.24, 0.64, 1], CGPoint(x: plunge.x, y: top), CGPoint(x: plunge.x, y: bottom))
    for (i, f) in [0.16, 0.32, 0.49, 0.67, 0.84].enumerated() {
        let pts = zip(left, right).map { CGPoint(x: $0.x + ($1.x - $0.x) * f, y: $0.y + ($1.y - $0.y) * f) }
        let strand = CGMutablePath()
        addSmooth(strand, pts, move: true)
        raw.addPath(strand)
        raw.setLineWidth(i == 2 ? 3.4 : 2.2)
        raw.setStrokeColor(rgba(255, 255, 255, i == 2 ? 0.82 : 0.60))
        raw.strokePath()
    }
    raw.restoreGState()

    let fade = makeContext()
    let f0 = max(0.12, min(0.85, (top - fadeTop) / max(1, top - fadeBottom)))
    linear(fade, [rgba(255, 255, 255, 0), rgba(255, 255, 255, 1), rgba(255, 255, 255, 1), rgba(255, 255, 255, 0.60),
                  rgba(255, 255, 255, 0.22), rgba(255, 255, 255, 0.04), rgba(255, 255, 255, 0)],
           [0, 0.045, f0, f0 + (1 - f0) * 0.30, f0 + (1 - f0) * 0.60, f0 + (1 - f0) * 0.85, 1],
           CGPoint(x: 512, y: top), CGPoint(x: 512, y: fadeBottom))
    let out = makeContext()
    out.clip(to: fullRect, mask: fade.makeImage()!)
    out.draw(raw.makeImage()!, in: fullRect)
    return out.makeImage()!
}

// Where the waterfall meets the river: glow, ripples and mist that go from
// cool jade at the centre to warm ivory-gold, and the seven gold strings.
func plungeAndStrings(_ ctx: CGContext, plunge p: CGPoint) {
    ctx.saveGState()
    ctx.setBlendMode(.screen)
    radial(ctx, [rgba(206, 248, 240, 0.46), rgba(246, 226, 160, 0.26), rgba(196, 150, 70, 0.08), rgba(0, 0, 0, 0)],
           [0, 0.36, 0.70, 1], CGPoint(x: p.x, y: p.y - 12), 320)
    for (rx, ry, alpha, width, warm) in [(80.0, 12.0, 0.50, 2.3, 0.10), (136, 19, 0.36, 1.9, 0.45), (204, 27, 0.22, 1.5, 0.80), (282, 35, 0.12, 1.2, 1.00)] as [(CGFloat, CGFloat, CGFloat, CGFloat, CGFloat)] {
        let cy = p.y - 12 - ry * 0.35
        ctx.addPath(CGPath(ellipseIn: CGRect(x: p.x - rx, y: cy - ry, width: rx * 2, height: ry * 2), transform: nil))
        ctx.setLineWidth(width)
        ctx.setStrokeColor(rgba(192 + 60 * warm, 248 - 24 * warm, 238 - 86 * warm, alpha))
        ctx.strokePath()
    }
    ctx.restoreGState()

    // Closer strings (lower) are farther apart, thicker and more golden.
    let glow = makeContext(), core = makeContext()
    for (i, y0) in ([236, 215, 191, 164, 132, 96, 56] as [CGFloat]).enumerated() {
        let depth = CGFloat(i) / 6
        let curve = CGMutablePath()
        for s in 0...256 {
            let u = CGFloat(s) / 256, x = u * S
            let dx = (x - p.x) / 260
            let y = y0 + (8.5 + depth * 8) * sin((u * (1.05 + depth * 0.32) * 2 + 0.15) * .pi + CGFloat(i) * 0.38)
                - exp(-dx * dx) * (5 + (1 - depth) * 7)
            if s == 0 { curve.move(to: CGPoint(x: x, y: y)) } else { curve.addLine(to: CGPoint(x: x, y: y)) }
        }
        let gold = min(1, 0.34 + depth * 0.76)
        let r = 150 * (1 - gold) + 250 * gold, g = 238 * (1 - gold) + 204 * gold, b = 224 * (1 - gold) + 108 * gold
        let width = 1.9 + depth * 2.1
        glow.addPath(curve)
        glow.setLineWidth(width * 3.4)
        glow.setStrokeColor(rgba(r, g, b, 0.48 + depth * 0.16))
        glow.strokePath()
        core.addPath(curve)
        core.setLineWidth(width)
        core.setStrokeColor(rgba(min(255, r + 30), min(255, g + 26), min(255, b + 30), 0.72 + depth * 0.24))
        core.strokePath()
    }
    screen(ctx, blur(glow.makeImage()!, 10), core.makeImage()!)

    func puffs(_ list: [(CGFloat, CGFloat, CGFloat, CGFloat, CGFloat)], _ c: (CGFloat, CGFloat, CGFloat), _ radius: Double) -> CGImage {
        let m = makeContext()
        for (dx, dy, rx, ry, a) in list {
            m.addPath(CGPath(ellipseIn: CGRect(x: p.x + dx - rx, y: p.y + dy - ry, width: rx * 2, height: ry * 2), transform: nil))
            m.setFillColor(rgba(c.0, c.1, c.2, a))
            m.fillPath()
        }
        return blur(m.makeImage()!, radius)
    }
    screen(ctx,
           puffs([(-62, 2, 92, 30, 0.44), (64, 4, 94, 30, 0.44), (-34, -8, 140, 22, 0.34), (36, -8, 140, 22, 0.34)], (250, 234, 192), 24),
           puffs([(0, 12, 84, 38, 0.66), (0, 36, 62, 34, 0.50)], (224, 252, 248), 20))
}

func glassRim(_ ctx: CGContext, _ outline: CGPath) {
    let line = makeContext()
    line.addPath(outline)
    line.setLineWidth(3.4)
    line.setStrokeColor(rgba(255, 255, 255))
    line.strokePath()
    let shade = makeContext()
    linear(shade, [rgba(255, 255, 255, 0.25), rgba(255, 255, 255, 0.0625), rgba(0, 0, 0, 0.19), rgba(0, 0, 0, 0.38)],
           [0, 0.35, 0.75, 1], CGPoint(x: 512, y: 1024), CGPoint(x: 512, y: 0))
    let rim = makeContext()
    rim.clip(to: fullRect, mask: line.makeImage()!)
    rim.draw(shade.makeImage()!, in: fullRect)
    ctx.saveGState()
    ctx.addPath(outline)
    ctx.clip()
    ctx.draw(rim.makeImage()!, in: fullRect)
    ctx.restoreGState()
}

// The art, edge to edge in the squircle, 1024 px.
func drawArt() -> CGImage {
    let ctx = makeContext()
    let outline = squircle(fullRect)
    ctx.saveGState()
    ctx.addPath(outline)
    ctx.clip()

    let moon = CGPoint(x: 238, y: 802)
    skyAndMoon(ctx, moon: moon, radius: 76, warmth: 0.48)

    // Far peak (泰山), behind the gorge.
    paint(ctx, mountain(
        left: [CGPoint(x: 300, y: 470), CGPoint(x: 396, y: 625), CGPoint(x: 452, y: 668), CGPoint(x: 522, y: 786),
               CGPoint(x: 572, y: 842), CGPoint(x: 632, y: 870), CGPoint(x: 686, y: 864)],
        right: [CGPoint(x: 686, y: 864), CGPoint(x: 740, y: 824), CGPoint(x: 792, y: 744), CGPoint(x: 854, y: 718),
                CGPoint(x: 930, y: 612), CGPoint(x: 1066, y: 446)],
        crease: [CGPoint(x: 660, y: 868), CGPoint(x: 644, y: 760), CGPoint(x: 664, y: 640), CGPoint(x: 694, y: 520),
                 CGPoint(x: 730, y: 400), CGPoint(x: 770, y: 220)],
        base: 200),
        lit: ([rgba(138, 212, 234), rgba(62, 126, 168), rgba(22, 48, 84), rgba(12, 26, 50)], [0, 0.40, 0.72, 1], CGPoint(x: 540, y: 870), CGPoint(x: 540, y: 300)),
        shade: ([rgba(32, 64, 106), rgba(14, 30, 58), rgba(8, 17, 34)], [0, 0.55, 1], CGPoint(x: 800, y: 870), CGPoint(x: 800, y: 400)),
        moon: moon, rim: (222, 246, 255), intensity: 0.92, reach: 720)
    mist(ctx, center: CGPoint(x: 595, y: 662), rx: 245, ry: 56, color: (206, 242, 248), alpha: 0.72, seed: 0x8401)

    let fall = waterfall(
        left: [CGPoint(x: 575, y: 614), CGPoint(x: 536, y: 584), CGPoint(x: 468, y: 516), CGPoint(x: 448, y: 440),
               CGPoint(x: 468, y: 346), CGPoint(x: 482, y: 224)],
        right: [CGPoint(x: 580, y: 613), CGPoint(x: 578, y: 578), CGPoint(x: 524, y: 502), CGPoint(x: 518, y: 428),
                CGPoint(x: 564, y: 338), CGPoint(x: 618, y: 224)],
        plunge: CGPoint(x: 548, y: 242), fadeTop: 356, fadeBottom: 224, warmth: 0.34)

    // Left bluff; the waterfall starts in the notch between it and the right ridge.
    paint(ctx, mountain(
        left: [CGPoint(x: -60, y: 300), CGPoint(x: 88, y: 455), CGPoint(x: 196, y: 535), CGPoint(x: 306, y: 628), CGPoint(x: 382, y: 662)],
        right: [CGPoint(x: 382, y: 662), CGPoint(x: 458, y: 646), CGPoint(x: 590, y: 612), CGPoint(x: 534, y: 584),
                CGPoint(x: 464, y: 512), CGPoint(x: 430, y: 420), CGPoint(x: 420, y: 220)],
        crease: [CGPoint(x: 382, y: 662), CGPoint(x: 364, y: 535), CGPoint(x: 380, y: 400), CGPoint(x: 372, y: 220)],
        base: 200,
        rim: [CGPoint(x: -20, y: 342), CGPoint(x: 88, y: 455), CGPoint(x: 196, y: 535), CGPoint(x: 306, y: 628),
              CGPoint(x: 382, y: 662), CGPoint(x: 458, y: 646), CGPoint(x: 586, y: 613)]),
        lit: ([rgba(82, 152, 194), rgba(32, 70, 112), rgba(12, 26, 50)], [0, 0.5, 1], CGPoint(x: 260, y: 664), CGPoint(x: 260, y: 330)),
        shade: ([rgba(22, 46, 82), rgba(10, 22, 42)], [0, 1], CGPoint(x: 470, y: 664), CGPoint(x: 470, y: 380)),
        moon: moon, rim: (206, 242, 252), intensity: 0.84, reach: 560)

    // Right ridge, which the waterfall winds around.
    paint(ctx, mountain(
        left: [CGPoint(x: 618, y: 205), CGPoint(x: 564, y: 338), CGPoint(x: 520, y: 428), CGPoint(x: 526, y: 504),
               CGPoint(x: 580, y: 578), CGPoint(x: 564, y: 614), CGPoint(x: 676, y: 634), CGPoint(x: 786, y: 646)],
        right: [CGPoint(x: 786, y: 646), CGPoint(x: 866, y: 614), CGPoint(x: 954, y: 528), CGPoint(x: 1066, y: 410)],
        crease: [CGPoint(x: 786, y: 646), CGPoint(x: 776, y: 584), CGPoint(x: 790, y: 508), CGPoint(x: 826, y: 420),
                 CGPoint(x: 872, y: 330), CGPoint(x: 930, y: 205)],
        base: 200,
        rim: [CGPoint(x: 568, y: 614), CGPoint(x: 676, y: 634), CGPoint(x: 786, y: 646)]),
        lit: ([rgba(52, 108, 152), rgba(20, 46, 80), rgba(7, 15, 30)], [0, 0.52, 1], CGPoint(x: 660, y: 648), CGPoint(x: 660, y: 220)),
        shade: ([rgba(22, 42, 74), rgba(12, 24, 46), rgba(5, 11, 22)], [0, 0.45, 1], CGPoint(x: 860, y: 648), CGPoint(x: 940, y: 220)),
        moon: moon, rim: (184, 238, 248), intensity: 0.74, reach: 780)

    // Foreground bluff at the lower left.
    paint(ctx, mountain(
        left: [CGPoint(x: -60, y: 250), CGPoint(x: 76, y: 392), CGPoint(x: 174, y: 458), CGPoint(x: 262, y: 486)],
        right: [CGPoint(x: 262, y: 486), CGPoint(x: 342, y: 468), CGPoint(x: 446, y: 436), CGPoint(x: 468, y: 344), CGPoint(x: 480, y: 205)],
        crease: [CGPoint(x: 262, y: 486), CGPoint(x: 248, y: 365), CGPoint(x: 268, y: 205)],
        base: 200,
        rim: [CGPoint(x: -20, y: 294), CGPoint(x: 76, y: 392), CGPoint(x: 174, y: 458), CGPoint(x: 262, y: 486),
              CGPoint(x: 342, y: 468), CGPoint(x: 444, y: 436)]),
        lit: ([rgba(46, 94, 136), rgba(16, 36, 66), rgba(6, 13, 25)], [0, 0.5, 1], CGPoint(x: 160, y: 488), CGPoint(x: 160, y: 220)),
        shade: ([rgba(14, 28, 54), rgba(5, 11, 22)], [0, 1], CGPoint(x: 370, y: 488), CGPoint(x: 370, y: 220)),
        moon: moon, rim: (192, 238, 250), intensity: 0.76, reach: 560)

    riverFloor(ctx)
    screen(ctx, fall)
    mist(ctx, center: CGPoint(x: 576, y: 608), rx: 92, ry: 28, color: (212, 248, 252), alpha: 0.58, seed: 0x8404)
    mist(ctx, center: CGPoint(x: 505, y: 506), rx: 175, ry: 42, color: (204, 244, 248), alpha: 0.48, seed: 0x8407)
    plungeAndStrings(ctx, plunge: CGPoint(x: 548, y: 242))

    ctx.restoreGState()
    glassRim(ctx, outline)
    return ctx.makeImage()!
}

// The art as an 824 px body on Apple's 1024 px macOS icon grid.
func onMacGrid(_ art: CGImage) -> CGImage {
    let ctx = makeContext()
    let body = CGRect(x: 100, y: 100, width: 824, height: 824)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -10), blur: 22, color: rgba(0, 0, 0, 0.30))
    ctx.addPath(squircle(body.insetBy(dx: 1, dy: 1)))
    ctx.setFillColor(rgba(8, 14, 28))
    ctx.fillPath()
    ctx.restoreGState()
    ctx.interpolationQuality = .high
    ctx.draw(art, in: body)
    return ctx.makeImage()!
}

// Halves while it can, then one last resize: sharper than one big step.
func resized(_ image: CGImage, _ size: Int) -> CGImage {
    func scale(_ img: CGImage, _ n: Int) -> CGImage {
        let ctx = makeContext(n)
        ctx.interpolationQuality = .high
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: n, height: n))
        return ctx.makeImage()!
    }
    var img = image
    while img.width / 2 >= size { img = scale(img, img.width / 2) }
    return img.width == size ? img : scale(img, size)
}

func png(_ image: CGImage) -> Data {
    NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])!
}

func writeICNS(_ art: CGImage, to url: URL) throws {
    let grid = onMacGrid(art)
    let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("zhiyin-\(UUID().uuidString)")
    let iconset = tmp.appendingPathComponent("AppIcon.iconset")
    try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmp) }
    for pt in [16, 32, 128, 256, 512] {
        try png(resized(grid, pt)).write(to: iconset.appendingPathComponent("icon_\(pt)x\(pt).png"))
        try png(resized(grid, pt * 2)).write(to: iconset.appendingPathComponent("icon_\(pt)x\(pt)@2x.png"))
    }
    let iconutil = Process()
    iconutil.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
    iconutil.arguments = ["-c", "icns", iconset.path, "-o", url.path]
    try iconutil.run()
    iconutil.waitUntilExit()
    guard iconutil.terminationStatus == 0 else { throw CocoaError(.fileWriteUnknown) }
}

// An .ico whose frames are PNGs (Windows Vista and later read those).
func writeICO(_ art: CGImage, to url: URL) throws {
    let frames = [16, 24, 32, 48, 64, 128, 256].map { ($0, png(resized(art, $0))) }
    var out = Data()
    func le16(_ v: Int) { out.append(contentsOf: [UInt8(v & 0xff), UInt8(v >> 8 & 0xff)]) }
    func le32(_ v: Int) { le16(v & 0xffff); le16(v >> 16 & 0xffff) }
    le16(0); le16(1); le16(frames.count)
    var offset = 6 + 16 * frames.count
    for (size, data) in frames {
        out.append(UInt8(size == 256 ? 0 : size)); out.append(UInt8(size == 256 ? 0 : size))
        out.append(0); out.append(0)
        le16(1); le16(32); le32(data.count); le32(offset)
        offset += data.count
    }
    for (_, data) in frames { out.append(data) }
    try out.write(to: url)
}

let outputs = CommandLine.arguments.dropFirst()
guard !outputs.isEmpty else {
    FileHandle.standardError.write("usage: swift make_app_icon.swift OUT.icns|OUT.ico|OUT.png ...\n".data(using: .utf8)!)
    exit(2)
}
let art = drawArt()
for path in outputs {
    let url = URL(fileURLWithPath: path)
    switch url.pathExtension.lowercased() {
    case "icns": try writeICNS(art, to: url)
    case "ico": try writeICO(art, to: url)
    case "png": try png(resized(art, 256)).write(to: url)
    default:
        FileHandle.standardError.write("make_app_icon.swift: \(path): want .icns, .ico or .png\n".data(using: .utf8)!)
        exit(2)
    }
}
