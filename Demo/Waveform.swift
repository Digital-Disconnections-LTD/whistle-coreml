import SwiftUI

struct Waveform: View {
    let level: Float
    let active: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30, paused: !active || reduceMotion)) { context in
            let t = active && !reduceMotion ? context.date.timeIntervalSinceReferenceDate * 3 : 0
            Canvas { canvas, size in
                let middle = size.height / 2
                let gradient = GraphicsContext.Shading.linearGradient(
                    Gradient(colors: [.coral, .init(red: 0.87, green: 0.71, blue: 0.86), .sky]),
                    startPoint: .zero, endPoint: .init(x: size.width, y: 0))
                for line in 0..<26 {
                    let f = Double(line) / 25.0
                    var path = Path()
                    for i in 0...220 {
                        let p = Double(i) / 220
                        let x = p * size.width
                        let envelope = pow(sin(.pi * p), 2)
                        let phase = p * 11.0 + t + f * 3.0 - 0.65
                        let height = 0.52 + 0.32 * sin(p * 9 - t * 0.5 - 0.3)
                        let a = (sin(phase) * height + 0.25 * cos(p * 22 - f * 2 + t))
                        let scale = active ? 0.4 + 0.8 * Double(level) : 0.86
                        let y = middle + middle * envelope * scale * (a + f - 0.5)
                        if i == 0 { path.move(to: .init(x: x, y: y)) }
                        else { path.addLine(to: .init(x: x, y: y)) }
                    }
                    canvas.opacity = 0.28 + 0.58 * pow(f, 4)
                    canvas.stroke(path, with: gradient, lineWidth: line == 25 ? 1.8 : 0.95)
                }
            }
        }
        .accessibilityHidden(true)
    }
}

extension Color {
    static let coral = Color(red: 1, green: 0.55, blue: 0.55)
    static let sky = Color(red: 0.58, green: 0.83, blue: 1)
    static let ink = Color(red: 0.039, green: 0.067, blue: 0.116)
}
