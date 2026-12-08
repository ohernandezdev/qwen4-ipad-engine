import SwiftUI

/// Phase 0 probe: what iPadOS gives a signed native app (memory, GPU), printed and shown on screen.
@main
struct Q4App: App {
    var body: some Scene { WindowGroup { ProbeView() } }
}

func rustString(_ p: UnsafeMutablePointer<CChar>?) -> String {
    guard let p else { return "" }
    defer { q4_free_string(p) }
    return String(cString: p)
}

struct ProbeView: View {
    @State private var lines: [String] = []

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(lines, id: \.self) { Text($0) }
            }
            .font(.system(.title3, design: .monospaced))
            .foregroundStyle(Color(red: 0.36, green: 1.0, blue: 0.0))
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(24)
        }
        .background(Color.black)
        .onAppear(perform: probe)
    }

    func probe() {
        let gb = { (b: UInt64) in String(format: "%.2f GB", Double(b) / 1e9) }
        let out = [
            "[probe] engine     \(rustString(q4_version()))",
            "[probe] gpu        \(rustString(q4_gpu_name()))",
            "[probe] ram        \(gb(ProcessInfo.processInfo.physicalMemory))",
            "[probe] available  \(gb(q4_available_memory())) (os_proc_available_memory, from Rust)",
        ]
        out.forEach { print($0) }
        lines = out
    }
}
