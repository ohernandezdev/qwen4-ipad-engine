import SwiftUI
import UniformTypeIdentifiers

/// Native shell for the Rust engine. Phase 1: run the greedy decode bench against the model files
/// that already sit in a-Shell's Documents/qbench folder (read in place through a security-scoped
/// bookmark, no copy). Launch argument `--bench` starts the bench automatically.
@main
struct Q4App: App {
    var body: some Scene { WindowGroup { ConsoleView() } }
}

func rustString(_ p: UnsafeMutablePointer<CChar>?) -> String {
    guard let p else { return "" }
    defer { q4_free_string(p) }
    return String(cString: p)
}

/// The 69-token prompt of the phase-2/3 benches (tools/bench_decode.sh).
let benchPrompt: [UInt32] = [760, 21580, 1253, 369, 264, 1500, 314, 20071, 17943, 5995, 539, 7905, 13, 561, 220, 17, 15, 17, 19,
    1558, 5533, 279, 380, 19, 15911, 11, 864, 682, 264, 220, 16, 15, 22728, 21966, 321, 220, 16, 17, 15, 18295, 2600, 314, 41275,
    4779, 32288, 13, 27119, 264, 220, 18, 20, 6873, 5555, 20340, 8404, 17830, 15089, 1558, 383, 424, 7225, 16350, 279, 11312, 494,
    7960, 5638, 11, 1521]

nonisolated(unsafe) var logSink: ((String) -> Void)?

let rustLog: @convention(c) (UnsafePointer<CChar>?) -> Void = { p in
    guard let p else { return }
    let s = String(cString: p)
    print("[engine] \(s)")
    logSink?(s)
}

@MainActor
final class Console: ObservableObject {
    @Published var lines: [String] = []
    @Published var running = false
    private let bookmarkKey = "modelFolderBookmark"

    func add(_ s: String) { lines.append(s) }

    var folder: URL? {
        guard let data = UserDefaults.standard.data(forKey: bookmarkKey) else { return nil }
        var stale = false
        return try? URL(resolvingBookmarkData: data, options: [], relativeTo: nil, bookmarkDataIsStale: &stale)
    }

    func save(folder url: URL) {
        let ok = url.startAccessingSecurityScopedResource()
        defer { if ok { url.stopAccessingSecurityScopedResource() } }
        if let data = try? url.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil) {
            UserDefaults.standard.set(data, forKey: bookmarkKey)
            add("[app] model folder saved: \(url.lastPathComponent)")
        } else {
            add("[app] could not save a bookmark for \(url.path)")
        }
    }

    func runBench(nPredict: UInt32 = 64, cacheMB: Int64 = 2900) {
        guard !running, let dir = folder else { add("[app] pick the a-Shell qbench folder first"); return }
        running = true
        let mainPath = dir.appendingPathComponent("main.gguf").path
        let engramPath = dir.appendingPathComponent("engram.gguf").path
        add("[app] bench: \(benchPrompt.count) prompt tokens, \(nPredict) new, cache \(cacheMB) MB")
        logSink = { s in Task { @MainActor in self.add(s) } }
        Thread.detachNewThread {
            let ok = dir.startAccessingSecurityScopedResource()
            let json = benchPrompt.withUnsafeBufferPointer { ids in
                rustString(q4_bench(mainPath, engramPath, ids.baseAddress, ids.count, nPredict, cacheMB, 700, rustLog))
            }
            if ok { dir.stopAccessingSecurityScopedResource() }
            print("[bench-json] \(json)")
            Task { @MainActor in
                self.add(json.count > 400 ? String(json.prefix(400)) + "…" : json)
                self.running = false
            }
        }
    }
}

struct ConsoleView: View {
    @StateObject private var c = Console()
    @State private var picking = false
    private let green = Color(red: 0.36, green: 1.0, blue: 0.0)

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 16) {
                Button("Model folder") { picking = true }
                Button("Run bench") { c.runBench() }.disabled(c.running)
            }
            .buttonStyle(.bordered).tint(green)
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(c.lines.enumerated()), id: \.offset) { i, line in Text(line).id(i) }
                    }
                    .font(.system(.body, design: .monospaced))
                    .foregroundStyle(green)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .onChange(of: c.lines.count) { _, n in proxy.scrollTo(n - 1, anchor: .bottom) }
            }
        }
        .padding(24)
        .background(Color.black)
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result { c.save(folder: url); c.runBench() }
        }
        .onAppear {
            c.add("[probe] engine     \(rustString(q4_version()))")
            c.add("[probe] gpu        \(rustString(q4_gpu_name()))")
            c.add(String(format: "[probe] available  %.2f GB", Double(q4_available_memory()) / 1e9))
            c.lines.forEach { print($0) }
            if ProcessInfo.processInfo.arguments.contains("--bench") {
                if c.folder == nil { picking = true } else { c.runBench() }
            }
        }
    }
}
