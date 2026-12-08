import AVFoundation
import SwiftUI

/// Turbina: native shell for the Rust engine. The model files live in the app's Documents folder.
/// Launch arguments: `--bench` runs the greedy decode bench (JSON to stdout); `--demo` runs the
/// scripted on-device chat; `--record` also records the screen to Documents/demo.mp4.
@main
struct Q4App: App {
    var body: some Scene { WindowGroup { RootView() } }
}

func rustString(_ p: UnsafeMutablePointer<CChar>?) -> String {
    guard let p else { return "" }
    defer { q4_free_string(p) }
    return String(cString: p)
}

let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
let args = ProcessInfo.processInfo.arguments
/// `--model <file.gguf>` picks a single-file dense model in Documents (e.g. Qwen3.5); default is Qwen4-35B (main + engram).
let modelArg: String? = args.firstIndex(of: "--model").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
let mainPath = documents.appendingPathComponent(modelArg ?? "main.gguf").path
let engramPath = modelArg.map { documents.appendingPathComponent($0).path } ?? documents.appendingPathComponent("engram.gguf").path
let benchCacheMB: Int64 = modelArg == nil ? 2900 : 0  // dense models keep every weight resident: no expert cache

// MARK: - spec (colors, texts)

enum Ink {
    static let green = Color(red: 0x5C / 255, green: 1.0, blue: 0x00 / 255)   // #5CFF00 banner, ok marks
    static let cyan = Color(red: 0, green: 1, blue: 1)                         // #00FFFF prompts
    static let white = Color(red: 0xEE / 255, green: 0xEE / 255, blue: 0xEE / 255) // #EEEEEE answers
    static let yellow = Color(red: 1, green: 0xD7 / 255, blue: 0)              // #FFD700 speed line
    static let gray = Color(red: 0x8A / 255, green: 0x8A / 255, blue: 0x8A / 255)  // #8A8A8A details
}

let banner = [
    "  _____ _   _ ____  ____ ___ _   _    _",
    " |_   _| | | |  _ \\| __ )_ _| \\ | |  / \\",
    "   | | | | | | |_) |  _ \\| ||  \\| | / _ \\",
    "   | | | |_| |  _ <| |_) | || |\\  |/ ___ \\",
    "   |_|  \\___/|_| \\_\\____/___|_| \\_/_/   \\_\\",
]
let tagline = " Qwen4-35B-A3B (35B MoE) · native Rust engine on the iPad GPU (Metal) · no cloud · no Mac"
let questions = [
    "Who are you, and where are you running right now?",
    "How does a 35B model fit in 8 GB of RAM? One sentence.",
    "Write a one-line Python function that reverses a string.",
    "Write a haiku about running offline on an iPad.",
]
func systemPrompt(cacheGB: Double) -> String {
    "You are Qwen4-35B-A3B, a 35B mixture-of-experts model, running locally on an iPad Pro with an M4 chip and 8 GB of RAM, " +
    "on its GPU through a native engine written in Rust that drives Metal, inside a native iPad app. No internet, no cloud. " +
    "Facts about how you run: your weights are quantized to about 2 bits per weight (9.75 GB); each token uses only 8 of your " +
    "256 experts per layer (3B active parameters); the dense weights and the most used experts stay in RAM " +
    String(format: "(a %.1f GB expert cache)", cacheGB) +
    " and the other experts are read from the iPad's flash storage when needed. Answer in one or two short sentences."
}

// MARK: - console model

struct Seg { var text: String; var color: Color; var bold = false }
struct Line: Identifiable { let id: Int; var segs: [Seg] }

@MainActor
final class Console: ObservableObject {
    @Published var lines: [Line] = []
    private var nextId = 0

    @discardableResult func add(_ segs: [Seg]) -> Int {
        lines.append(Line(id: nextId, segs: segs)); nextId += 1; return nextId - 1
    }
    func append(_ seg: Seg, to id: Int) {
        guard let i = lines.lastIndex(where: { $0.id == id }) else { return }
        if var last = lines[i].segs.last, last.color == seg.color, last.bold == seg.bold {
            last.text += seg.text; lines[i].segs[lines[i].segs.count - 1] = last
        } else { lines[i].segs.append(seg) }
    }
    func replaceLast(of id: Int, with seg: Seg) {
        guard let i = lines.lastIndex(where: { $0.id == id }) else { return }
        lines[i].segs[lines[i].segs.count - 1] = seg
    }

    // the line being written (question being typed, answer being streamed), kept on the main actor
    private var current = 0
    private var fresh = false
    func begin(_ segs: [Seg], placeholder: Bool = false) { current = add(segs); fresh = placeholder }
    func type(_ s: String) { append(Seg(text: s, color: Ink.white), to: current) }
    func stream(_ piece: String) {
        if fresh { replaceLast(of: current, with: Seg(text: "", color: Ink.white)); fresh = false }
        for (i, part) in piece.components(separatedBy: "\n").enumerated() {
            if i > 0 { current = add([Seg(text: "         ", color: Ink.white)]) }
            if !part.isEmpty { type(part) }
        }
    }
}

// MARK: - C callbacks into the console

nonisolated(unsafe) var bootSink: ((String, Double, String) -> Void)?
nonisolated(unsafe) var textSink: ((String) -> Void)?
let bootCB: @convention(c) (UnsafePointer<CChar>?, Double, UnsafePointer<CChar>?) -> Void = { s, secs, d in
    let step = s.map { String(cString: $0) } ?? "", detail = d.map { String(cString: $0) } ?? ""
    print("[boot] \(step) \(String(format: "%.2f", secs))s \(detail)")
    bootSink?(step, secs, detail)
}
let textCB: @convention(c) (UnsafePointer<CChar>?) -> Void = { p in
    guard let p else { return }
    textSink?(String(cString: p))
}
nonisolated(unsafe) var benchLog: ((String) -> Void)?
let benchCB: @convention(c) (UnsafePointer<CChar>?) -> Void = { p in
    guard let p else { return }
    let s = String(cString: p); print("[engine] \(s)"); benchLog?(s)
}

// MARK: - demo script (runs on a background thread)

func onMain(_ f: @escaping @MainActor () -> Void) { DispatchQueue.main.async { MainActor.assumeIsolated(f) } }
func onMainSync(_ f: @escaping @MainActor () -> Void) { DispatchQueue.main.sync { MainActor.assumeIsolated(f) } }

func runDemo(console c: Console, recorder: Recorder?) {
    let sep = Seg(text: " " + String(repeating: "─", count: 78), color: Ink.gray)
    onMainSync {
        banner.forEach { c.add([Seg(text: $0, color: Ink.green, bold: true)]) }
        c.add([Seg(text: tagline, color: Ink.white)])
        c.add([sep])
    }
    func row(_ tag: String, _ secs: Double?, _ detail: String) {
        let t = secs.map { String(format: "%6.2fs", $0) } ?? "       "
        let tagCol = tag.padding(toLength: 9, withPad: " ", startingAt: 0)
        onMain { c.add([Seg(text: " [ ok ] ", color: Ink.green), Seg(text: t + "  ", color: Ink.gray),
                        Seg(text: tagCol + " ", color: Ink.white), Seg(text: detail, color: Ink.gray)]) }
    }
    let ram = Double(ProcessInfo.processInfo.physicalMemory) / 1e9
    var sysinfo = utsname(); uname(&sysinfo)
    let machine = withUnsafeBytes(of: &sysinfo.machine) { String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self) }
    row("device", nil, String(format: "%@ · %.0f GB RAM · iPadOS %@", machine, ram.rounded(), UIDevice.current.systemVersion))
    var cacheGB = 0.0
    bootSink = { step, secs, detail in
        if step == "memory", let r = detail.range(of: "expert cache ") {
            cacheGB = Double(detail[r.upperBound...].split(separator: " ").first ?? "0") ?? 0
        }
        row(step, secs, detail)
    }
    guard let chat = q4_chat_open(mainPath, engramPath, 2900, 700, bootCB) else {
        onMain { c.add([Seg(text: " engine failed to load (see console)", color: Ink.yellow)]) }; return
    }
    onMainSync { c.add([sep]) }
    q4_chat_add(chat, "system", systemPrompt(cacheGB: cacheGB))
    var totalN = 0, totalS = 0.0
    for q in questions {
        onMainSync { c.add([Seg(text: "", color: Ink.white)]); c.begin([Seg(text: " you ▸ ", color: Ink.cyan, bold: true)]) }
        for ch in q { let s = String(ch); onMain { c.type(s) }; Thread.sleep(forTimeInterval: 0.03) }
        q4_chat_add(chat, "user", q)
        onMainSync { c.begin([Seg(text: " qwen4 ▸ ", color: Ink.green, bold: true), Seg(text: "thinking on the GPU…", color: Ink.gray)], placeholder: true) }
        textSink = { piece in onMain { c.stream(piece) } }
        let js = rustString(q4_chat_generate(chat, 80, textCB))
        print("[turn] \(q) -> \(js)")
        let st = (try? JSONSerialization.jsonObject(with: Data(js.utf8))) as? [String: Any] ?? [:]
        let n = st["completion_tokens"] as? Int ?? 0, ds = st["decode_s"] as? Double ?? 0
        totalN += n; totalS += ds
        let speed = String(format: " ⚡ %.1f tok/s", st["decode_tok_s"] as? Double ?? 0)
        let rest = String(format: " · %d tokens · %.0f ms/token · prefill %d tok · cache hits %.0f%% · thermal %@", n,
                          st["ms_per_token"] as? Double ?? 0, st["prefill_tokens"] as? Int ?? 0,
                          100 * (st["cache_hit_rate"] as? Double ?? 0), thermalName())
        onMain { c.add([Seg(text: speed, color: Ink.yellow, bold: true), Seg(text: rest, color: Ink.yellow)]) }
    }
    let avg = totalS > 0 ? Double(totalN) / totalS : 0
    onMain {
        c.add([Seg(text: "", color: Ink.white)]); c.add([sep])
        c.add([Seg(text: " all of it ran on this iPad: ", color: Ink.green, bold: true),
               Seg(text: String(format: "%d tokens at %.1f tok/s average · native Rust + Metal · no network", totalN, avg), color: Ink.white)])
        c.add([Seg(text: " github.com/ohernandezdev/turbina", color: Ink.gray)])
    }
    print(String(format: "[demo] done: %d tokens at %.2f tok/s", totalN, avg))
    if let recorder { Thread.sleep(forTimeInterval: 4); onMainSync { recorder.stop() } }
}

func thermalName() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

// MARK: - screen recorder (renders our own window, no permission prompt)

@MainActor
final class Recorder {
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var link: CADisplayLink?
    private var t0: CFTimeInterval = 0
    private var frames = 0
    let url = documents.appendingPathComponent("demo.mp4")

    func start() {
        guard let win = UIApplication.shared.connectedScenes.compactMap({ ($0 as? UIWindowScene)?.keyWindow }).first else { return }
        // 1x and 15 fps: capturing at 2x/30 fps competed with the engine for the GPU and cut decode
        // from 13.8 to 1.3 tok/s (measured); the recording must not slow down what it shows
        let scale = 1.0
        let w = Int(win.bounds.width * scale) & ~1, h = Int(win.bounds.height * scale) & ~1
        try? FileManager.default.removeItem(at: url)
        guard let wr = try? AVAssetWriter(outputURL: url, fileType: .mp4) else { return }
        let inp = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 6_000_000, AVVideoExpectedSourceFrameRateKey: 15]])
        inp.expectsMediaDataInRealTime = true
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h])
        wr.add(inp); wr.startWriting(); wr.startSession(atSourceTime: .zero)
        writer = wr; input = inp; adaptor = ad; t0 = CACurrentMediaTime()
        let l = CADisplayLink(target: self, selector: #selector(tick))
        l.preferredFrameRateRange = CAFrameRateRange(minimum: 15, maximum: 15, preferred: 15)
        l.add(to: .main, forMode: .common); link = l
        print("[rec] recording \(w)x\(h) to demo.mp4")
    }

    @objc private func tick() {
        guard let win = UIApplication.shared.connectedScenes.compactMap({ ($0 as? UIWindowScene)?.keyWindow }).first,
              let ad = adaptor, let inp = input, inp.isReadyForMoreMediaData, let pool = ad.pixelBufferPool else { return }
        var pb: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb)
        guard let pb else { return }
        CVPixelBufferLockBaseAddress(pb, [])
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        if let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb), width: w, height: h, bitsPerComponent: 8,
                               bytesPerRow: CVPixelBufferGetBytesPerRow(pb), space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) {
            ctx.translateBy(x: 0, y: CGFloat(h)); ctx.scaleBy(x: CGFloat(w) / win.bounds.width, y: -CGFloat(h) / win.bounds.height)
            UIGraphicsPushContext(ctx)
            win.drawHierarchy(in: win.bounds, afterScreenUpdates: false)
            UIGraphicsPopContext()
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        ad.append(pb, withPresentationTime: CMTime(seconds: CACurrentMediaTime() - t0, preferredTimescale: 600))
        frames += 1
    }

    func stop() {
        link?.invalidate(); link = nil
        input?.markAsFinished()
        let n = frames
        writer?.finishWriting { print("[rec] saved demo.mp4 (\(n) frames)") }
    }
}

// MARK: - views

struct RootView: View {
    @StateObject private var c = Console()
    @State private var recorder: Recorder?

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(c.lines) { line in
                        line.segs.reduce(Text("")) { acc, s in
                            acc + Text(s.text).foregroundColor(s.color).fontWeight(s.bold ? .bold : .regular)
                        }
                        .id(line.id)
                    }
                }
                .font(.system(size: 17, design: .monospaced))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 28).padding(.vertical, 24)
            }
            .onChange(of: c.lines.count) { _, _ in if let last = c.lines.last { proxy.scrollTo(last.id, anchor: .bottom) } }
        }
        .background(Color.black.ignoresSafeArea())
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .onAppear(perform: start)
    }

    private func start() {
        UIApplication.shared.isIdleTimerDisabled = true
        print("[probe] engine \(rustString(q4_version())) gpu \(rustString(q4_gpu_name())) available \(q4_available_memory())")
        if args.contains("--bench") {
            c.add([Seg(text: " bench: 69-token prompt, 64 new tokens (greedy)", color: Ink.green)])
            benchLog = { s in onMain { c.add([Seg(text: " " + s, color: Ink.gray)]) } }
            Thread.detachNewThread {
                // `--ids a,b,c` overrides the prompt (token ids of the model's own vocabulary)
                let prompt: [UInt32] = args.firstIndex(of: "--ids").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
                    .map { $0.split(separator: ",").compactMap { UInt32($0) } } ?? benchPrompt
                let js = prompt.withUnsafeBufferPointer { ids in
                    rustString(q4_bench(mainPath, engramPath, ids.baseAddress, ids.count, 64, benchCacheMB, 700, benchCB))
                }
                print("[bench-json] \(js)")
                onMain { c.add([Seg(text: " done (JSON on the console)", color: Ink.green)]) }
            }
        } else if args.contains("--demo") {
            let rec: Recorder? = args.contains("--record") ? Recorder() : nil
            recorder = rec
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                rec?.start()
                Thread.detachNewThread { runDemo(console: c, recorder: rec) }
            }
        } else {
            c.add([Seg(text: " Turbina · native Rust engine · launch with --demo or --bench", color: Ink.green)])
        }
    }
}

/// The 69-token prompt of the phase-2/3 benches (tools/bench_decode.sh).
let benchPrompt: [UInt32] = [760, 21580, 1253, 369, 264, 1500, 314, 20071, 17943, 5995, 539, 7905, 13, 561, 220, 17, 15, 17, 19,
    1558, 5533, 279, 380, 19, 15911, 11, 864, 682, 264, 220, 16, 15, 22728, 21966, 321, 220, 16, 17, 15, 18295, 2600, 314, 41275,
    4779, 32288, 13, 27119, 264, 220, 18, 20, 6873, 5555, 20340, 8404, 17830, 15089, 1558, 383, 424, 7225, 16350, 279, 11312, 494,
    7960, 5638, 11, 1521]
