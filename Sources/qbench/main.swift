// qbench: inspect GGUF files, print memory plans, and (on Apple GPUs) run the
// Metal kernel self-test. Runs on Linux for everything but `selftest`.
//
//   qbench inspect <main.gguf> [engram.gguf]
//   qbench plan <main.gguf|header> <engram.gguf|header> [--measured result.json] [--hit 0.5] [--residency]
//   qbench selftest            (Apple only: Metal kernels vs Qwen4Core.Reference)
import Foundation
import Qwen4Core
import Qwen4Metal

func die(_ s: String) -> Never { FileHandle.standardError.write(Data((s + "\n").utf8)); exit(1) }

func load(_ main: String, _ engram: String) throws -> (ModelInventory, EngramTable) {
    let (h, mainSize) = try GGUFFileReader.readHeader(path: main)
    let inv = try ModelInventory(header: h)
    let (eh, engramSize) = try GGUFFileReader.readHeader(path: engram)
    let e = try EngramTable(header: eh, config: inv.config, mainTensorCount: h.tensors.count)
    // Full files must tile exactly; header-only fixtures are reported, not rejected.
    if mainSize > UInt64(h.headerEnd) + 1024 { try h.validate(fileSize: mainSize) }
    if engramSize > UInt64(eh.headerEnd) + 1024 { try eh.validate(fileSize: engramSize) }
    return (inv, e)
}

let args = Array(CommandLine.arguments.dropFirst())
guard let cmd = args.first else { die("usage: qbench inspect|plan|selftest ...") }
do {
    switch cmd {
    case "inspect":
        guard args.count >= 2 else { die("qbench inspect <main.gguf> [engram.gguf]") }
        let (h, size) = try GGUFFileReader.readHeader(path: args[1])
        let inv = try ModelInventory(header: h)
        let c = inv.config
        print("file: \(args[1]) (\(size) B), \(h.tensors.count) tensors, data at \(h.dataOffset)")
        print("arch \(c.architecture): \(c.mainLayers) layers (+\(c.mtpLayers) MTP) = \(c.deltaNetLayerCount) Gated DeltaNet + \(c.attentionLayerCount) sparse attention")
        print("MoE: \(c.expertCount) experts, \(c.expertsPerToken) routed + shared per layer, expert FFN \(c.expertFFN)")
        for r in TensorRole.allCases where inv.bytes(r) > 0 { print("  \(r.rawValue): \(PlanReport.gb(inv.bytes(r)))") }
        if args.count >= 3 {
            let (eh, _) = try GGUFFileReader.readHeader(path: args[2])
            let e = try EngramTable(header: eh, config: c, mainTensorCount: h.tensors.count)
            print("Engram: \(e.tensor.name) \(e.type.name) [\(c.ple.rowWidth) x \(e.rows)] = \(PlanReport.gb(e.byteCount)), \(e.rowBytes) B/row, \(c.ple.rowsPerToken) rows/token")
        }
    case "plan":
        guard args.count >= 3 else { die("qbench plan <main> <engram> [--measured result.json] [--hit h] [--residency]") }
        let (inv, e) = try load(args[1], args[2])
        let planner = MemoryPlanner(model: inv, engram: e)
        var devices = DeviceProfile.all
        if let i = args.firstIndex(of: "--measured"), i + 1 < args.count {
            let m = try DeviceMeasurements(base: .iPadM4_8GB_256GB, resultJSON: Data(contentsOf: URL(fileURLWithPath: args[i + 1])))
            print("measured on device: \(m.measuredFields.joined(separator: ", "))")
            devices = [m.profile, .iPadM4_8GB_256GB]
        }
        let hit = args.firstIndex(of: "--hit").flatMap { Double(args[$0 + 1]) } ?? 0
        let quant = URL(fileURLWithPath: args[1]).lastPathComponent
        var rows: [(String, MemoryPlan)] = []
        for d in devices { for s in Strategy.allCases { rows.append((quant, planner.plan(s, device: d, expertCacheHitRate: hit))) } }
        print("CEILINGS from bandwidth/FLOP limits, not measurements. expert-cache hit rate = \(hit)")
        print(PlanReport.markdownTable(rows))
        if args.contains("--residency") {
            print(PlanReport.residencyTable(planner.plan(.expertStream, device: devices[0]), model: inv, engram: e))
        }
    case "selftest":
        #if canImport(Metal)
        let report = try MetalSelfTest.run()
        print(report)
        #else
        die("selftest needs Metal (Apple hardware). On the iPad without a Mac use ashell/metal_probe.py.")
        #endif
    default:
        die("unknown command \(cmd)")
    }
} catch {
    die("qbench: \(error)")
}
