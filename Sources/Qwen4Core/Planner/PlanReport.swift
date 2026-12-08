import Foundation

/// Text rendering of plans (README memory map, qbench output).
public enum PlanReport {
    public static func gb(_ b: UInt64) -> String { String(format: "%.2f GB", Double(b) / 1e9) }
    public static func mb(_ b: Double) -> String { String(format: "%.1f MB", b / 1e6) }
    public static func tps(_ x: Double) -> String { String(format: "%.1f", x) }

    /// One row per plan: residency, fit, per-token bytes, ceilings.
    public static func markdownTable(_ rows: [(quant: String, plan: MemoryPlan)]) -> String {
        var s = "| quant | device | strategy | resident | budget | fits | RAM/token | flash/token | decode ceiling tok/s | prefill ceiling tok/s |\n"
        s += "|---|---|---|---|---|---|---|---|---|---|\n"
        for (q, p) in rows {
            s += "| \(q) | \(p.device.name) | \(p.strategy.rawValue) | \(gb(p.residentTotalBytes)) | \(gb(p.device.appBudgetBytes)) | "
            s += "\(p.fits ? "yes" : "**no**") | \(mb(p.perToken.ramBytes)) | \(mb(p.perToken.flashBytes)) | "
            s += "\(tps(p.decodeCeilingTokPerSec)) | \(tps(p.prefillCeilingTokPerSec)) |\n"
        }
        return s
    }

    /// Residency map: where every tensor role lives under a plan, with bytes.
    public static func residencyTable(_ p: MemoryPlan, model: ModelInventory, engram: EngramTable) -> String {
        var s = "| role | bytes | placement |\n|---|---|---|\n"
        for r in TensorRole.allCases {
            let b = r == .engramTable ? engram.byteCount : model.bytes(r)
            s += "| \(r.rawValue) | \(gb(b)) | \(p.residency[r]?.rawValue ?? "-") |\n"
        }
        s += "| runtime (KV \(gb(p.runtime.kvCache)), DeltaNet state \(gb(p.runtime.deltaNetState)), scratch \(gb(p.scratchBytes))) | \(gb(p.runtimeBytes)) | ram |\n"
        if p.stagingBytes > 0 { s += "| expert staging (2 x 8 experts) | \(gb(p.stagingBytes)) | ram |\n" }
        return s
    }
}

/// Measurements produced on the iPad by the earlier a-Shell probes (qbench.py result.json and
/// metal_probe.py, in git history), folded into a DeviceProfile. Only fields that were
/// actually measured replace the defaults; `measuredFields` lists them.
public struct DeviceMeasurements: Sendable {
    public var profile: DeviceProfile
    public var measuredFields: [String] = []

    public init(base: DeviceProfile, resultJSON: Data) throws {
        profile = base
        guard let root = try JSONSerialization.jsonObject(with: resultJSON) as? [String: Any],
              let probes = root["probes"] as? [String: Any] else {
            throw GGUFError.malformed("qbench result.json without probes")
        }
        func num(_ probe: String, _ key: String) -> Double? {
            ((probes[probe] as? [String: Any])?[key] as? NSNumber)?.doubleValue
        }
        if let v = num("experts", "GBps"), v > 0 { profile.flashBandwidth = v * 1e9; measuredFields.append("flashBandwidth (expert-pattern reads)") }
        if let v = num("engram", "reads_per_s"), v > 0 { profile.flashIOPS = v; measuredFields.append("flashIOPS (Engram rows, QD16)") }
        if let v = num("env", "os_proc_available_memory"), v > 0 { profile.appBudgetBytes = UInt64(v); measuredFields.append("appBudgetBytes (os_proc_available_memory in a-Shell)") }
        if let m = (probes["metal"] as? [String: Any])?["bandwidth"] as? [String: Any],
           let v = (m["best_GBps"] as? NSNumber)?.doubleValue, v > 0 {
            profile.ramBandwidth = v * 1e9; measuredFields.append("ramBandwidth (GPU read kernel)")
        }
        profile.name += "-measured"
    }
}
