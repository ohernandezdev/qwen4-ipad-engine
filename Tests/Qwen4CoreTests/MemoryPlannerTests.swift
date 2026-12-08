import XCTest
@testable import Qwen4Core

final class MemoryPlannerTests: XCTestCase {
    private func planner(_ q: String) throws -> MemoryPlanner {
        let inv = try Fixtures.inventory(q)
        return MemoryPlanner(model: inv, engram: try Fixtures.engram(config: inv.config))
    }

    /// Every quant x device x strategy must reproduce tools/plan_ref.py:
    /// integers to the byte, floats to 1e-9 relative.
    func testPlansMatchPythonReferenceExactly() throws {
        let exp = try Fixtures.json("plan_expected.json")
        let quants = exp["quants"] as! [String: [String: Any]]
        for q in Fixtures.quants {
            let p = try planner(q)
            let plans = quants[q]!["plans"] as! [String: [String: Any]]
            for d in DeviceProfile.all {
                for s in Strategy.allCases {
                    let e = plans["\(d.name)/\(s.rawValue)"]!
                    let got = p.plan(s, device: d)
                    let ctx = "\(q) \(d.name) \(s.rawValue)"
                    func u(_ k: String) -> UInt64 { (e[k] as! NSNumber).uint64Value }
                    func f(_ k: String) -> Double { (e[k] as! NSNumber).doubleValue }
                    XCTAssertEqual(got.residentWeightBytes, u("resident_weight_bytes"), ctx)
                    XCTAssertEqual(got.runtimeBytes, u("runtime_bytes"), ctx)
                    XCTAssertEqual(got.stagingBytes, u("staging_bytes"), ctx)
                    XCTAssertEqual(got.residentTotalBytes, u("resident_total_bytes"), ctx)
                    XCTAssertEqual(got.fits, e["fits"] as! Bool, ctx)
                    XCTAssertEqual(got.expertCacheCapacityBytes, u("expert_cache_capacity_bytes"), ctx)
                    let pt = e["per_token"] as! [String: NSNumber]
                    XCTAssertEqual(got.perToken.denseWeightBytes, pt["dense_weight_bytes"]!.uint64Value, ctx)
                    XCTAssertEqual(got.perToken.routedActiveBytes, pt["routed_active_bytes"]!.uint64Value, ctx)
                    XCTAssertEqual(got.perToken.stateTrafficBytes, pt["state_traffic_bytes"]!.uint64Value, ctx)
                    XCTAssertEqual(got.perToken.attentionTrafficBytes, pt["attention_traffic_bytes"]!.uint64Value, ctx)
                    XCTAssertEqual(got.perToken.engramBytes, pt["engram_bytes"]!.uint64Value, ctx)
                    XCTAssertEqual(got.perToken.ramBytes, pt["ram_bytes"]!.doubleValue, ctx)
                    XCTAssertEqual(got.perToken.flashBytes, pt["flash_bytes"]!.doubleValue, ctx)
                    for (a, b, k) in [(got.decodeCeilingTokPerSec, f("decode_tok_s_ceiling"), "decode"),
                                      (got.decodeSerialTokPerSec, f("decode_tok_s_serial"), "serial"),
                                      (got.prefillCeilingTokPerSec, f("prefill_tok_s_ceiling"), "prefill"),
                                      (got.prefillActiveParams, f("prefill_active_params"), "active")] {
                        XCTAssertEqual(a, b, accuracy: abs(b) * 1e-9, "\(ctx) \(k)")
                    }
                }
            }
            let sens = quants[q]!["hit_rate_sensitivity"] as! [String: NSNumber]
            for (h, v) in sens {
                let got = p.plan(.expertStream, device: .iPadM4_8GB_256GB, expertCacheHitRate: Double(h)!)
                XCTAssertEqual(got.decodeCeilingTokPerSec, v.doubleValue, accuracy: v.doubleValue * 1e-9, "\(q) hit \(h)")
            }
        }
    }

    /// Hand-checkable byte math, independent of the reference file.
    func testHandCheckedByteMath() throws {
        let p = try planner("UD-IQ1_M")
        let plan = p.plan(.expertStream, device: .iPadM4_8GB_256GB)
        // Engram: 16 rows x 72 B per token, charged as 16 x 16 KiB flash reads.
        XCTAssertEqual(plan.perToken.engramBytes, 16 * 72)
        XCTAssertEqual(plan.perToken.engramReads, 16)
        // DeltaNet state: 30 layers x 32 heads x 128 x 128 x 4 B = 60 MiB, read + written per token.
        XCTAssertEqual(plan.runtime.deltaNetState, 30 * 32 * 128 * 128 * 4)
        // KV at 4096 ctx: 10 layers x 4096 x 2 heads x (256 + 256) x 2 B = 80 MiB.
        XCTAssertEqual(plan.runtime.kvCache, 10 * 4096 * 2 * 512 * 2)
        // Routed experts per token = 8 x sum over 40 layers of (gate + up + down) per-expert bytes.
        let perExpert = p.model.layers.map(\.routedBytesPerExpert).reduce(0, +)
        XCTAssertEqual(plan.perToken.routedActiveBytes, 8 * perExpert)
        // Flash bytes per token in stream mode = routed experts + 16 granules.
        XCTAssertEqual(plan.perToken.flashBytes, Double(8 * perExpert + 16 * 16_384))
        // Ceiling identity
        XCTAssertEqual(plan.decodeCeilingTokPerSec, 1 / max(plan.ramSecondsPerToken, plan.flashSecondsPerToken))
    }

    /// The measured file sizes from the task spec, checked against the parsed
    /// tensor tables (data offset + tensor bytes == file size, see GGUFParserTests).
    func testSpecFileSizes() throws {
        func gb(_ b: UInt64) -> Double { (Double(b) / 1e9 * 100).rounded() / 100 }
        XCTAssertEqual(gb(Fixtures.mainFileSize["UD-IQ1_M"]!), 10.83)
        XCTAssertEqual(gb(Fixtures.mainFileSize["UD-IQ2_XS"]!), 12.95)
        XCTAssertEqual(gb(Fixtures.mainFileSize["UD-IQ3_S"]!), 18.29)
        XCTAssertEqual(gb(Fixtures.engramFileSize), 11.52)
        // The spec said "Q4_K_M ~20 GB"; the real UD-Q4_K_M split 1 is 23.66 GB.
        XCTAssertEqual(gb(Fixtures.mainFileSize["UD-Q4_K_M"]!), 23.66)
        XCTAssertEqual(gb(Fixtures.mainFileSize["UD-IQ1_S"]!), 9.75)
    }

    /// Strategy decisions for the real devices.
    func testStrategyFeasibility() throws {
        for q in Fixtures.quants {
            let p = try planner(q)
            // 8 GB: whole-model residency never fits; expert streaming always fits in 3.5 GB.
            XCTAssertFalse(p.plan(.resident, device: .iPadM4_8GB_256GB).fits, q)
            XCTAssertTrue(p.plan(.expertStream, device: .iPadM4_8GB_256GB).fits, q)
            let s = p.plan(.expertStream, device: .iPadM4_8GB_256GB)
            XCTAssertEqual(s.residency[.routedExpert], .flash)
            XCTAssertEqual(s.residency[.engramTable], .flash)
            XCTAssertEqual(s.residency[.sharedExpert], .ram)
            XCTAssertEqual(s.residency[.attention], .ram)
            XCTAssertEqual(s.residency[.tokenEmbedding], .ram)
            XCTAssertEqual(s.residency[.mtp], .notLoaded)
            let r = p.plan(.resident, device: .iPadM4_16GB_1TB)
            XCTAssertEqual(r.residency[.routedExpert], .ram)
            XCTAssertEqual(r.residency[.engramTable], .flash)
        }
        // 16 GB (12 GB app budget): only the 1-bit quants fit whole.
        XCTAssertTrue(try planner("UD-IQ1_S").plan(.resident, device: .iPadM4_16GB_1TB).fits)
        XCTAssertTrue(try planner("UD-IQ1_M").plan(.resident, device: .iPadM4_16GB_1TB).fits)
        XCTAssertFalse(try planner("UD-IQ2_XS").plan(.resident, device: .iPadM4_16GB_1TB).fits)
        // Minimal 8 GB config (UD-IQ1_S) still fits if iPadOS only grants 3.0 GB.
        var tight = DeviceProfile.iPadM4_8GB_256GB
        tight.appBudgetBytes = 3_000_000_000
        XCTAssertTrue(try planner("UD-IQ1_S").plan(.expertStream, device: tight).fits)
        XCTAssertTrue(try planner("UD-IQ1_M").plan(.expertStream, device: tight).fits)
        XCTAssertFalse(try planner("UD-Q4_K_M").plan(.expertStream, device: tight).fits)
    }

    func testCeilingsAreMonotonicInHitRate() throws {
        let p = try planner("UD-IQ1_S")
        let c = [0, 0.25, 0.5, 0.8, 1].map { p.plan(.expertStream, device: .iPadM4_8GB_256GB, expertCacheHitRate: $0).decodeCeilingTokPerSec }
        XCTAssertEqual(c, c.sorted())
        // With every expert cached, stream mode is bounded by RAM like resident mode.
        XCTAssertEqual(c.last!, p.plan(.resident, device: .iPadM4_8GB_256GB).decodeCeilingTokPerSec, accuracy: 1e-9)
    }
}
