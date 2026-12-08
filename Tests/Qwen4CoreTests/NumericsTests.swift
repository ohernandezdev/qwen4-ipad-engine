import XCTest
@testable import Qwen4Core

final class NumericsTests: XCTestCase {
    func testGatedDeltaNetMatchesNumpyMatrixForm() throws {
        let v = try Fixtures.json("numerics_vectors.json")["deltanet"] as! [String: Any]
        let S = (v["S"] as! NSNumber).intValue, qk = (v["qk_heads"] as! NSNumber).intValue, H = (v["v_heads"] as! NSNumber).intValue
        // g and beta from the raw GGUF-style inputs, as the engine computes them
        let alpha = floats(v["alpha"]), dt = floats(v["dt_bias"]), a = floats(v["ssm_a"]), br = floats(v["beta_raw"])
        let g = (0..<H).map { Reference.softplus(alpha[$0] + dt[$0]) * a[$0] }
        let beta = br.map(Reference.sigmoid)
        for (x, y) in zip(g, floats(v["g"])) { XCTAssertEqual(x, y, accuracy: 1e-5) }
        for (x, y) in zip(beta, floats(v["beta"])) { XCTAssertEqual(x, y, accuracy: 1e-6) }

        var state = floats(v["state0"])
        let o1 = Reference.gatedDeltaNetStep(state: &state, q: floats(v["q"]), k: floats(v["k"]), v: floats(v["v"]),
                                             g: g, beta: beta, qkHeads: qk, vHeads: H, S: S)
        assertClose(o1, floats(v["out1"]), 1e-5)
        assertClose(state, floats(v["state1"]), 1e-5)
        let o2 = Reference.gatedDeltaNetStep(state: &state, q: floats(v["q2"]), k: floats(v["k"]), v: floats(v["v2"]),
                                             g: g, beta: beta, qkHeads: qk, vHeads: H, S: S)
        assertClose(o2, floats(v["out2"]), 1e-5)
        assertClose(state, floats(v["state2"]), 1e-5)
    }

    func testGatedDeltaNetIdentityWhenBetaZeroAndNoDecay() {
        var state = (0..<(2 * 4 * 4)).map { Float($0) / 10 }
        let before = state
        _ = Reference.gatedDeltaNetStep(state: &state, q: [Float](repeating: 0.5, count: 4), k: [Float](repeating: 0.5, count: 4),
                                        v: [Float](repeating: 1, count: 8), g: [0, 0], beta: [0, 0], qkHeads: 1, vHeads: 2, S: 4)
        XCTAssertEqual(state, before)
    }

    func testRMSNormAndRouter() throws {
        let j = try Fixtures.json("numerics_vectors.json")
        let r = j["rmsnorm"] as! [String: Any]
        assertClose(Reference.rmsNorm(floats(r["x"]), weight: floats(r["w"]), eps: Float((r["eps"] as! NSNumber).doubleValue)),
                    floats(r["y"]), 1e-5)
        let m = j["router"] as! [String: Any]
        let top = Reference.routeTopK(logits: floats(m["logits"]), k: 8)
        XCTAssertEqual(top.map(\.expert), ints(m["experts"]))
        assertClose(top.map(\.weight), floats(m["weights"]), 1e-6)
        XCTAssertEqual(top.reduce(Float(0)) { $0 + $1.weight }, 1, accuracy: 1e-6)
    }

    func testIQ4NLKnownBlock() throws {
        // d = 1.0 (0x3c00), nibbles: low = j % 16, high = 15 - j % 16
        var block: [UInt8] = [0x00, 0x3c]
        for j in 0..<16 { block.append(UInt8(j) | UInt8(15 - j) << 4) }
        var out: [Float] = []
        try Dequant.iq4nl(block[...], into: &out)
        XCTAssertEqual(Array(out[0..<16]), Dequant.iq4nlValues.map(Float.init))
        XCTAssertEqual(Array(out[16..<32]), Dequant.iq4nlValues.reversed().map(Float.init))
        XCTAssertThrowsError(try Dequant.iq4nl(block[0..<17], into: &out))
    }

    private func assertClose(_ a: [Float], _ b: [Float], _ tol: Float, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() where abs(x - y) > tol {
            XCTFail("index \(i): \(x) vs \(y)", file: file, line: line); return
        }
    }
}
