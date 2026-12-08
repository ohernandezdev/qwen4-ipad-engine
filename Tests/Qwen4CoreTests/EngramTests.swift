import XCTest
@testable import Qwen4Core

final class EngramTests: XCTestCase {
    func testRowIndicesMatchPythonPortOfLlamaCpp() throws {
        let c = try Qwen4Config(header: Fixtures.header("UD-IQ1_M"))
        let er = try Fixtures.manifest["engram_rows"] as! [String: Any]
        let tokens = ints(er["tokens"])
        let expected = (er["rows"] as! [[NSNumber]]).map { $0.map { $0.uint32Value } }
        let got = EngramIndexer(c.ple).rows(sequence: tokens)
        XCTAssertEqual(got, expected)
        XCTAssertTrue(got.allSatisfy { $0.count == 16 })
    }

    func testEOSResetsTheNgramWindow() throws {
        let c = try Qwen4Config(header: Fixtures.header("UD-IQ1_M"))
        let ix = EngramIndexer(c.ple)
        let eos = c.ple.eosToken
        // After an EOS predecessor the context is [t, eos, eos], same as at sequence start.
        XCTAssertEqual(ix.rows(token: 553, predecessors: [9707, eos]), ix.rows(token: 553, predecessors: []))
        // The token's own EOS does not cut its context.
        XCTAssertNotEqual(ix.rows(token: eos, predecessors: [9707, 11]), ix.rows(token: eos, predecessors: []))
    }

    func testRealRowsDequantizeLikeGgufPy() throws {
        let er = try Fixtures.manifest["engram_rows"] as! [String: Any]
        let blob = try Fixtures.bytes("engram.rows.bin")
        XCTAssertEqual(blob.count, 5 * 16 * 72)
        var row: [Float] = []
        try Dequant.iq4nl(blob[0..<72], into: &row)
        XCTAssertEqual(row.count, 128)
        XCTAssertEqual(row, floats(er["dequant_first_row"]))     // exact: same float ops
        let sums = doubles(er["dequant_row_sums"])
        for r in 0..<80 {
            try Dequant.iq4nl(blob[(r * 72)..<(r * 72 + 72)], into: &row)
            XCTAssertEqual(row.reduce(0.0) { $0 + Double($1) }, sums[r], accuracy: 1e-4, "row \(r)")
        }
    }

    func testHalfConversion() {
        XCTAssertEqual(halfToFloat(0x3c00), 1)
        XCTAssertEqual(halfToFloat(0xc000), -2)
        XCTAssertEqual(halfToFloat(0x0001), 0x1p-24)        // smallest subnormal
        XCTAssertEqual(halfToFloat(0x7bff), 65504)
        XCTAssertTrue(halfToFloat(0x7c00).isInfinite)
        XCTAssertTrue(halfToFloat(0x7e00).isNaN)
        XCTAssertEqual(halfToFloat(0x8000).sign, .minus)
    }
}
