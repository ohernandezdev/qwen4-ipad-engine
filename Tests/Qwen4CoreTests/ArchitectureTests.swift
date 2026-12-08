import XCTest
@testable import Qwen4Core

final class ArchitectureTests: XCTestCase {
    func testQwen4ConfigFromRealHeader() throws {
        for q in Fixtures.quants {
            let c = try Qwen4Config(header: Fixtures.header(q))
            XCTAssertEqual(c.blockCount, 41, q)
            XCTAssertEqual(c.mtpLayers, 1)
            XCTAssertEqual(c.mainLayers, 40)
            XCTAssertEqual(c.hidden, 2048)
            XCTAssertEqual(c.deltaNetLayerCount, 30)
            XCTAssertEqual(c.attentionLayerCount, 10)
            // 10 x (3 x DeltaNet -> 1 x sparse attention)
            for i in 0..<40 { XCTAssertEqual(c.layerKinds[i], (i % 4 == 3) ? .sparseAttention : .gatedDeltaNet) }
            XCTAssertEqual(c.expertCount, 256)
            XCTAssertEqual(c.expertsPerToken, 8)
            XCTAssertEqual(c.expertFFN, 512)
            XCTAssertEqual(c.sharedExpertFFN, 512)
            XCTAssertEqual(c.ssmTimeStepRank, 32)   // 32 V heads
            XCTAssertEqual(c.ssmGroupCount, 16)     // 16 QK heads
            XCTAssertEqual(c.ssmStateSize, 128)
            XCTAssertEqual(c.deltaNetHeadVDim, 128)
            XCTAssertEqual(c.attentionHeads, 16)
            XCTAssertEqual(c.attentionKVHeads, 2)
            XCTAssertEqual(c.keyLength, 256)
            XCTAssertEqual(c.indexerTopK, 2048)
            XCTAssertEqual(c.compressRatio, 4)
            XCTAssertEqual(c.hyperConnections, 4)
            XCTAssertEqual(c.ple.layer, 1)          // "n-gram embedding at layer 2" (1-based)
            XCTAssertEqual(c.ple.ngramSize, 3)
            XCTAssertEqual(c.ple.rowsPerToken, 16)
            XCTAssertEqual(c.ple.rowWidth, 128)
        }
    }

    func testInventoryDetectsDeltaNetMoESharedExpertsEmbeddings() throws {
        for q in Fixtures.quants {
            let inv = try Fixtures.inventory(q)
            XCTAssertEqual(inv.roles.count, 911, "every tensor classified (\(q))")
            XCTAssertEqual(inv.layers.count, 40)
            XCTAssertTrue(inv.layers.allSatisfy { $0.hasSharedExpert }, "shared expert in every layer")
            XCTAssertEqual(inv.layers.filter { $0.kind == .gatedDeltaNet }.count, 30)
            XCTAssertEqual(inv.vocabSize, 248_320)
            XCTAssertEqual(inv.roles.filter { $0.value == .mtp }.count, inv.header.tensors.filter { $0.name.hasPrefix("blk.40.") }.count)
            XCTAssertEqual(inv.roles.values.filter { $0 == .routedExpert }.count, 120)   // 40 layers x gate/up/down
            XCTAssertEqual(inv.roles.values.filter { $0 == .deltaNet }.count, 30 * 7)
            XCTAssertGreaterThan(inv.bytes(.sharedExpert), 0)
            XCTAssertGreaterThan(inv.bytes(.tokenEmbedding), 0)
            XCTAssertEqual(inv.bytes(.engramTable), 0, "Engram must not be in the main split")
            // Per-role bytes add up to the whole data section exactly.
            let sum = TensorRole.allCases.reduce(UInt64(0)) { $0 + inv.bytes($1) }
            XCTAssertEqual(sum, inv.header.tensors.reduce(0) { $0 + $1.byteCount })
            // Expert e of layer 0 starts at tensor offset + e * bytesPerExpert, inside the tensor.
            let g = inv.layers[0].gateExperts
            XCTAssertEqual(g.offset(ofExpert: 255) + g.bytesPerExpert, g.absoluteOffset + g.tensor.byteCount)
        }
    }

    func testUDIQ1MRoleBytesAgreeWithReference() throws {
        let exp = try Fixtures.json("plan_expected.json")
        let quants = exp["quants"] as! [String: [String: Any]]
        for q in Fixtures.quants {
            let inv = try Fixtures.inventory(q)
            let br = quants[q]!["by_role"] as! [String: NSNumber]
            for r in TensorRole.allCases { XCTAssertEqual(inv.bytes(r), br[r.rawValue]!.uint64Value, "\(q) \(r)") }
            let per = quants[q]!["routed_expert_bytes_per_layer"] as! [String: NSNumber]
            for l in inv.layers { XCTAssertEqual(l.routedBytesPerExpert, per[String(l.index)]!.uint64Value) }
        }
    }

    func testEngramTableIsTheSeparateIQ4NLBlob() throws {
        let c = try Qwen4Config(header: Fixtures.header("UD-IQ1_M"))
        let e = try Fixtures.engram(config: c)
        XCTAssertEqual(e.tensor.name, "per_layer_token_embd.weight")
        XCTAssertEqual(e.rows, 160_003_584)
        XCTAssertEqual(e.rowBytes, 72)               // 128 values IQ4_NL = 4 blocks x 18 B
        XCTAssertEqual(e.byteCount, 11_520_258_048)
        XCTAssertEqual(e.type, .iq4_nl)
        // The task spec called this table "unquantized"; the real file says IQ4_NL.
        XCTAssertTrue(e.isQuantized)
        XCTAssertEqual(e.dataOffset + e.byteCount, Fixtures.engramFileSize)
        XCTAssertGreaterThanOrEqual(e.rows, c.ple.addressedRows)
        // Main split refused as Engram split
        XCTAssertThrowsError(try EngramTable(header: Fixtures.header("UD-IQ1_M"), config: c))
    }

    func testRejectsNonQwen4Architecture() throws {
        var b = try Fixtures.bytes("UD-IQ1_M.header.gguf")
        // general.architecture value "qwen4exp" -> "qwen4exq": find and patch the first occurrence.
        let needle = Array("qwen4exp".utf8)
        let i = try XCTUnwrap((0..<(b.count - 8)).first { Array(b[$0..<$0 + 8]) == needle })
        b[i + 7] = UInt8(ascii: "q")
        XCTAssertThrowsError(try Qwen4Config(header: GGUFHeader.parse(b))) {
            XCTAssertEqual($0 as? ConfigError, .unsupportedArchitecture("qwen4exq"))
        }
    }
}
