import XCTest
@testable import Qwen4Core

final class GGUFParserTests: XCTestCase {
    func testEveryQuantHeaderParsesAndTilesTheRealFileSize() throws {
        let man = try Fixtures.manifest["quants"] as! [String: [String: Any]]
        for q in Fixtures.quants {
            let h = try Fixtures.header(q)
            let m = man[q]!
            XCTAssertEqual(h.version, 3)
            XCTAssertEqual(h.tensors.count, 911, q)
            XCTAssertEqual(h["general.architecture"]?.string, "qwen4exp")
            // The slim fixture dropped the tokenizer arrays, so its own data
            // offset differs; the real file's data offset is in the manifest.
            let realDataOffset = (m["data_offset"] as! NSNumber).uint64Value
            XCTAssertEqual(realDataOffset + h.dataBytes, Fixtures.mainFileSize[q]!, "\(q): tensors must tile the real file exactly")
            XCTAssertEqual(h.dataBytes, (m["data_bytes"] as! NSNumber).uint64Value)
            let dropped = (m["dropped_kv"] as! [[String: Any]]).map { $0["key"] as! String }
            XCTAssertEqual(Set(dropped), ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"])
            XCTAssertEqual(h.keys.count + dropped.count, (m["original_n_kv"] as! NSNumber).intValue)
        }
    }

    func testEngramSplitHeaderTilesTheRealFile() throws {
        let h = try GGUFHeader.parse(Fixtures.bytes("engram.header.gguf"))
        XCTAssertNoThrow(try h.validate(fileSize: Fixtures.engramFileSize))
        XCTAssertEqual(h.dataOffset, 192)
        XCTAssertEqual(h["split.tensors.count"]?.int, 912)
    }

    func testTensorOffsetsMatchTheBytesFetchedFromTheRealFile() throws {
        // samples.bin holds bytes fetched with HTTP range requests at the
        // absolute offsets gguf_ref.py computed; Swift must compute the same.
        let samples = try Fixtures.manifest["samples"] as! [[String: Any]]
        let man = try Fixtures.manifest["quants"] as! [String: [String: Any]]
        let realDataOffset = (man["UD-IQ1_M"]!["data_offset"] as! NSNumber).uint64Value
        let h = try Fixtures.header("UD-IQ1_M")
        let blob = try Fixtures.bytes("UD-IQ1_M.samples.bin")
        for s in samples {
            let t = try XCTUnwrap(h.tensor(named: s["name"] as! String))
            XCTAssertEqual(realDataOffset + t.offset, (s["absolute_offset"] as! NSNumber).uint64Value, t.name)
            XCTAssertEqual(t.byteCount, (s["nbytes"] as! NSNumber).uint64Value)
            let at = (s["blob_offset"] as! NSNumber).intValue
            let vals = Dequant.f32(blob[at..<at + Int(t.byteCount)])
            XCTAssertEqual(Array(vals.prefix(8)), floats(s["first_values"]), t.name)
        }
        // Physical sanity of the real weights: A = -exp(A_log) < 0, norm weights near 1.
        let a = Dequant.f32(blob[0..<128])
        XCTAssertEqual(a.count, 32)
        XCTAssertTrue(a.allSatisfy { $0 < 0 }, "ssm_a must be negative")
        let norm = Dequant.f32(blob[256..<768])
        XCTAssertTrue(norm.allSatisfy { $0 > 0 && $0 < 2 }, "ssm_norm weights should be O(1)")
    }

    func testTruncatedPrefixThrowsTruncated() throws {
        let full = try Fixtures.bytes("UD-IQ1_M.header.gguf")
        XCTAssertThrowsError(try GGUFHeader.parse(Array(full.prefix(full.count - 10)))) {
            guard case GGUFError.truncated = $0 else { return XCTFail("expected truncated, got \($0)") }
        }
    }

    func testBadMagicAndVersionAndUnknownType() throws {
        var b = try Fixtures.bytes("engram.header.gguf")
        var bad = b; bad[0] = 0x00
        XCTAssertThrowsError(try GGUFHeader.parse(bad)) { XCTAssertEqual($0 as? GGUFError, .notGGUF) }
        bad = b; bad[4] = 2
        XCTAssertThrowsError(try GGUFHeader.parse(bad)) { XCTAssertEqual($0 as? GGUFError, .unsupportedVersion(2)) }
        // The single tensor's type id sits 12 bytes before the end of the header (u32 type + u64 offset).
        let h = try GGUFHeader.parse(b)
        b[h.headerEnd - 12] = 99
        XCTAssertThrowsError(try GGUFHeader.parse(b)) {
            XCTAssertEqual($0 as? GGUFError, .unknownTensorType(99, tensor: "per_layer_token_embd.weight"))
        }
    }

    func testTypeTableBlockSizes() throws {
        XCTAssertEqual(GGMLType.iq4_nl.block.size, 32)
        XCTAssertEqual(GGMLType.iq4_nl.block.bytes, 18)
        XCTAssertEqual(GGMLType.iq1_m.block.bytes, 56)
        XCTAssertEqual(try GGMLType.iq4_nl.byteCount(dims: [128, 160_003_584]), 11_520_258_048)
        XCTAssertThrowsError(try GGMLType.q4_K.byteCount(dims: [128, 2]))   // 128 is not a multiple of 256
    }

    func testFileReaderGrowsPrefix() throws {
        // Write the slim header to a temp file and read it with a tiny initial prefix.
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-reader-test.gguf")
        try Data(try Fixtures.bytes("UD-IQ1_M.header.gguf")).write(to: tmp)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let (h, size) = try GGUFFileReader.readHeader(path: tmp.path, initialPrefix: 1024)
        XCTAssertEqual(h.tensors.count, 911)
        XCTAssertEqual(size, 73_403)
    }
}
