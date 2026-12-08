import Foundation
@testable import Qwen4Core

/// Test fixtures cut from the real unsloth/Qwen4-35B-A3B-GGUF files by
/// tools/make_fixtures.py (pinned HF revision, see manifest.json).
enum Fixtures {
    static let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("Fixtures")

    static let quants = ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XS", "UD-IQ3_S", "UD-Q4_K_M"]

    /// Exact byte sizes of split 1 from the Hugging Face tree API at revision
    /// 252c8a4e. Hard-coded here (not read from the manifest) on purpose.
    static let mainFileSize: [String: UInt64] = [
        "UD-IQ1_S": 9_752_076_384,
        "UD-IQ1_M": 10_825_818_208,
        "UD-IQ2_XS": 12_954_108_000,
        "UD-IQ3_S": 18_288_935_008,
        "UD-Q4_K_M": 23_664_328_800,
    ]
    static let engramFileSize: UInt64 = 11_520_258_240

    static func bytes(_ name: String) throws -> [UInt8] {
        [UInt8](try Data(contentsOf: dir.appendingPathComponent(name)))
    }

    static func json(_ name: String) throws -> [String: Any] {
        let d = try Data(contentsOf: dir.appendingPathComponent(name))
        return try JSONSerialization.jsonObject(with: d) as! [String: Any]
    }

    static func header(_ quant: String) throws -> GGUFHeader {
        try GGUFHeader.parse(bytes("\(quant).header.gguf"))
    }

    static func inventory(_ quant: String) throws -> ModelInventory {
        try ModelInventory(header: header(quant))
    }

    static func engram(config: Qwen4Config) throws -> EngramTable {
        try EngramTable(header: GGUFHeader.parse(bytes("engram.header.gguf")), config: config, mainTensorCount: 911)
    }

    static var manifest: [String: Any] { get throws { try json("manifest.json") } }
}

func doubles(_ any: Any?) -> [Double] { (any as! [Any]).map { ($0 as! NSNumber).doubleValue } }
func floats(_ any: Any?) -> [Float] { doubles(any).map(Float.init) }
func ints(_ any: Any?) -> [Int] { (any as! [Any]).map { ($0 as! NSNumber).intValue } }
