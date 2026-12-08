/// IEEE 754 binary16 -> Float, without relying on `Float16` (unavailable on
/// some Swift targets).
@inline(__always)
public func halfToFloat(_ h: UInt16) -> Float {
    let sign = UInt32(h >> 15) << 31
    let exp = Int((h >> 10) & 0x1f)
    let mant = UInt32(h & 0x3ff)
    if exp == 0 {
        if mant == 0 { return Float(bitPattern: sign) }
        // subnormal
        return (sign != 0 ? -1 : 1) * Float(mant) * 0x1p-24
    }
    if exp == 31 { return Float(bitPattern: sign | 0x7f80_0000 | (mant << 13)) }
    return Float(bitPattern: sign | UInt32(exp - 15 + 127) << 23 | mant << 13)
}

public enum Dequant {
    /// ggml kvalues_iq4nl (ggml-common.h)
    public static let iq4nlValues: [Int8] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

    /// Dequantize IQ4_NL blocks (32 values, 18 bytes: fp16 d + 16 nibble bytes).
    /// Matches ggml `dequantize_row_iq4_nl`: y[j] = d*kv[q[j]&15], y[j+16] = d*kv[q[j]>>4].
    public static func iq4nl(_ bytes: ArraySlice<UInt8>, into out: inout [Float]) throws {
        guard bytes.count % 18 == 0 else { throw GGUFError.malformed("IQ4_NL length \(bytes.count) not a multiple of 18") }
        out.removeAll(keepingCapacity: true)
        out.reserveCapacity(bytes.count / 18 * 32)
        var b = bytes.startIndex
        var lo = [Float](repeating: 0, count: 16), hi = lo
        while b < bytes.endIndex {
            let d = halfToFloat(UInt16(bytes[b]) | UInt16(bytes[b + 1]) << 8)
            for j in 0..<16 {
                let q = bytes[b + 2 + j]
                lo[j] = d * Float(iq4nlValues[Int(q & 0x0f)])
                hi[j] = d * Float(iq4nlValues[Int(q >> 4)])
            }
            out.append(contentsOf: lo)
            out.append(contentsOf: hi)
            b += 18
        }
    }

    public static func f32(_ bytes: ArraySlice<UInt8>) -> [Float] {
        stride(from: bytes.startIndex, to: bytes.endIndex - 3, by: 4).map { i in
            Float(bitPattern: UInt32(bytes[i]) | UInt32(bytes[i + 1]) << 8 | UInt32(bytes[i + 2]) << 16 | UInt32(bytes[i + 3]) << 24)
        }
    }
}
