/// Little-endian cursor over a byte buffer. Every read is bounds-checked and
/// throws `GGUFError.truncated` so a header prefix can be parsed incrementally.
public struct ByteReader {
    public let bytes: [UInt8]
    public private(set) var position: Int

    public init(_ bytes: [UInt8], position: Int = 0) {
        self.bytes = bytes
        self.position = position
    }

    public var remaining: Int { bytes.count - position }

    @inline(__always)
    private mutating func need(_ n: Int) throws {
        guard n >= 0, position + n <= bytes.count else {
            throw GGUFError.truncated(needed: position + n, available: bytes.count)
        }
    }

    public mutating func readBytes(_ n: Int) throws -> ArraySlice<UInt8> {
        try need(n)
        defer { position += n }
        return bytes[position..<position + n]
    }

    public mutating func skip(_ n: Int) throws {
        try need(n)
        position += n
    }

    public mutating func read<T: FixedWidthInteger>(_: T.Type) throws -> T {
        let size = MemoryLayout<T>.size
        try need(size)
        var v: T = 0
        for i in 0..<size {
            v |= T(truncatingIfNeeded: bytes[position + i]) << (8 * i)
        }
        position += size
        return v
    }

    public mutating func readF32() throws -> Float { Float(bitPattern: try read(UInt32.self)) }
    public mutating func readF64() throws -> Double { Double(bitPattern: try read(UInt64.self)) }

    public mutating func readString() throws -> String {
        let n = try read(UInt64.self)
        guard n <= UInt64(Int.max) else { throw GGUFError.malformed("string length \(n)") }
        let raw = try readBytes(Int(n))
        guard let s = String(validating: raw, as: UTF8.self) else {
            throw GGUFError.malformed("invalid UTF-8 string at \(position - Int(n))")
        }
        return s
    }
}
