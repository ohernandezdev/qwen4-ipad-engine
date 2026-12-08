#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif

public enum GGUFError: Error, Equatable, CustomStringConvertible {
    case notGGUF
    case unsupportedVersion(UInt32)
    case truncated(needed: Int, available: Int)
    case malformed(String)
    case unknownValueType(UInt32)
    case unknownTensorType(UInt32, tensor: String)
    case layout(String)
    case io(String)

    public var description: String {
        switch self {
        case .notGGUF: return "not a GGUF file (bad magic)"
        case .unsupportedVersion(let v): return "unsupported GGUF version \(v)"
        case .truncated(let n, let a): return "truncated: need \(n) bytes, have \(a)"
        case .malformed(let s): return "malformed GGUF: \(s)"
        case .unknownValueType(let t): return "unknown GGUF value type \(t)"
        case .unknownTensorType(let t, let n): return "unknown ggml type \(t) for tensor \(n)"
        case .layout(let s): return "bad tensor layout: \(s)"
        case .io(let s): return "I/O error: \(s)"
        }
    }
}

/// A GGUF metadata value. Arrays are kept whole (the tokenizer needs them).
public indirect enum GGUFValue: Equatable, Sendable {
    case u8(UInt8), i8(Int8), u16(UInt16), i16(Int16), u32(UInt32), i32(Int32)
    case u64(UInt64), i64(Int64), f32(Float), f64(Double), bool(Bool), string(String)
    case array(elementType: UInt32, [GGUFValue])

    public var int: Int64? {
        switch self {
        case .u8(let v): return Int64(v); case .i8(let v): return Int64(v)
        case .u16(let v): return Int64(v); case .i16(let v): return Int64(v)
        case .u32(let v): return Int64(v); case .i32(let v): return Int64(v)
        case .u64(let v): return v <= UInt64(Int64.max) ? Int64(v) : nil
        case .i64(let v): return v
        default: return nil
        }
    }
    public var uint64: UInt64? {
        if case .u64(let v) = self { return v }
        if let i = int, i >= 0 { return UInt64(i) }
        return nil
    }
    public var double: Double? {
        switch self {
        case .f32(let v): return Double(v); case .f64(let v): return v
        default: return int.map(Double.init)
        }
    }
    public var string: String? { if case .string(let s) = self { return s }; return nil }
    public var bool: Bool? { if case .bool(let b) = self { return b }; return nil }
    public var array: [GGUFValue]? { if case .array(_, let a) = self { return a }; return nil }
}

public struct TensorInfo: Equatable, Sendable {
    public let name: String
    public let dims: [UInt64]
    public let type: GGMLType
    /// Offset relative to the start of the tensor data section.
    public let offset: UInt64
    public let byteCount: UInt64

    public var elementCount: UInt64 { dims.reduce(1, *) }
}

/// Parsed GGUF header: KV metadata and tensor table. Tensor data is never read.
public struct GGUFHeader: Sendable {
    public let version: UInt32
    public let keys: [String]                // KV keys in file order
    public let metadata: [String: GGUFValue]
    public let tensors: [TensorInfo]
    public let alignment: UInt64
    /// Byte offset just after the last tensor info.
    public let headerEnd: Int
    /// Absolute file offset of the tensor data section.
    public let dataOffset: UInt64
    /// Bytes from `dataOffset` to the end of the last tensor.
    public let dataBytes: UInt64

    public subscript(key: String) -> GGUFValue? { metadata[key] }

    public func tensor(named name: String) -> TensorInfo? { tensors.first { $0.name == name } }

    /// Absolute file offset of a tensor's first byte.
    public func absoluteOffset(of t: TensorInfo) -> UInt64 { dataOffset + t.offset }

    /// Expected size of the complete file (data section padded to alignment is
    /// not required at the end; GGUF files end right after the last tensor).
    public var expectedFileSize: UInt64 { dataOffset + dataBytes }

    public static let magic: [UInt8] = Array("GGUF".utf8)

    /// Parse a header from a prefix of the file. Throws `.truncated` if the
    /// prefix ends before the last tensor info.
    public static func parse(_ bytes: [UInt8]) throws -> GGUFHeader {
        var r = ByteReader(bytes)
        guard Array(try r.readBytes(4)) == magic else { throw GGUFError.notGGUF }
        let version = try r.read(UInt32.self)
        guard version == 3 else { throw GGUFError.unsupportedVersion(version) }
        let nTensors = try r.read(UInt64.self)
        let nKV = try r.read(UInt64.self)
        guard nTensors < 1 << 24, nKV < 1 << 24 else { throw GGUFError.malformed("counts \(nTensors)/\(nKV)") }

        var keys: [String] = []
        var md: [String: GGUFValue] = [:]
        keys.reserveCapacity(Int(nKV))
        for _ in 0..<nKV {
            let k = try r.readString()
            let t = try r.read(UInt32.self)
            let v = try readValue(&r, type: t)
            guard md[k] == nil else { throw GGUFError.malformed("duplicate key \(k)") }
            keys.append(k)
            md[k] = v
        }

        var tensors: [TensorInfo] = []
        tensors.reserveCapacity(Int(nTensors))
        for _ in 0..<nTensors {
            let name = try r.readString()
            let nd = try r.read(UInt32.self)
            guard nd >= 1, nd <= 4 else { throw GGUFError.malformed("\(name): \(nd) dims") }
            var dims: [UInt64] = []
            for _ in 0..<nd { dims.append(try r.read(UInt64.self)) }
            let raw = try r.read(UInt32.self)
            guard let type = GGMLType(rawValue: raw) else { throw GGUFError.unknownTensorType(raw, tensor: name) }
            let off = try r.read(UInt64.self)
            tensors.append(TensorInfo(name: name, dims: dims, type: type, offset: off,
                                      byteCount: try type.byteCount(dims: dims)))
        }

        let alignment = md["general.alignment"]?.uint64 ?? 32
        guard alignment > 0, alignment & (alignment - 1) == 0 else { throw GGUFError.malformed("alignment \(alignment)") }
        let headerEnd = r.position
        let dataOffset = (UInt64(headerEnd) + alignment - 1) / alignment * alignment

        var end: UInt64 = 0
        for t in tensors.sorted(by: { $0.offset < $1.offset }) {
            guard t.offset % alignment == 0 else { throw GGUFError.layout("\(t.name) offset \(t.offset) unaligned") }
            guard t.offset >= end else { throw GGUFError.layout("\(t.name) overlaps previous tensor") }
            end = t.offset + t.byteCount
        }
        return GGUFHeader(version: version, keys: keys, metadata: md, tensors: tensors, alignment: alignment,
                          headerEnd: headerEnd, dataOffset: dataOffset, dataBytes: end)
    }

    /// Throws unless the tensor data tiles a file of exactly `fileSize` bytes.
    public func validate(fileSize: UInt64) throws {
        guard expectedFileSize == fileSize else {
            throw GGUFError.layout("tensor data ends at \(expectedFileSize), file is \(fileSize) bytes")
        }
    }

    private static func readValue(_ r: inout ByteReader, type: UInt32) throws -> GGUFValue {
        switch type {
        case 0: return .u8(try r.read(UInt8.self))
        case 1: return .i8(try r.read(Int8.self))
        case 2: return .u16(try r.read(UInt16.self))
        case 3: return .i16(try r.read(Int16.self))
        case 4: return .u32(try r.read(UInt32.self))
        case 5: return .i32(try r.read(Int32.self))
        case 6: return .f32(try r.readF32())
        case 7:
            let b = try r.read(UInt8.self)
            guard b <= 1 else { throw GGUFError.malformed("bool value \(b)") }
            return .bool(b == 1)
        case 8: return .string(try r.readString())
        case 9:
            let et = try r.read(UInt32.self)
            let n = try r.read(UInt64.self)
            guard n <= UInt64(r.remaining) else { throw GGUFError.truncated(needed: r.position + Int(min(n, 1 << 40)), available: r.bytes.count) }
            var a: [GGUFValue] = []
            a.reserveCapacity(Int(n))
            for _ in 0..<n { a.append(try readValue(&r, type: et)) }
            return .array(elementType: et, a)
        case 10: return .u64(try r.read(UInt64.self))
        case 11: return .i64(try r.read(Int64.self))
        case 12: return .f64(try r.readF64())
        default: throw GGUFError.unknownValueType(type)
        }
    }
}

/// Reads a GGUF header from a file on disk, growing the prefix until it parses.
public enum GGUFFileReader {
    public static func readHeader(path: String, initialPrefix: Int = 16 << 20,
                                  maxPrefix: Int = 256 << 20) throws -> (header: GGUFHeader, fileSize: UInt64) {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw GGUFError.io("open \(path): errno \(errno)") }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0 else { throw GGUFError.io("fstat \(path)") }
        let fileSize = UInt64(st.st_size)
        var want = min(initialPrefix, Int(fileSize))
        while true {
            var buf = [UInt8](repeating: 0, count: want)
            let got = buf.withUnsafeMutableBytes { pread(fd, $0.baseAddress, want, 0) }
            guard got == want else { throw GGUFError.io("short read \(got) of \(want)") }
            do {
                return (try GGUFHeader.parse(buf), fileSize)
            } catch GGUFError.truncated {
                guard want < Int(fileSize), want < maxPrefix else { throw GGUFError.truncated(needed: want * 2, available: want) }
                want = min(want * 2, Int(fileSize), maxPrefix)
            }
        }
    }
}
