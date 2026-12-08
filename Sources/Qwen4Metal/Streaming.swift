#if canImport(Metal)
import Foundation
import Metal
import Qwen4Core

/// pread-based reader that bypasses the unified buffer cache (F_NOCACHE), so
/// streamed weights do not grow the app's memory footprint.
public final class FlashFile {
    public let fd: Int32
    public let size: UInt64

    public init(path: String) throws {
        fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw MetalBackendError.io("open \(path): errno \(errno)") }
        _ = fcntl(fd, F_NOCACHE, 1)
        var st = stat()
        fstat(fd, &st)
        size = UInt64(st.st_size)
    }
    deinit { close(fd) }

    /// Reads `length` bytes at `offset` into `dst`; throws on short reads.
    public func read(into dst: UnsafeMutableRawPointer, offset: UInt64, length: Int) throws {
        var done = 0
        while done < length {
            let n = pread(fd, dst + done, length - done, off_t(offset) + off_t(done))
            guard n > 0 else { throw MetalBackendError.io("pread at \(offset): \(n), errno \(errno)") }
            done += n
        }
    }
}

/// Streams the routed experts of one layer (8 experts x gate/up/down) from the
/// main GGUF into a staging slot with concurrent preads: 24 reads per layer.
/// An optional LRU cache keeps hot experts in a resident pool.
public final class ExpertStreamer {
    public struct Placement { public let gate: Int; public let up: Int; public let down: Int }  // offsets in slot

    let file: FlashFile
    let model: ModelInventory
    let ring: StagingRing
    public private(set) var bytesRead: UInt64 = 0

    public init(file: FlashFile, model: ModelInventory, device: MTLDevice) throws {
        self.file = file
        self.model = model
        let slot = Int(model.maxRoutedBytesPerExpert) * model.config.expertsPerToken
        ring = try StagingRing(device: device, slotBytes: slot)
    }

    /// Loads `experts` of `layer`; returns the slot and where each expert's
    /// three matrices landed in it.
    public func load(layer: Int, experts: [Int]) throws -> (MTLBuffer, [Placement]) {
        let L = model.layers[layer]
        let slot = ring.next()
        let base = slot.contents()
        var jobs: [(UInt64, Int, Int)] = []      // (file offset, length, slot offset)
        var placements: [Placement] = []
        var cursor = 0
        for e in experts {
            let g = cursor; cursor += Int(L.gateExperts.bytesPerExpert)
            let u = cursor; cursor += Int(L.upExperts.bytesPerExpert)
            let d = cursor; cursor += Int(L.downExperts.bytesPerExpert)
            jobs.append((L.gateExperts.offset(ofExpert: e), Int(L.gateExperts.bytesPerExpert), g))
            jobs.append((L.upExperts.offset(ofExpert: e), Int(L.upExperts.bytesPerExpert), u))
            jobs.append((L.downExperts.offset(ofExpert: e), Int(L.downExperts.bytesPerExpert), d))
            placements.append(Placement(gate: g, up: u, down: d))
        }
        precondition(cursor <= slot.length)
        var firstError: Error?
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
            let (off, len, at) = jobs[i]
            do { try file.read(into: base + at, offset: off, length: len) }
            catch { lock.lock(); firstError = firstError ?? error; lock.unlock() }
        }
        if let e = firstError { throw e }
        bytesRead += UInt64(cursor)
        return (slot, placements)
    }
}

/// Gathers the 16 Engram rows of a token from the second split (72 B each for
/// the IQ4_NL table) into a staging buffer; `engram_dequant_iq4_nl` expands them.
public final class EngramStreamer {
    let file: FlashFile
    let table: EngramTable
    let indexer: EngramIndexer
    public let staging: MTLBuffer

    public init(file: FlashFile, table: EngramTable, ple: PLEConfig, device: MTLDevice) throws {
        self.file = file
        self.table = table
        indexer = EngramIndexer(ple)
        guard let b = device.makeBuffer(length: Int(table.rowBytes) * ple.rowsPerToken, options: .storageModeShared) else {
            throw MetalBackendError.io("engram staging")
        }
        staging = b
    }

    public func gather(token: Int, predecessors: ArraySlice<Int>) throws -> [UInt32] {
        let rows = indexer.rows(token: token, predecessors: predecessors)
        let rb = Int(table.rowBytes)
        let base = staging.contents()
        var firstError: Error?
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: rows.count) { i in
            do { try file.read(into: base + i * rb, offset: table.offset(ofRow: UInt64(rows[i])), length: rb) }
            catch { lock.lock(); firstError = firstError ?? error; lock.unlock() }
        }
        if let e = firstError { throw e }
        return rows
    }
}
#endif
