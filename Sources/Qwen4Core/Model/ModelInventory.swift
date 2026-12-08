/// Every tensor of the main split, classified and checked against the config.
/// This is the input to the memory planner and to the expert streamer.
public struct ModelInventory: Sendable {
    public struct ExpertTensor: Sendable, Equatable {
        public let tensor: TensorInfo
        /// Bytes of one expert's slice. Expert e lives at
        /// `absoluteOffset + e * bytesPerExpert`, contiguous.
        public let bytesPerExpert: UInt64
        public let absoluteOffset: UInt64
        public func offset(ofExpert e: Int) -> UInt64 { absoluteOffset + UInt64(e) * bytesPerExpert }
    }

    public struct Layer: Sendable {
        public let index: Int
        public let kind: Qwen4Config.LayerKind
        public let gateExperts: ExpertTensor
        public let upExperts: ExpertTensor
        public let downExperts: ExpertTensor
        public let hasSharedExpert: Bool
        public var routedBytesPerExpert: UInt64 {
            gateExperts.bytesPerExpert + upExperts.bytesPerExpert + downExperts.bytesPerExpert
        }
    }

    public let config: Qwen4Config
    public let header: GGUFHeader
    public let roles: [String: TensorRole]
    public let bytesByRole: [TensorRole: UInt64]
    public let elementsByRole: [TensorRole: UInt64]
    public let layers: [Layer]
    public let vocabSize: Int
    public let embeddingRowBytes: UInt64

    public init(header: GGUFHeader) throws {
        let cfg = try Qwen4Config(header: header)
        config = cfg
        self.header = header
        var roles: [String: TensorRole] = [:]
        var bytes: [TensorRole: UInt64] = [:]
        var elems: [TensorRole: UInt64] = [:]
        for r in TensorRole.allCases { bytes[r] = 0; elems[r] = 0 }
        for t in header.tensors {
            let r = try TensorRole.classify(t.name, mainLayers: cfg.mainLayers)
            guard r != .engramTable else {
                throw ModelError.inconsistent("Engram table found inside the main split; expected it in split 2")
            }
            roles[t.name] = r
            bytes[r, default: 0] += t.byteCount
            elems[r, default: 0] += t.elementCount
        }
        self.roles = roles
        bytesByRole = bytes
        elementsByRole = elems

        func need(_ n: String) throws -> TensorInfo {
            guard let t = header.tensor(named: n) else { throw ModelError.missingTensor(n) }
            return t
        }
        func experts(_ n: String, rows: UInt64, cols: UInt64) throws -> ExpertTensor {
            let t = try need(n)
            guard t.dims == [rows, cols, UInt64(cfg.expertCount)] else {
                throw ModelError.inconsistent("\(n) dims \(t.dims), expected [\(rows), \(cols), \(cfg.expertCount)]")
            }
            guard t.byteCount % UInt64(cfg.expertCount) == 0 else { throw ModelError.inconsistent("\(n) not divisible by expert count") }
            return ExpertTensor(tensor: t, bytesPerExpert: t.byteCount / UInt64(cfg.expertCount),
                                absoluteOffset: header.absoluteOffset(of: t))
        }

        let H = UInt64(cfg.hidden), F = UInt64(cfg.expertFFN)
        var layers: [Layer] = []
        for i in 0..<cfg.mainLayers {
            let b = "blk.\(i)."
            let kind = cfg.layerKinds[i]
            let router = try need(b + "ffn_gate_inp.weight")
            guard router.dims == [H, UInt64(cfg.expertCount)] else { throw ModelError.inconsistent("\(router.name) dims \(router.dims)") }
            switch kind {
            case .gatedDeltaNet:
                for n in ["attn_qkv_gate.weight", "ssm_out.weight", "ssm_a", "ssm_beta_alpha.weight",
                          "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight"] { _ = try need(b + n) }
                let conv = try need(b + "ssm_conv1d.weight")
                let channels = UInt64(cfg.ssmInnerSize + 2 * cfg.ssmGroupCount * cfg.ssmStateSize)
                guard conv.dims == [UInt64(cfg.ssmConvKernel), channels] else {
                    throw ModelError.inconsistent("\(conv.name) dims \(conv.dims), expected [\(cfg.ssmConvKernel), \(channels)]")
                }
                let a = try need(b + "ssm_a")
                guard a.dims == [UInt64(cfg.ssmTimeStepRank)] else { throw ModelError.inconsistent("\(a.name) dims \(a.dims)") }
            case .sparseAttention:
                for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                          "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"] {
                    _ = try need(b + n)
                }
                let k = try need(b + "attn_k.weight")
                guard k.dims == [H, UInt64(cfg.attentionKVHeads * cfg.keyLength)] else {
                    throw ModelError.inconsistent("\(k.name) dims \(k.dims)")
                }
            }
            let shared = header.tensor(named: b + "ffn_up_shexp.weight") != nil
            if shared {
                for n in ["ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"] { _ = try need(b + n) }
            }
            layers.append(Layer(index: i, kind: kind,
                                gateExperts: try experts(b + "ffn_gate_exps.weight", rows: H, cols: F),
                                upExperts: try experts(b + "ffn_up_exps.weight", rows: H, cols: F),
                                downExperts: try experts(b + "ffn_down_exps.weight", rows: F, cols: H),
                                hasSharedExpert: shared))
        }
        self.layers = layers

        let emb = try need("token_embd.weight")
        let out = try need("output.weight")
        guard emb.dims.count == 2, emb.dims[0] == H, out.dims == emb.dims else {
            throw ModelError.inconsistent("token_embd \(emb.dims) / output \(out.dims)")
        }
        vocabSize = Int(emb.dims[1])
        embeddingRowBytes = emb.byteCount / emb.dims[1]
        if let n = header["tokenizer.ggml.tokens"]?.array?.count, n != vocabSize {
            throw ModelError.inconsistent("tokenizer has \(n) tokens, embedding has \(vocabSize) rows")
        }
    }

    public func bytes(_ r: TensorRole) -> UInt64 { bytesByRole[r] ?? 0 }
    public func elements(_ r: TensorRole) -> UInt64 { elementsByRole[r] ?? 0 }

    /// Weights read in full for every decoded token (everything except routed
    /// experts, the token embedding (one row is read), MTP and the Engram table).
    public static let denseRoles: [TensorRole] = [.sharedExpert, .router, .deltaNet, .attention,
                                                  .hyperConnection, .pleModule, .outputHead]
    public var denseBytes: UInt64 { Self.denseRoles.reduce(0) { $0 + bytes($1) } }
    public var denseElements: UInt64 { Self.denseRoles.reduce(0) { $0 + elements($1) } }

    /// Routed-expert bytes one token touches: k experts in every main layer.
    public var routedBytesPerToken: UInt64 {
        layers.reduce(0) { $0 + $1.routedBytesPerExpert } * UInt64(config.expertsPerToken)
    }
    public var maxRoutedBytesPerExpert: UInt64 { layers.map(\.routedBytesPerExpert).max() ?? 0 }
}

/// The Engram (PLE n-gram) table, stored alone in the second split file.
public struct EngramTable: Sendable, Equatable {
    public let tensor: TensorInfo
    public let dataOffset: UInt64
    public let rows: UInt64
    public let rowBytes: UInt64
    public var type: GGMLType { tensor.type }
    public var isQuantized: Bool { !tensor.type.isUnquantized }
    public var byteCount: UInt64 { tensor.byteCount }

    /// Absolute file offset of a row.
    public func offset(ofRow row: UInt64) -> UInt64 { dataOffset + row * rowBytes }

    /// Detect and validate the Engram split. `mainTensorCount` is the tensor
    /// count of split 1 (split.tensors.count must equal it + 1).
    public init(header h: GGUFHeader, config: Qwen4Config, mainTensorCount: Int? = nil) throws {
        guard h["split.count"]?.int == 2 else { throw ModelError.notEngramSplit("split.count != 2") }
        guard h["split.no"]?.int == 1 else { throw ModelError.notEngramSplit("split.no != 1 (second file, 0-based)") }
        if let n = mainTensorCount, let total = h["split.tensors.count"]?.int, Int(total) != n + 1 {
            throw ModelError.notEngramSplit("split.tensors.count \(total) != \(n) + 1")
        }
        guard h.tensors.count == 1, let t = h.tensors.first, t.name == "per_layer_token_embd.weight" else {
            throw ModelError.notEngramSplit("expected exactly per_layer_token_embd.weight, got \(h.tensors.map(\.name))")
        }
        guard t.dims.count == 2, t.dims[0] == UInt64(config.ple.rowWidth) else {
            throw ModelError.notEngramSplit("dims \(t.dims), row width should be \(config.ple.rowWidth)")
        }
        guard t.dims[1] >= config.ple.addressedRows else {
            throw ModelError.notEngramSplit("\(t.dims[1]) rows < \(config.ple.addressedRows) addressed by the hash heads")
        }
        tensor = t
        dataOffset = h.absoluteOffset(of: t)
        rows = t.dims[1]
        rowBytes = t.byteCount / t.dims[1]
    }
}
