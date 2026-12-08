/// Hyperparameters of a Qwen4 MoE checkpoint (`general.architecture = qwen4exp`),
/// read from GGUF metadata. Every required key is checked; a missing or
/// inconsistent key throws instead of guessing.
public struct Qwen4Config: Equatable, Sendable {
    public enum LayerKind: String, Sendable { case gatedDeltaNet, sparseAttention }

    public let architecture: String
    public let blockCount: Int              // includes MTP (nextn) layers
    public let mtpLayers: Int
    public var mainLayers: Int { blockCount - mtpLayers }
    public let hidden: Int
    public let layerKinds: [LayerKind]      // main layers only
    public let fullAttentionInterval: Int
    // MoE
    public let expertCount: Int
    public let expertsPerToken: Int
    public let expertFFN: Int
    public let sharedExpertFFN: Int
    // Gated DeltaNet
    public let ssmConvKernel: Int
    public let ssmStateSize: Int            // head_k_dim
    public let ssmGroupCount: Int           // QK heads
    public let ssmTimeStepRank: Int         // V heads
    public let ssmInnerSize: Int            // V heads * head_v_dim
    public var deltaNetHeadVDim: Int { ssmInnerSize / ssmTimeStepRank }
    // Sparse attention
    public let attentionHeads: Int
    public let attentionKVHeads: Int
    public let keyLength: Int
    public let valueLength: Int
    public let indexerHeads: Int
    public let indexerKeyLength: Int
    public let indexerTopK: Int
    public let compressRatio: Int
    // Hyper-connections
    public let hyperConnections: Int
    // PLE n-gram table ("Engram")
    public let ple: PLEConfig
    public let rmsEps: Double

    public var deltaNetLayerCount: Int { layerKinds.filter { $0 == .gatedDeltaNet }.count }
    public var attentionLayerCount: Int { layerKinds.filter { $0 == .sparseAttention }.count }

    public init(header h: GGUFHeader) throws {
        guard let arch = h["general.architecture"]?.string else { throw ConfigError.missing("general.architecture") }
        guard arch == "qwen4exp" else { throw ConfigError.unsupportedArchitecture(arch) }
        architecture = arch
        let p = arch + "."
        func int(_ k: String) throws -> Int {
            guard let v = h[p + k]?.int else { throw ConfigError.missing(p + k) }
            return Int(v)
        }
        func ints(_ k: String) throws -> [Int64] {
            guard let a = h[p + k]?.array else { throw ConfigError.missing(p + k) }
            return try a.map { guard let i = $0.int else { throw ConfigError.invalid(p + k, "non-integer element") }; return i }
        }
        func uints(_ k: String) throws -> [UInt64] {
            guard let a = h[p + k]?.array else { throw ConfigError.missing(p + k) }
            return try a.map { guard let i = $0.uint64 else { throw ConfigError.invalid(p + k, "non-integer element") }; return i }
        }
        blockCount = try int("block_count")
        mtpLayers = try int("nextn_predict_layers")
        hidden = try int("embedding_length")
        fullAttentionInterval = try int("full_attention_interval")
        expertCount = try int("expert_count")
        expertsPerToken = try int("expert_used_count")
        expertFFN = try int("expert_feed_forward_length")
        sharedExpertFFN = try int("expert_shared_feed_forward_length")
        ssmConvKernel = try int("ssm.conv_kernel")
        ssmStateSize = try int("ssm.state_size")
        ssmGroupCount = try int("ssm.group_count")
        ssmTimeStepRank = try int("ssm.time_step_rank")
        ssmInnerSize = try int("ssm.inner_size")
        attentionHeads = try int("attention.head_count")
        attentionKVHeads = try int("attention.head_count_kv")
        keyLength = try int("attention.key_length")
        valueLength = try int("attention.value_length")
        indexerHeads = try int("attention.indexer.head_count")
        indexerKeyLength = try int("attention.indexer.key_length")
        indexerTopK = try int("attention.indexer.top_k")
        hyperConnections = try int("hyper_connection.count")
        rmsEps = h[p + "attention.layer_norm_rms_epsilon"]?.double ?? 1e-6

        guard let rec = h[p + "attention.recurrent_layers"]?.array, rec.count == blockCount else {
            throw ConfigError.invalid(p + "attention.recurrent_layers", "missing or length != block_count")
        }
        let main = blockCount - mtpLayers
        guard main > 0, mtpLayers >= 0 else { throw ConfigError.invalid(p + "nextn_predict_layers", "\(mtpLayers)") }
        layerKinds = try rec.prefix(main).map {
            guard let b = $0.bool else { throw ConfigError.invalid(p + "attention.recurrent_layers", "non-bool") }
            return b ? .gatedDeltaNet : .sparseAttention
        }
        // Layout check: every `full_attention_interval`-th layer is sparse attention.
        for (i, k) in layerKinds.enumerated() {
            let expectAttn = (i + 1) % fullAttentionInterval == 0
            guard (k == .sparseAttention) == expectAttn else {
                throw ConfigError.invalid(p + "attention.recurrent_layers", "layer \(i) kind \(k) breaks interval \(fullAttentionInterval)")
            }
        }
        let ratios = try ints("attention.compress_ratios").prefix(main)
        let attnRatios = Set(zip(layerKinds, ratios).filter { $0.0 == .sparseAttention }.map { $0.1 })
        guard attnRatios.count == 1, let r = attnRatios.first, r > 0 else {
            throw ConfigError.invalid(p + "attention.compress_ratios", "expected one ratio for all attention layers, got \(attnRatios)")
        }
        compressRatio = Int(r)
        guard ssmInnerSize % ssmTimeStepRank == 0, ssmTimeStepRank % ssmGroupCount == 0 else {
            throw ConfigError.invalid(p + "ssm", "inner \(ssmInnerSize) / v heads \(ssmTimeStepRank) / qk heads \(ssmGroupCount)")
        }
        guard expertsPerToken > 0, expertsPerToken <= expertCount else {
            throw ConfigError.invalid(p + "expert_used_count", "\(expertsPerToken) of \(expertCount)")
        }

        let pleLayers = try ints("ple.layers").map(Int.init)
        let ngram = try int("ple.ngram_size")
        let perGram = try int("ple.heads_per_ngram")
        let heads = (ngram - 1) * perGram
        let offsets = try uints("ple.head_offsets")
        let vocab = try uints("ple.head_vocab_sizes")
        let mult = try uints("ple.layer_multipliers")
        guard pleLayers.count == 1 else { throw ConfigError.invalid(p + "ple.layers", "only one PLE layer is supported (llama.cpp has the same limit)") }
        guard ngram >= 2, offsets.count == heads, vocab.count == heads, mult.count == ngram else {
            throw ConfigError.invalid(p + "ple", "ngram \(ngram) heads \(heads) offsets \(offsets.count) vocab \(vocab.count) mult \(mult.count)")
        }
        guard layerKinds.indices.contains(pleLayers[0]), layerKinds[pleLayers[0]] == .gatedDeltaNet else {
            throw ConfigError.invalid(p + "ple.layers", "PLE layer must be a DeltaNet layer (llama.cpp requirement)")
        }
        ple = PLEConfig(layer: pleLayers[0], ngramSize: ngram, headsPerNgram: perGram,
                        headOffsets: offsets, headVocabSizes: vocab, multipliers: mult,
                        eosToken: try int("ple.eos_token_id"),
                        imageToken: h[p + "ple.image_token_id"]?.int.map(Int.init),
                        rowWidth: try int("embedding_length_per_layer_input"))
    }
}

public struct PLEConfig: Equatable, Sendable {
    public let layer: Int
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let headOffsets: [UInt64]
    public let headVocabSizes: [UInt64]
    public let multipliers: [UInt64]
    public let eosToken: Int
    public let imageToken: Int?
    /// Values per table row (embedding_length_per_layer_input).
    public let rowWidth: Int
    /// Rows gathered per token: (ngram_size - 1) * heads_per_ngram.
    public var rowsPerToken: Int { (ngramSize - 1) * headsPerNgram }
    /// Rows the head ranges address (the table may be padded beyond this).
    public var addressedRows: UInt64 { zip(headOffsets, headVocabSizes).map { $0 + $1 }.max() ?? 0 }
}

public enum ConfigError: Error, Equatable, CustomStringConvertible {
    case missing(String)
    case invalid(String, String)
    case unsupportedArchitecture(String)
    public var description: String {
        switch self {
        case .missing(let k): return "missing GGUF key \(k)"
        case .invalid(let k, let why): return "invalid \(k): \(why)"
        case .unsupportedArchitecture(let a): return "unsupported architecture \(a) (expected qwen4exp)"
        }
    }
}
