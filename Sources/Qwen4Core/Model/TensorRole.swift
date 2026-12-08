/// What a tensor is for, which decides where it lives (RAM or flash).
public enum TensorRole: String, CaseIterable, Sendable, Codable {
    case routedExpert = "routed_expert"       // *_exps: 256 experts per layer, 8 used per token
    case sharedExpert = "shared_expert"       // *_shexp: always used
    case router                               // ffn_gate_inp: expert logits
    case deltaNet = "deltanet"                // Gated DeltaNet (linear attention) layers
    case attention                            // Qwen Sparse Attention layers + indexer
    case hyperConnection = "hyper_connection" // hc_*: 4-stream gated residual
    case pleModule = "ple_module"             // PLE (Engram) projection weights, small
    case tokenEmbedding = "token_embedding"
    case outputHead = "output_head"
    case mtp                                  // multi-token-prediction layer (optional)
    case engramTable = "engram_table"         // per_layer_token_embd: the 20B n-gram table

    /// Classify by GGUF tensor name. `mainLayers` = block_count - nextn layers;
    /// any `blk.N.` with N >= mainLayers belongs to the MTP head.
    public static func classify(_ name: String, mainLayers: Int) throws -> TensorRole {
        if name.hasPrefix("blk.") {
            let rest = name.dropFirst(4)
            if let dot = rest.firstIndex(of: "."), let n = Int(rest[..<dot]), n >= mainLayers { return .mtp }
        }
        switch name {
        case "per_layer_token_embd.weight": return .engramTable
        case "token_embd.weight": return .tokenEmbedding
        case "output.weight": return .outputHead
        default: break
        }
        if name.hasPrefix("output_hc_") || name.contains(".hc_") { return .hyperConnection }
        if name.hasSuffix("_exps.weight") { return .routedExpert }
        if name.contains("_shexp.") { return .sharedExpert }
        if name.hasSuffix(".ffn_gate_inp.weight") { return .router }
        if name.contains(".attn_qkv_gate.") || name.contains(".ssm_") { return .deltaNet }
        for s in [".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
                  ".attn_q_norm.weight", ".attn_k_norm.weight"] where name.hasSuffix(s) { return .attention }
        if name.contains(".indexer.") { return .attention }
        if name.contains(".ple_") { return .pleModule }
        throw ModelError.unclassifiedTensor(name)
    }
}

public enum ModelError: Error, Equatable, CustomStringConvertible {
    case unclassifiedTensor(String)
    case missingTensor(String)
    case inconsistent(String)
    case notEngramSplit(String)
    public var description: String {
        switch self {
        case .unclassifiedTensor(let n): return "unclassified tensor \(n)"
        case .missingTensor(let n): return "missing tensor \(n)"
        case .inconsistent(let s): return "inconsistent model: \(s)"
        case .notEngramSplit(let s): return "not an Engram split: \(s)"
        }
    }
}
