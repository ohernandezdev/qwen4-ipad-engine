/// Row indices of the Engram (PLE n-gram) table that each token gathers.
///
/// Port of `llm_graph_input_qwen4exp_ple::set_input` in llama.cpp
/// (src/models/qwen4exp.cpp, PR #33626):
///   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1])   (uint64, wrapping)
///   row     = mixed_n % vocab[h] + offset[h]
/// for n = 2...ngram_size and heads_per_ngram heads per n. An EOS in the window
/// (or a missing predecessor) replaces itself and everything older with EOS;
/// the token's own EOS does not cut its context.
public struct EngramIndexer: Sendable {
    public let ple: PLEConfig

    public init(_ ple: PLEConfig) { self.ple = ple }

    /// Rows for one token given its predecessors, oldest first. Missing
    /// predecessors (sequence start) are passed as fewer elements.
    public func rows(token: Int, predecessors: ArraySlice<Int>) -> [UInt32] {
        let nGram = ple.ngramSize
        var ctx = [UInt64](repeating: 0, count: nGram)
        ctx[0] = UInt64(token)
        var cut = false
        for s in 1..<nGram {
            let idx = predecessors.endIndex - s
            let t: Int = (!cut && idx >= predecessors.startIndex) ? predecessors[idx] : -1
            cut = cut || t < 0 || t == ple.eosToken
            ctx[s] = UInt64(cut ? ple.eosToken : t)
        }
        var out = [UInt32]()
        out.reserveCapacity(ple.rowsPerToken)
        for n in 2...nGram {
            var mixed = ctx[0] &* ple.multipliers[0]
            for j in 1..<n { mixed ^= ctx[j] &* ple.multipliers[j] }
            let base = (n - 2) * ple.headsPerNgram
            for g in 0..<ple.headsPerNgram {
                let h = base + g
                out.append(UInt32(mixed % ple.headVocabSizes[h] + ple.headOffsets[h]))
            }
        }
        return out
    }

    /// Rows for every position of a sequence (one EOS-free context per call).
    public func rows(sequence: [Int]) -> [[UInt32]] {
        sequence.indices.map { i in
            rows(token: sequence[i], predecessors: sequence[max(0, i - (ple.ngramSize - 1))..<i])
        }
    }
}
