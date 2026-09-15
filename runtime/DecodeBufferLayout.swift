import Foundation

/// Canonical single-token decode buffer layout shared by the Swift executor
/// and the current Metal kernels. Keeping these offsets in one place prevents
/// the host code from silently drifting away from kernel indexing.
struct DecodeBufferLayout: Sendable, Equatable {
    let hidden: Int
    let headDimension: Int
    let attentionHeads: Int
    let keyValueHeads: Int
    let sequenceLength: Int
    let intermediate: Int

    init(config: ModelConfig, sequenceLength: Int) throws {
        guard sequenceLength > 0 else {
            throw DecodeBufferLayoutError.invalid("sequence length must be positive")
        }
        guard config.numAttentionHeads > 0,
              config.numKeyValueHeads > 0,
              config.numAttentionHeads % config.numKeyValueHeads == 0 else {
            throw DecodeBufferLayoutError.invalid("attention/KV head geometry is invalid")
        }
        guard config.hiddenSize > 0, config.headDimension > 0,
              config.intermediateSize > 0 else {
            throw DecodeBufferLayoutError.invalid("model dimensions must be positive")
        }

        self.hidden = config.hiddenSize
        self.headDimension = config.headDimension
        self.attentionHeads = config.numAttentionHeads
        self.keyValueHeads = config.numKeyValueHeads
        self.sequenceLength = sequenceLength
        self.intermediate = config.intermediateSize
    }

    var qkvCount: Int {
        (attentionHeads + 2 * keyValueHeads) * headDimension
    }

    var attentionCount: Int {
        attentionHeads * headDimension
    }

    var kvCountPerLayer: Int {
        keyValueHeads * sequenceLength * headDimension
    }

    var kvGrouping: Int {
        attentionHeads / keyValueHeads
    }

    /// Returns the Q slice within the fused QKV vector.
    func qRange() -> Range<Int> {
        0..<(attentionHeads * headDimension)
    }

    /// Returns the K slice within the fused QKV vector.
    func kRange() -> Range<Int> {
        let start = attentionHeads * headDimension
        return start..<(start + keyValueHeads * headDimension)
    }

    /// Returns the V slice within the fused QKV vector.
    func vRange() -> Range<Int> {
        let start = (attentionHeads + keyValueHeads) * headDimension
        return start..<qkvCount
    }

    /// The current attention kernel's cache address for [kvHead, position, d].
    func kvOffset(head: Int, position: Int, dimension: Int) throws -> Int {
        guard head >= 0, head < keyValueHeads else {
            throw DecodeBufferLayoutError.invalid("KV head out of range: \(head)")
        }
        guard position >= 0, position < sequenceLength else {
            throw DecodeBufferLayoutError.invalid("KV position out of range: \(position)")
        }
        guard dimension >= 0, dimension < headDimension else {
            throw DecodeBufferLayoutError.invalid("head dimension out of range: \(dimension)")
        }
        return (head * sequenceLength + position) * headDimension + dimension
    }
}

enum DecodeBufferLayoutError: Error, CustomStringConvertible, Equatable {
    case invalid(String)

    var description: String {
        switch self {
        case .invalid(let reason):
            return "Decode buffer layout is invalid: \(reason)"
        }
    }
}
