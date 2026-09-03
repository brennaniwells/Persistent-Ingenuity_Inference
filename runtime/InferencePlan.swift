import Foundation

/// Architecture-agnostic execution metadata for the first decoder-only path.
/// This is a planning object, not yet a GPU executor. It prevents individual
/// runtime components from inventing inconsistent tensor dimensions.
struct InferencePlan: Sendable, Equatable {
    let config: ModelConfig
    let qkvDimension: Int
    let kvCache: KVCacheConfiguration

    init(config: ModelConfig) throws {
        guard config.numAttentionHeads % config.numKeyValueHeads == 0 else {
            throw InferencePlanError.invalid("attention heads must divide evenly into KV heads")
        }
        let qkv = config.qkvDimension
        guard qkv > 0 else { throw InferencePlanError.invalid("QKV dimension must be positive") }

        self.config = config
        self.qkvDimension = qkv
        self.kvCache = try KVCacheConfiguration(
            layerCount: config.numLayers,
            keyHeads: config.numKeyValueHeads,
            valueHeads: config.numKeyValueHeads,
            headDimension: config.headDimension,
            maxSequenceLength: config.maxPositionEmbeddings
        )
    }

    var kvGrouping: Int {
        config.numAttentionHeads / config.numKeyValueHeads
    }
}

enum InferencePlanError: Error, CustomStringConvertible {
    case invalid(String)
    var description: String { "Inference plan is invalid: \(\(String(describing: self).split(separator: ":", maxSplits: 1).dropFirst().joined(separator: ":").trimmingCharacters(in: .whitespaces)))" }
}
