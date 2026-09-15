import Foundation

/// Concrete, validated batch-1 decode schedule.
///
/// This object deliberately contains no Metal objects. It is the bridge between
/// model loading and command encoding: every tensor role, activation size, and
/// sequence transition required by one decode token is fixed before a command
/// buffer is submitted.
struct DecodeExecutionPlan: Sendable, Equatable {
    struct Layer: Sendable, Equatable {
        let index: Int
        let hidden: Int
        let qkv: Int
        let attentionOutput: Int
        let intermediate: Int
        let headDimension: Int
        let attentionHeads: Int
        let kvHeads: Int
        let kvGroupSize: Int

        var qElements: Int { attentionHeads * headDimension }
        var kvElements: Int { kvHeads * headDimension }
    }

    let model: InferencePlan
    let layers: [Layer]
    let hidden: Int
    let qkv: Int
    let vocab: Int
    let maxSequenceLength: Int

    init(config: ModelConfig) throws {
        let inference = try InferencePlan(config: config)
        guard config.hiddenSize > 0,
              config.intermediateSize > 0,
              config.vocabSize > 0,
              config.numLayers > 0 else {
            throw DecodeExecutionPlanError.invalid("model dimensions must be positive")
        }
        guard config.headDimension * config.numAttentionHeads == config.hiddenSize else {
            throw DecodeExecutionPlanError.invalid("attention heads × head dimension must equal hidden size")
        }
        guard config.numAttentionHeads % config.numKeyValueHeads == 0 else {
            throw DecodeExecutionPlanError.invalid("attention heads must divide evenly into KV heads")
        }
        guard config.maxPositionEmbeddings > 0 else {
            throw DecodeExecutionPlanError.invalid("maximum sequence length must be positive")
        }

        self.model = inference
        self.hidden = config.hiddenSize
        self.qkv = config.qkvDimension
        self.vocab = config.vocabSize
        self.maxSequenceLength = config.maxPositionEmbeddings

        let group = config.numAttentionHeads / config.numKeyValueHeads
        self.layers = (0..<config.numLayers).map { index in
            Layer(
                index: index,
                hidden: config.hiddenSize,
                qkv: config.qkvDimension,
                attentionOutput: config.hiddenSize,
                intermediate: config.intermediateSize,
                headDimension: config.headDimension,
                attentionHeads: config.numAttentionHeads,
                kvHeads: config.numKeyValueHeads,
                kvGroupSize: group
            )
        }
    }

    /// Validates that every layer has the complete set of tensors needed by the
    /// current decode schedule. This runs before any GPU command is submitted,
    /// turning missing or incompatible weights into deterministic load errors.
    func validateWeights(_ weights: ModelWeights) throws {
        _ = try weights.buffer(for: .embedding)
        _ = try weights.buffer(for: .finalNorm)
        if !weights.config.tieWordEmbeddings {
            _ = try weights.buffer(for: .lmHead)
        }

        for layer in layers {
            let roles: [WeightRole] = [
                .inputNorm,
                .qProjection,
                .kProjection,
                .vProjection,
                .outputProjection,
                .postAttentionNorm,
                .gateProjection,
                .upProjection,
                .downProjection
            ]
            for role in roles {
                _ = try weights.layerBuffer(for: role, layer: layer.index)
            }
        }
    }

    /// Number of Float16 elements needed by the reusable activation arena.
    /// The arena is intentionally conservative for the first executor: one
    /// hidden vector, one fused QKV vector, one attention vector, and one MLP
    /// intermediate vector can coexist during command encoding.
    var activationArenaElements: Int {
        max(hidden + qkv + hidden + model.config.intermediateSize,
            qkv + hidden + model.config.intermediateSize)
    }

    /// Validates a requested decode position without mutating generation state.
    func validatePosition(_ position: Int) throws {
        guard position >= 0 && position < maxSequenceLength else {
            throw DecodeExecutionPlanError.invalidPosition(position, maxSequenceLength)
        }
    }
}

enum DecodeExecutionPlanError: Error, CustomStringConvertible, Equatable {
    case invalid(String)
    case invalidPosition(Int, Int)

    var description: String {
        switch self {
        case .invalid(let reason):
            return "Decode execution plan is invalid: \(reason)"
        case .invalidPosition(let position, let maximum):
            return "Decode position \(position) is outside context [0, \(maximum - 1)]"
        }
    }
}
