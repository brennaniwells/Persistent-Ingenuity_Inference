import Foundation
import Metal

/// Canonical weight roles used by the first Lattice transformer runtime.
/// Aliases accommodate common Hugging Face/Llama-style SafeTensors names.
enum WeightRole: CaseIterable, Hashable {
    case embedding
    case lmHead
    case finalNorm
    case qProjection
    case kProjection
    case vProjection
    case outputProjection
    case inputNorm
    case postAttentionNorm
    case gateProjection
    case upProjection
    case downProjection
}

enum ModelWeightsError: Error, CustomStringConvertible {
    case missing(role: WeightRole, candidates: [String])
    case invalidShape(role: WeightRole, name: String, expected: String, actual: [Int])
    case invalidLayer(Int)
    case unsupportedRoleForLayer(WeightRole)

    var description: String {
        switch self {
        case .missing(let role, let candidates):
            return "Missing weight for \(role): tried \(candidates.joined(separator: ", "))"
        case .invalidShape(let role, let name, let expected, let actual):
            return "Invalid shape for \(role) (\(name)): expected \(expected), got \(actual)"
        case .invalidLayer(let layer):
            return "Invalid model layer index: \(layer)"
        case .unsupportedRoleForLayer(let role):
            return "Weight role \(role) is not layer-scoped"
        }
    }
}

/// Resolves SafeTensors names into the canonical tensors needed by a
/// transformer block. Layer-indexed bindings are returned without copying
/// any model data; the underlying Metal buffers stay owned by WeightStore.
struct ModelWeights {
    let store: WeightStore
    let config: ModelConfig

    private let resolved: [WeightRole: String]

    init(store: WeightStore, config: ModelConfig) throws {
        self.store = store
        self.config = config
        var map: [WeightRole: String] = [:]

        map[.embedding] = try Self.resolve(store, role: .embedding,
                                             names: ["model.embed_tokens.weight", "embed_tokens.weight", "tok_embeddings.weight", "transformer.wte.weight"])
        map[.lmHead] = try Self.resolve(store, role: .lmHead,
                                          names: ["lm_head.weight", "model.lm_head.weight", "output.weight"], required: !config.tieWordEmbeddings)
        map[.finalNorm] = try Self.resolve(store, role: .finalNorm,
                                             names: ["model.norm.weight", "norm.weight", "transformer.ln_f.weight"])
        self.resolved = map

        try validateStaticShapes()
    }

    func buffer(for role: WeightRole) throws -> MTLBuffer {
        if role == .lmHead && config.tieWordEmbeddings {
            return try buffer(for: .embedding)
        }
        if let name = resolved[role], !name.isEmpty, let buffer = store.buffer(named: name) {
            if let tensor = store.tensor(named: name) {
                try validate(role: role, tensor: tensor)
            }
            return buffer
        }
        throw ModelWeightsError.missing(role: role, candidates: candidates(for: role))
    }

    func layerBuffer(for role: WeightRole, layer: Int) throws -> MTLBuffer {
        _ = try layerTensorName(for: role, layer: layer)
        let name = try layerTensorName(for: role, layer: layer)
        guard let buffer = store.buffer(named: name) else {
            throw ModelWeightsError.missing(role: role, candidates: [name])
        }
        return buffer
    }

    /// Returns the exact SafeTensors name selected for a layer-scoped role.
    /// Keeping this resolution in one place prevents packers from duplicating
    /// alias logic and accidentally selecting a different tensor.
    func layerTensorName(for role: WeightRole, layer: Int) throws -> String {
        guard layer >= 0 && layer < config.numLayers else {
            throw ModelWeightsError.invalidLayer(layer)
        }

        let prefix = "model.layers.\(layer)."
        let candidates: [String]
        switch role {
        case .inputNorm:
            candidates = [prefix + "input_layernorm.weight", "layers.\(layer).input_layernorm.weight"]
        case .qProjection:
            candidates = [prefix + "self_attn.q_proj.weight", "layers.\(layer).self_attn.q_proj.weight"]
        case .kProjection:
            candidates = [prefix + "self_attn.k_proj.weight", "layers.\(layer).self_attn.k_proj.weight"]
        case .vProjection:
            candidates = [prefix + "self_attn.v_proj.weight", "layers.\(layer).self_attn.v_proj.weight"]
        case .outputProjection:
            candidates = [prefix + "self_attn.o_proj.weight", "layers.\(layer).self_attn.o_proj.weight"]
        case .postAttentionNorm:
            candidates = [prefix + "post_attention_layernorm.weight", "layers.\(layer).post_attention_layernorm.weight"]
        case .gateProjection:
            candidates = [prefix + "mlp.gate_proj.weight", "layers.\(layer).mlp.gate_proj.weight"]
        case .upProjection:
            candidates = [prefix + "mlp.up_proj.weight", "layers.\(layer).mlp.up_proj.weight"]
        case .downProjection:
            candidates = [prefix + "mlp.down_proj.weight", "layers.\(layer).mlp.down_proj.weight"]
        default:
            throw ModelWeightsError.unsupportedRoleForLayer(role)
        }

        guard let name = candidates.first(where: { store.tensor(named: $0) != nil }),
              let tensor = store.tensor(named: name) else {
            throw ModelWeightsError.missing(role: role, candidates: candidates)
        }
        try validate(role: role, tensor: tensor)
        return tensor.name
    }

    private func validateStaticShapes() throws {
        if let embeddingName = resolved[.embedding], let tensor = store.tensor(named: embeddingName) {
            try validate(role: .embedding, tensor: tensor)
        }
        if let lmHeadName = resolved[.lmHead], !lmHeadName.isEmpty,
           let tensor = store.tensor(named: lmHeadName) {
            try validate(role: .lmHead, tensor: tensor)
        }
        if let finalNormName = resolved[.finalNorm], let tensor = store.tensor(named: finalNormName) {
            try validate(role: .finalNorm, tensor: tensor)
        }
    }

    private func validate(role: WeightRole, tensor: WeightTensor) throws {
        let expected: String
        switch role {
        case .embedding:
            expected = "[vocabSize, hiddenSize]"
            guard tensor.shape == [config.vocabSize, config.hiddenSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .lmHead:
            expected = "[vocabSize, hiddenSize]"
            guard tensor.shape == [config.vocabSize, config.hiddenSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .finalNorm, .inputNorm, .postAttentionNorm:
            expected = "[hiddenSize]"
            guard tensor.shape == [config.hiddenSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .qProjection:
            expected = "[numAttentionHeads * headDimension, hiddenSize]"
            guard tensor.shape == [config.numAttentionHeads * config.headDimension, config.hiddenSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .kProjection, .vProjection:
            expected = "[numKeyValueHeads * headDimension, hiddenSize]"
            guard tensor.shape == [config.numKeyValueHeads * config.headDimension, config.hiddenSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .outputProjection:
            expected = "[hiddenSize, numAttentionHeads * headDimension]"
            guard tensor.shape == [config.hiddenSize, config.numAttentionHeads * config.headDimension] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .gateProjection, .upProjection:
            expected = "[intermediateSize, hiddenSize]"
            guard tensor.shape == [config.intermediateSize, config.hiddenSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        case .downProjection:
            expected = "[hiddenSize, intermediateSize]"
            guard tensor.shape == [config.hiddenSize, config.intermediateSize] else {
                throw ModelWeightsError.invalidShape(role: role, name: tensor.name, expected: expected, actual: tensor.shape)
            }
        }
    }

    private static func resolve(_ store: WeightStore, role: WeightRole,
                                names: [String], required: Bool = true) throws -> String {
        if let name = names.first(where: { store.tensor(named: $0) != nil }) { return name }
        if !required { return "" }
        throw ModelWeightsError.missing(role: role, candidates: names)
    }

    private func candidates(for role: WeightRole) -> [String] {
        switch role {
        case .embedding: return ["model.embed_tokens.weight", "embed_tokens.weight", "tok_embeddings.weight", "transformer.wte.weight"]
        case .lmHead: return ["lm_head.weight", "model.lm_head.weight", "output.weight"]
        case .finalNorm: return ["model.norm.weight", "norm.weight", "transformer.ln_f.weight"]
        default: return []
        }
    }
}
