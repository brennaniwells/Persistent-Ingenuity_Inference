import Foundation

/// Common transformer configuration fields required by the Lattice runtime.
/// The loader is intentionally architecture-tolerant: unknown config keys are
/// preserved in `raw` while the core execution parameters are normalized here.
struct ModelConfig: Sendable, Equatable {
    let modelType: String?
    let hiddenSize: Int
    let intermediateSize: Int
    let numLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDimension: Int
    let vocabSize: Int
    let maxPositionEmbeddings: Int
    let rmsNormEpsilon: Double
    let ropeTheta: Double
    let tieWordEmbeddings: Bool
    let raw: [String: JSONValue]

    static func load(from url: URL) throws -> ModelConfig {
        let data: Data
        do {
            data = try Data(contentsOf: url, options: [.mappedIfSafe])
        } catch {
            throw ModelConfigError.fileReadFailed(url.path, error.localizedDescription)
        }

        let object: Any
        do {
            object = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw ModelConfigError.invalidJSON(error.localizedDescription)
        }
        guard let dict = object as? [String: Any] else {
            throw ModelConfigError.invalidJSON("config root must be an object")
        }

        func int(_ names: [String], defaultValue: Int? = nil) throws -> Int {
            for name in names {
                if let n = dict[name] as? NSNumber { return n.intValue }
            }
            if let defaultValue { return defaultValue }
            throw ModelConfigError.missingField(names.joined(separator: " / "))
        }

        func double(_ names: [String], defaultValue: Double? = nil) throws -> Double {
            for name in names {
                if let n = dict[name] as? NSNumber { return n.doubleValue }
            }
            if let defaultValue { return defaultValue }
            throw ModelConfigError.missingField(names.joined(separator: " / "))
        }

        let hidden = try int(["hidden_size", "d_model", "n_embd"])
        let intermediate = try int(["intermediate_size", "ffn_hidden_size", "n_inner"])
        let layers = try int(["num_hidden_layers", "n_layers", "num_layers"])
        let heads = try int(["num_attention_heads", "n_head", "num_heads"])
        let kvHeads = try int(["num_key_value_heads", "num_kv_heads"], defaultValue: heads)
        let headDim = try int(["head_dim"], defaultValue: hidden / max(heads, 1))
        let vocab = try int(["vocab_size"])
        let maxPos = try int(["max_position_embeddings", "max_seq_len", "max_sequence_length"], defaultValue: 4096)
        let eps = try double(["rms_norm_eps", "layer_norm_epsilon", "norm_eps"], defaultValue: 1e-5)
        let rope = try double(["rope_theta", "rope_base"], defaultValue: 10000.0)
        let tied = (dict["tie_word_embeddings"] as? NSNumber)?.boolValue ?? false

        guard hidden > 0, intermediate > 0, layers > 0, heads > 0, kvHeads > 0,
              hidden % max(heads, 1) == 0 || dict["head_dim"] != nil,
              headDim > 0, vocab > 0, maxPos > 0, eps > 0, rope > 0 else {
            throw ModelConfigError.invalidConfiguration("model dimensions or normalization parameters are invalid")
        }
        guard heads % kvHeads == 0 else {
            throw ModelConfigError.invalidConfiguration("num_attention_heads must be divisible by num_key_value_heads")
        }

        let raw = dict.reduce(into: [String: JSONValue]()) { result, pair in
            result[pair.key] = JSONValue.from(pair.value)
        }

        return ModelConfig(
            modelType: dict["model_type"] as? String,
            hiddenSize: hidden,
            intermediateSize: intermediate,
            numLayers: layers,
            numAttentionHeads: heads,
            numKeyValueHeads: kvHeads,
            headDimension: headDim,
            vocabSize: vocab,
            maxPositionEmbeddings: maxPos,
            rmsNormEpsilon: eps,
            ropeTheta: rope,
            tieWordEmbeddings: tied,
            raw: raw
        )
    }

    var qkvDimension: Int {
        (numAttentionHeads + 2 * numKeyValueHeads) * headDimension
    }
}

enum ModelConfigError: Error, CustomStringConvertible {
    case fileReadFailed(String, String)
    case invalidJSON(String)
    case missingField(String)
    case invalidConfiguration(String)

    var description: String {
        switch self {
        case .fileReadFailed(let path, let reason): return "Model config read failed (\(path)): \(reason)"
        case .invalidJSON(let reason): return "Model config JSON is invalid: \(reason)"
        case .missingField(let field): return "Model config is missing required field: \(field)"
        case .invalidConfiguration(let reason): return "Model config is invalid: \(reason)"
        }
    }
}

/// JSON representation used only to retain unknown config values.
enum JSONValue: Sendable, Equatable {
    case string(String)
    case number(Double)
    case boolean(Bool)
    case object([String: JSONValue])
    case array([JSONValue])
    case null

    static func from(_ value: Any) -> JSONValue {
        switch value {
        case let s as String: return .string(s)
        case let n as NSNumber where CFGetTypeID(n) == CFBooleanGetTypeID(): return .boolean(n.boolValue)
        case let n as NSNumber: return .number(n.doubleValue)
        case let d as [String: Any]:
            return .object(d.reduce(into: [String: JSONValue]()) { $0[$1.key] = JSONValue.from($1.value) })
        case let a as [Any]: return .array(a.map(JSONValue.from))
        default: return .null
        }
    }
}
