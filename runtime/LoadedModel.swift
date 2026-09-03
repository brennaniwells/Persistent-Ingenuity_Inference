import Foundation
import Metal

/// Fully validated model package loaded from a Hugging Face-style directory.
final class LoadedModel {
    let directory: URL
    let config: ModelConfig
    let weights: WeightStore
    let modelWeights: ModelWeights
    let tokenizer: HFTokenizer?

    private init(directory: URL, config: ModelConfig, weights: WeightStore,
                 modelWeights: ModelWeights, tokenizer: HFTokenizer?) {
        self.directory = directory
        self.config = config
        self.weights = weights
        self.modelWeights = modelWeights
        self.tokenizer = tokenizer
    }

    static func load(from directory: URL, device: MTLDevice) throws -> LoadedModel {
        let configURL = directory.appendingPathComponent("config.json")
        let config = try ModelConfig.load(from: configURL)

        let weightURL = try findWeightsFile(in: directory)
        let store = WeightStore(device: device)
        try store.loadSafeTensors(at: weightURL)
        let bindings = try ModelWeights(store: store, config: config)

        let tokenizerURL = directory.appendingPathComponent("tokenizer.json")
        let tokenizer: HFTokenizer?
        if FileManager.default.fileExists(atPath: tokenizerURL.path) {
            tokenizer = try HFTokenizer.load(from: tokenizerURL)
        } else {
            tokenizer = nil
        }

        return LoadedModel(directory: directory, config: config, weights: store,
                            modelWeights: bindings, tokenizer: tokenizer)
    }

    private static func findWeightsFile(in directory: URL) throws -> URL {
        let candidates = [
            "model.safetensors",
            "model-00001-of-00001.safetensors",
            "weights.safetensors"
        ]

        for name in candidates {
            let url = directory.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }

        let entries = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        )
        if let sharded = entries.first(where: { $0.pathExtension == "safetensors" }) {
            return sharded
        }

        throw WeightLoaderError.fileNotFound(directory.appendingPathComponent("model.safetensors").path)
    }
}
