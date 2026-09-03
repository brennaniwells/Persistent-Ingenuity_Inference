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

        let weightURLs = try findWeightsFiles(in: directory)
        let store = WeightStore(device: device)
        try store.loadSafeTensors(at: weightURLs)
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

    /// Resolves standard single-file models, and Hugging Face-style sharded
    /// models via model.safetensors.index.json. The index is authoritative when
    /// present, so unrelated .safetensors files in the directory are ignored.
    private static func findWeightsFiles(in directory: URL) throws -> [URL] {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexURL.path) {
            return try readShardIndex(indexURL: indexURL, directory: directory)
        }

        let candidates = [
            "model.safetensors",
            "model-00001-of-00001.safetensors",
            "weights.safetensors"
        ]

        for name in candidates {
            let url = directory.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) { return [url] }
        }

        let entries = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        )
        let sharded = entries
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        if !sharded.isEmpty { return sharded }

        throw WeightLoaderError.fileNotFound(directory.appendingPathComponent("model.safetensors").path)
    }

    private static func readShardIndex(indexURL: URL, directory: URL) throws -> [URL] {
        let data: Data
        do {
            data = try Data(contentsOf: indexURL, options: [.mappedIfSafe])
        } catch {
            throw WeightLoaderError.invalidHeader("unable to read shard index: \(error.localizedDescription)")
        }

        let object: Any
        do {
            object = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw WeightLoaderError.invalidHeader("invalid shard index JSON: \(error.localizedDescription)")
        }

        guard let root = object as? [String: Any],
              let weightMap = root["weight_map"] as? [String: Any] else {
            throw WeightLoaderError.invalidHeader("shard index is missing weight_map")
        }

        var names = Set<String>()
        for (_, rawShard) in weightMap {
            guard let shard = rawShard as? String, !shard.isEmpty else {
                throw WeightLoaderError.invalidHeader("weight_map contains a non-string shard name")
            }
            names.insert(shard)
        }

        guard !names.isEmpty else {
            throw WeightLoaderError.invalidHeader("weight_map is empty")
        }

        let urls = names.map { directory.appendingPathComponent($0).standardizedFileURL }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }

        for url in urls where !FileManager.default.fileExists(atPath: url.path) {
            throw WeightLoaderError.fileNotFound(url.path)
        }
        return urls
    }
}
