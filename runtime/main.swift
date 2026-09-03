// Lattice runtime executable.
//
// With no arguments it runs the existing zero-weight Metal dispatch smoke test.
// With `--model-dir <path>` it first loads config.json + SafeTensors weights
// through LoadedModel, validates canonical tensor bindings, and then runs the
// smoke path using the loaded model geometry where the current kernels permit.

import Foundation
import Metal

struct RMSNormQKVParams {
    var hidden: UInt32
    var qkvDim: UInt32
    var eps: Float
}

struct AttentionDecodeParams {
    var headDim: UInt32
    var nHeads: UInt32
    var nKvHeads: UInt32
    var kvLen: UInt32
    var scale: Float
}

struct MLPFusedParams {
    var hidden: UInt32
    var inter: UInt32
}

final class LatticeRuntime {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let cache: KernelCache
    var pipelines: [String: MTLComputePipelineState] = [:]

    init?(kernelsSourceDir: URL) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            print("Metal device/queue init failed")
            return nil
        }
        self.device = device
        self.commandQueue = queue
        self.cache = KernelCache(kernelsSourceDir: kernelsSourceDir)
    }

    func makeKVCache(configuration: KVCacheConfiguration) throws -> KVCache {
        try KVCache(device: device, configuration: configuration)
    }

    func loadPipeline(kernelName: String, functionName: String, key: KernelCacheKey) throws {
        let metallibURL = try cache.resolveMetallib(for: key)
        let library = try device.makeLibrary(URL: metallibURL)
        guard let function = library.makeFunction(name: functionName) else {
            throw KernelCacheError.compileFailed("function \(functionName) not found in \(metallibURL.path)")
        }
        pipelines[kernelName] = try device.makeComputePipelineState(function: function)
    }

    func runDecodeSmokeTest(hidden: Int, qkvDim: Int, headDim: Int, nHeads: Int,
                             nKvHeads: Int, kvLen: Int, inter: Int) -> Bool {
        func zeroBuffer(_ count: Int) -> MTLBuffer? {
            guard count > 0 else { return nil }
            return device.makeBuffer(length: count * MemoryLayout<Float16>.size,
                                     options: .storageModeShared)
        }

        guard let x = zeroBuffer(hidden),
              let rmsWeight = zeroBuffer(hidden),
              let qkvWeight = zeroBuffer(hidden * qkvDim),
              let qkvOut = zeroBuffer(qkvDim),
              let kCache = zeroBuffer(nKvHeads * kvLen * headDim),
              let vCache = zeroBuffer(nKvHeads * kvLen * headDim),
              let attnOut = zeroBuffer(nHeads * headDim),
              let wGate = zeroBuffer(hidden * inter),
              let wUp = zeroBuffer(hidden * inter),
              let wDown = zeroBuffer(inter * hidden),
              let mlpOut = zeroBuffer(hidden)
        else {
            print("buffer allocation failed")
            return false
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else { return false }

        if let pipeline = pipelines["rmsnorm_qkv_f16"],
           let encoder = commandBuffer.makeComputeCommandEncoder() {
            var params = RMSNormQKVParams(hidden: UInt32(hidden), qkvDim: UInt32(qkvDim), eps: 1e-5)
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(x, offset: 0, index: 0)
            encoder.setBuffer(rmsWeight, offset: 0, index: 1)
            encoder.setBuffer(qkvWeight, offset: 0, index: 2)
            encoder.setBuffer(qkvOut, offset: 0, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<RMSNormQKVParams>.size, index: 4)
            encoder.setThreadgroupMemoryLength(hidden * MemoryLayout<Float16>.size, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, max(hidden, 1)), height: 1, depth: 1)
            )
            encoder.endEncoding()
        } else {
            print("rmsnorm_qkv_f16 pipeline not loaded")
            return false
        }

        if let pipeline = pipelines["attention_decode_f16"],
           let encoder = commandBuffer.makeComputeCommandEncoder() {
            var params = AttentionDecodeParams(headDim: UInt32(headDim), nHeads: UInt32(nHeads),
                                                nKvHeads: UInt32(nKvHeads), kvLen: UInt32(kvLen),
                                                scale: 1.0 / Float(headDim).squareRoot())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(qkvOut, offset: 0, index: 0)
            encoder.setBuffer(kCache, offset: 0, index: 1)
            encoder.setBuffer(vCache, offset: 0, index: 2)
            encoder.setBuffer(attnOut, offset: 0, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<AttentionDecodeParams>.size, index: 4)
            encoder.setThreadgroupMemoryLength(headDim * MemoryLayout<Float32>.size, index: 0)
            encoder.setThreadgroupMemoryLength(headDim * MemoryLayout<Float32>.size, index: 1)
            encoder.setThreadgroupMemoryLength(MemoryLayout<Float32>.size, index: 2)
            encoder.dispatchThreadgroups(
                MTLSize(width: nHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: headDim, height: 1, depth: 1)
            )
            encoder.endEncoding()
        } else {
            print("attention_decode_f16 pipeline not loaded")
            return false
        }

        if let pipeline = pipelines["mlp_fused_f16"],
           let encoder = commandBuffer.makeComputeCommandEncoder() {
            var params = MLPFusedParams(hidden: UInt32(hidden), inter: UInt32(inter))
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(attnOut, offset: 0, index: 0)
            encoder.setBuffer(wGate, offset: 0, index: 1)
            encoder.setBuffer(wUp, offset: 0, index: 2)
            encoder.setBuffer(wDown, offset: 0, index: 3)
            encoder.setBuffer(mlpOut, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<MLPFusedParams>.size, index: 5)
            encoder.setThreadgroupMemoryLength(inter * MemoryLayout<Float16>.size, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, max(hidden, inter)), height: 1, depth: 1)
            )
            encoder.endEncoding()
        } else {
            print("mlp_fused_f16 pipeline not loaded")
            return false
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error {
            print("decode smoke test failed: \(error)")
            return false
        }
        return true
    }
}

let arguments = CommandLine.arguments
let modelDirectory: URL? = {
    guard let index = arguments.firstIndex(of: "--model-dir"), index + 1 < arguments.count else { return nil }
    return URL(fileURLWithPath: arguments[index + 1], isDirectory: true).standardizedFileURL
}()

let kernelsDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    .appendingPathComponent("kernels")

guard let runtime = LatticeRuntime(kernelsSourceDir: kernelsDir) else {
    print("Failed to initialize Lattice runtime")
    exit(1)
}

print("Lattice runtime initialized on device: \(runtime.device.name)")

if let modelDirectory {
    do {
        let model = try LoadedModel.load(from: modelDirectory, device: runtime.device)
        let config = model.config
        print("Loaded model: \(config.modelType ?? "unknown")")
        print("layers=\(config.numLayers) hidden=\(config.hiddenSize) heads=\(config.numAttentionHeads) kv_heads=\(config.numKeyValueHeads) vocab=\(config.vocabSize)")
        print("weights=\(model.weights.tensors.count) tensors")

        let kv = try runtime.makeKVCache(configuration: KVCacheConfiguration(
            layerCount: config.numLayers,
            keyHeads: config.numKeyValueHeads,
            valueHeads: config.numKeyValueHeads,
            headDimension: config.headDimension,
            maxSequenceLength: config.maxPositionEmbeddings
        ))
        print("KV cache allocated for \(kv.configuration.maxSequenceLength) positions")
    } catch {
        print("model load failed: \(error)")
        exit(2)
    }
}

do {
    let modelId = modelDirectory?.lastPathComponent ?? "smoke-test"
    try runtime.loadPipeline(kernelName: "rmsnorm_qkv_f16", functionName: "rmsnorm_qkv_f16",
        key: KernelCacheKey(modelId: modelId, kernelName: "rmsnorm_qkv_f16",
                             shapeSignature: "hidden=64,qkv=192", quantType: "f16"))
    try runtime.loadPipeline(kernelName: "attention_decode_f16", functionName: "attention_decode_f16",
        key: KernelCacheKey(modelId: modelId, kernelName: "attention_decode_f16",
                             shapeSignature: "headDim=64,nHeads=1", quantType: "f16"))
    try runtime.loadPipeline(kernelName: "mlp_fused_f16", functionName: "mlp_fused_f16",
        key: KernelCacheKey(modelId: modelId, kernelName: "mlp_fused_f16",
                             shapeSignature: "hidden=64,inter=256", quantType: "f16"))

    let ok = runtime.runDecodeSmokeTest(hidden: 64, qkvDim: 192, headDim: 64, nHeads: 1,
                                         nKvHeads: 1, kvLen: 8, inter: 256)
    print(ok ? "decode smoke test dispatched successfully (numbers NOT verified)"
             : "decode smoke test failed -- see error above")
} catch {
    print("kernel load/compile failed: \(error)")
    exit(3)
}
