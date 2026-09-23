// Phase 4: Metal pipeline realization.
//
// Converts a validated, Metal-independent KernelDispatchPlan into a cached
// MTLComputePipelineState. Keeping this boundary explicit prevents the
// executor from creating encoders or pipelines from unchecked names/shapes.

import Foundation
import Metal

enum KernelPipelineError: Error {
    case libraryLoadFailed(URL, String)
    case functionNotFound(String)
    case pipelineCreationFailed(String)
}

final class KernelPipelineCache {
    private let device: MTLDevice
    private let kernelCache: KernelCache
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()

    init(device: MTLDevice, kernelCache: KernelCache) {
        self.device = device
        self.kernelCache = kernelCache
    }

    /// Resolve or create the compute pipeline for a validated dispatch plan.
    /// The cache key mirrors KernelCache's model/shape/quantization identity.
    func pipeline(for plan: KernelDispatchPlan,
                  modelId: String,
                  quantType: String = "f16") throws -> MTLComputePipelineState {
        let cacheKey = "\(modelId)|\(plan.kernelFunctionName)|\(plan.modelShapeSignature)|\(quantType)"

        lock.lock()
        if let cached = pipelines[cacheKey] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let metallibURL = try kernelCache.resolveMetallib(
            for: plan,
            modelId: modelId,
            quantType: quantType)

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(URL: metallibURL)
        } catch {
            throw KernelPipelineError.libraryLoadFailed(
                metallibURL,
                error.localizedDescription)
        }

        guard let function = library.makeFunction(name: plan.kernelFunctionName) else {
            throw KernelPipelineError.functionNotFound(plan.kernelFunctionName)
        }

        let pipeline: MTLComputePipelineState
        do {
            pipeline = try device.makeComputePipelineState(function: function)
        } catch {
            throw KernelPipelineError.pipelineCreationFailed(
                "\(plan.kernelFunctionName): \(error.localizedDescription)")
        }

        lock.lock()
        pipelines[cacheKey] = pipeline
        lock.unlock()
        return pipeline
    }

    func removeAll() {
        lock.lock()
        pipelines.removeAll(keepingCapacity: false)
        lock.unlock()
    }
}
