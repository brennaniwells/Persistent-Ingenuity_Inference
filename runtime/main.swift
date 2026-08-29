// Lattice runtime orchestrator.
//
// Kernel loading/dispatch remains generic so a separate kernel implementation
// can plug in without owning cache policy. KVCache owns persistent device K/V
// storage and exposes byte offsets for direct Metal writes and reads.

import Foundation
import Metal

struct FusedKernelHandle {
    let name: String
    let pipelineState: MTLComputePipelineState
}

final class LatticeRuntime {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    var loadedKernels: [String: FusedKernelHandle] = [:]

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("No Metal device found")
            return nil
        }
        guard let queue = device.makeCommandQueue() else {
            print("Failed to create command queue")
            return nil
        }
        self.device = device
        self.commandQueue = queue
    }

    func makeKVCache(configuration: KVCacheConfiguration) throws -> KVCache {
        try KVCache(device: device, configuration: configuration)
    }

    func loadKernel(name: String, metallibPath: String, functionName: String) throws {
        let url = URL(fileURLWithPath: metallibPath)
        let library = try device.makeLibrary(URL: url)
        guard let function = library.makeFunction(name: functionName) else {
            throw NSError(domain: "Lattice", code: 1,
                          userInfo: [NSLocalizedDescriptionKey:
                                     "function \(functionName) not found"])
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        loadedKernels[name] = FusedKernelHandle(name: name, pipelineState: pipeline)
    }

    /// Encodes one compute dispatch. Callers can bind KVCacheRegion buffers and
    /// byte offsets before invoking this method, allowing kernels to write K/V
    /// directly into persistent cache storage.
    func dispatch(
        kernelName: String,
        threadgroups: MTLSize,
        threadsPerGroup: MTLSize,
        configure: ((MTLComputeCommandEncoder) throws -> Void)? = nil
    ) throws {
        guard let handle = loadedKernels[kernelName] else {
            throw NSError(domain: "Lattice", code: 2,
                          userInfo: [NSLocalizedDescriptionKey:
                                     "kernel \(kernelName) is not loaded"])
        }
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw NSError(domain: "Lattice", code: 3,
                          userInfo: [NSLocalizedDescriptionKey:
                                     "failed to create command buffer"])
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw NSError(domain: "Lattice", code: 4,
                          userInfo: [NSLocalizedDescriptionKey:
                                     "failed to create compute encoder"])
        }

        encoder.setComputePipelineState(handle.pipelineState)
        do {
            try configure?(encoder)
        } catch {
            encoder.endEncoding()
            throw error
        }
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if let error = commandBuffer.error {
            throw error
        }
    }
}

if let runtime = LatticeRuntime() {
    print("Lattice runtime initialized on device: \(runtime.device.name)")
} else {
    print("Failed to initialize Lattice runtime")
}
