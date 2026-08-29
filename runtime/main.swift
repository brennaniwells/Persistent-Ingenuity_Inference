// Lattice runtime orchestrator (Phase 6 stub)
//
// This proves the Swift target builds and can talk to Metal. It does NOT
// yet load a real .metallib or dispatch fused kernels -- that depends on
// Phase 2/3 output (FusedKernelSpec -> compiled .metallib).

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

    func loadKernel(name: String, metallibPath: String, functionName: String) throws {
        let url = URL(fileURLWithPath: metallibPath)
        let library = try device.makeLibrary(URL: url)
        guard let function = library.makeFunction(name: functionName) else {
            throw NSError(domain: "Lattice", code: 1,
                           userInfo: [NSLocalizedDescriptionKey: "function \(functionName) not found"])
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        loadedKernels[name] = FusedKernelHandle(name: name, pipelineState: pipeline)
    }

    func dispatchStub(kernelName: String, threadgroups: MTLSize, threadsPerGroup: MTLSize) {
        guard let handle = loadedKernels[kernelName],
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            print("Missing kernel or encoder: \(kernelName)")
            return
        }
        encoder.setComputePipelineState(handle.pipelineState)
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }
}

if let runtime = LatticeRuntime() {
    print("Lattice runtime initialized on device: \(runtime.device.name)")
} else {
    print("Failed to initialize Lattice runtime")
}
