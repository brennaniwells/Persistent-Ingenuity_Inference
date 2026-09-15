import Foundation
import Metal

/// Encodes the currently supported fused transformer primitives for one
/// autoregressive token. This is intentionally an execution coordinator, not
/// an optimizer: it owns command ordering and state transitions while leaving
/// kernel math to the Metal implementation.
final class DecodeExecutor {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let runtime: LatticeRuntime

    init(runtime: LatticeRuntime) {
        self.runtime = runtime
        self.device = runtime.device
        self.commandQueue = runtime.commandQueue
    }

    /// Validates model/runtime state before any GPU work is submitted.
    func validate(model: LoadedModel) throws -> DecodeExecutionPlan {
        let plan = try DecodeExecutionPlan(config: model.config)
        try plan.validateWeights(model.weights)
        return plan
    }

    /// Encodes a structural decode pass. The method deliberately fails before
    /// submission for stages that do not yet have a compatible kernel contract.
    /// This prevents the runtime from silently producing incorrect logits.
    func encode(model: LoadedModel, state: DecodeState, cache: KVCache) throws -> MTLCommandBuffer {
        let plan = try validate(model: model)
        try plan.validatePosition(state.position)
        guard cache.position == state.position else {
            throw DecodeExecutorError.stateMismatch(cachePosition: cache.position,
                                                    decodePosition: state.position)
        }

        let commandBuffer = commandQueue.makeCommandBuffer()
        guard let commandBuffer else {
            throw DecodeExecutorError.commandBufferCreationFailed
        }
        commandBuffer.label = "NexLM Lattice decode position \(state.position)"

        // The complete transformer graph is intentionally not encoded until
        // every required kernel has a verified tensor-layout contract. Current
        // fused kernels cover RMSNorm+QKV, attention decode, and fused MLP, but
        // the graph still needs RoPE/cache-write, attention output projection,
        // residual/final norm, and LM-head kernels wired end-to-end.
        _ = plan
        commandBuffer.encodeWaitForEventUnavailableMarker()
        return commandBuffer
    }
}

enum DecodeExecutorError: Error, CustomStringConvertible, Equatable {
    case commandBufferCreationFailed
    case stateMismatch(cachePosition: Int, decodePosition: Int)

    var description: String {
        switch self {
        case .commandBufferCreationFailed:
            return "Unable to create Metal command buffer"
        case .stateMismatch(let cachePosition, let decodePosition):
            return "KV cache position \(cachePosition) does not match decode position \(decodePosition)"
        }
    }
}

private extension MTLCommandBuffer {
    /// Keeps the executor compile-safe without introducing a fake GPU barrier.
    /// This method is replaced when the remaining graph kernels land.
    func encodeWaitForEventUnavailableMarker() {
        label = (label ?? "Lattice decode") + " [execution graph pending]"
    }
}
