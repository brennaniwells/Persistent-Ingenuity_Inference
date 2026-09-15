import Foundation
import Metal

/// Host-side coordinator for one batch-1 autoregressive decode step.
///
/// This layer owns validation, activation allocation, and KV-cache transaction
/// boundaries. GPU math remains in the Metal kernels, so an incomplete kernel
/// graph can never be mistaken for valid model output.
final class DecodeExecutor {
    let runtime: LatticeRuntime

    init(runtime: LatticeRuntime) {
        self.runtime = runtime
    }

    /// Validates the complete model contract before allocating decode state.
    func makePlan(for model: LoadedModel) throws -> DecodeExecutionPlan {
        let plan = try DecodeExecutionPlan(config: model.config)
        try plan.validateWeights(model.modelWeights)
        return plan
    }

    /// Allocates the reusable activation arena for a model.
    func makeActivationArena(for model: LoadedModel) throws -> DecodeActivationArena {
        let plan = try makePlan(for: model)
        return try DecodeActivationArena(device: runtime.device,
                                         elementCount: plan.activationArenaElements)
    }

    /// Starts a transactional one-token decode step. The caller must encode
    /// every layer's cache write before committing the returned transaction.
    func beginStep(model: LoadedModel, state: DecodeState, cache: KVCache) throws -> DecodeStep {
        let plan = try makePlan(for: model)
        try plan.validatePosition(state.position)
        guard cache.sequenceLength == state.position else {
            throw DecodeExecutorError.stateMismatch(
                cachePosition: cache.sequenceLength,
                decodePosition: state.position
            )
        }
        let arena = try DecodeActivationArena(device: runtime.device,
                                              elementCount: plan.activationArenaElements)
        return try DecodeStep(plan: plan, state: state, cache: cache, arena: arena)
    }
}

/// Reusable Float16 activation storage for one decode token.
final class DecodeActivationArena {
    let buffer: MTLBuffer
    let elementCount: Int

    init(device: MTLDevice, elementCount: Int) throws {
        guard elementCount > 0 else {
            throw DecodeExecutorError.invalidArenaSize(elementCount)
        }
        guard let buffer = device.makeBuffer(
            length: elementCount * MemoryLayout<Float16>.stride,
            options: [.storageModePrivate]
        ) else {
            throw DecodeExecutorError.activationAllocationFailed(elementCount)
        }
        self.buffer = buffer
        self.elementCount = elementCount
    }
}

/// Transactional state for a single decode token.
///
/// Each layer is reserved exactly once. `commit()` advances the cache only
/// after the caller has successfully encoded all required cache writes.
final class DecodeStep {
    let plan: DecodeExecutionPlan
    let state: DecodeState
    let cache: KVCache
    let arena: DecodeActivationArena
    private var reservedLayers: Set<Int> = []
    private var committed = false

    init(plan: DecodeExecutionPlan,
         state: DecodeState,
         cache: KVCache,
         arena: DecodeActivationArena) throws {
        self.plan = plan
        self.state = state
        self.cache = cache
        self.arena = arena
    }

    func reserveLayer(_ layer: Int) throws -> KVCacheRegion {
        guard !committed else {
            throw DecodeExecutorError.stepAlreadyCommitted
        }
        guard !reservedLayers.contains(layer) else {
            throw DecodeExecutorError.layerAlreadyReserved(layer)
        }
        let region = try cache.reserveWrite(layer: layer, tokenCount: 1)
        reservedLayers.insert(layer)
        return region
    }

    func commit() throws {
        guard !committed else {
            throw DecodeExecutorError.stepAlreadyCommitted
        }
        guard reservedLayers.count == plan.layers.count else {
            throw DecodeExecutorError.incompleteLayerReservations(
                expected: plan.layers.count,
                reserved: reservedLayers.count
            )
        }
        try cache.commit(tokenCount: 1)
        committed = true
    }

    func cancel() {
        if !committed {
            cache.cancelReservation()
            reservedLayers.removeAll(keepingCapacity: false)
        }
    }
}

enum DecodeExecutorError: Error, CustomStringConvertible, Equatable {
    case invalidArenaSize(Int)
    case activationAllocationFailed(Int)
    case stateMismatch(cachePosition: Int, decodePosition: Int)
    case layerAlreadyReserved(Int)
    case incompleteLayerReservations(expected: Int, reserved: Int)
    case stepAlreadyCommitted

    var description: String {
        switch self {
        case .invalidArenaSize(let elements):
            return "Decode activation arena size must be positive: \(elements)"
        case .activationAllocationFailed(let elements):
            return "Failed to allocate decode activation arena (\(elements) Float16 elements)"
        case .stateMismatch(let cachePosition, let decodePosition):
            return "KV cache position \(cachePosition) does not match decode position \(decodePosition)"
        case .layerAlreadyReserved(let layer):
            return "Decode layer \(layer) has already been reserved"
        case .incompleteLayerReservations(let expected, let reserved):
            return "Decode commit requires all layers reserved: expected \(expected), reserved \(reserved)"
        case .stepAlreadyCommitted:
            return "Decode step has already been committed"
        }
    }
}
