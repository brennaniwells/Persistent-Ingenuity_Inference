import Foundation
import Metal

/// Immutable cache geometry shared by every transformer layer.
struct KVCacheConfiguration: Equatable {
    let layerCount: Int
    let keyHeads: Int
    let valueHeads: Int
    let headDimension: Int
    let maxSequenceLength: Int
    let elementStride: Int

    init(
        layerCount: Int,
        keyHeads: Int,
        valueHeads: Int,
        headDimension: Int,
        maxSequenceLength: Int,
        elementStride: Int = MemoryLayout<Float16>.stride
    ) throws {
        guard layerCount > 0,
              keyHeads > 0,
              valueHeads > 0,
              headDimension > 0,
              maxSequenceLength > 0,
              elementStride > 0 else {
            throw KVCacheError.invalidConfiguration("all cache dimensions must be positive")
        }

        let products = [
            keyHeads.multipliedReportingOverflow(by: headDimension),
            valueHeads.multipliedReportingOverflow(by: headDimension),
        ]
        guard products.allSatisfy({ !$0.overflow }) else {
            throw KVCacheError.invalidConfiguration("cache dimensions overflow Int")
        }

        self.layerCount = layerCount
        self.keyHeads = keyHeads
        self.valueHeads = valueHeads
        self.headDimension = headDimension
        self.maxSequenceLength = maxSequenceLength
        self.elementStride = elementStride
    }

    var keyElementsPerToken: Int { keyHeads * headDimension }
    var valueElementsPerToken: Int { valueHeads * headDimension }
    var keyBytesPerToken: Int { keyElementsPerToken * elementStride }
    var valueBytesPerToken: Int { valueElementsPerToken * elementStride }
    var keyBytesPerLayer: Int { maxSequenceLength * keyBytesPerToken }
    var valueBytesPerLayer: Int { maxSequenceLength * valueBytesPerToken }
}

enum KVCacheError: Error, CustomStringConvertible {
    case invalidConfiguration(String)
    case invalidLayer(Int)
    case sequenceOverflow(requested: Int, available: Int)
    case invalidTokenCount(Int)
    case reservationInProgress(expected: Int, requested: Int)
    case noReservation

    var description: String {
        switch self {
        case .invalidConfiguration(let reason):
            return "KV cache configuration is invalid: \(reason)"
        case .invalidLayer(let layer):
            return "KV cache layer index out of range: \(layer)"
        case .sequenceOverflow(let requested, let available):
            return "KV cache sequence overflow: requested \(requested) tokens, only \(available) available"
        case .invalidTokenCount(let count):
            return "KV cache token count must be positive: \(count)"
        case .reservationInProgress(let expected, let requested):
            return "KV cache reservation already active for \(expected) tokens; requested \(requested)"
        case .noReservation:
            return "KV cache commit requires an active reservation"
        }
    }
}

/// Kernel-facing view of a contiguous range in one layer's K/V storage.
struct KVCacheRegion {
    let keyBuffer: MTLBuffer
    let valueBuffer: MTLBuffer
    let keyOffset: Int
    let valueOffset: Int
    let tokenCount: Int
    let keyStrideBytes: Int
    let valueStrideBytes: Int

    var keyLengthBytes: Int { tokenCount * keyStrideBytes }
    var valueLengthBytes: Int { tokenCount * valueStrideBytes }
}

/// Device-resident K/V storage for autoregressive transformer inference.
///
/// Layout per layer:
///   K = [maxSequenceLength, keyHeads, headDimension]
///   V = [maxSequenceLength, valueHeads, headDimension]
///
/// The cache is allocated once and reused. Kernels write directly into the
/// reserved region, so decode does not require a host-side copy or allocation.
final class KVCache {
    let configuration: KVCacheConfiguration
    let device: MTLDevice
    private(set) var sequenceLength: Int = 0

    private var keyBuffers: [MTLBuffer]
    private var valueBuffers: [MTLBuffer]
    private var reservationTokenCount: Int?

    init(device: MTLDevice, configuration: KVCacheConfiguration) throws {
        self.device = device
        self.configuration = configuration
        self.keyBuffers = []
        self.valueBuffers = []
        self.reservationTokenCount = nil

        keyBuffers.reserveCapacity(configuration.layerCount)
        valueBuffers.reserveCapacity(configuration.layerCount)

        for _ in 0..<configuration.layerCount {
            guard let keyBuffer = device.makeBuffer(
                length: configuration.keyBytesPerLayer,
                options: [.storageModePrivate]
            ) else {
                throw KVCacheError.invalidConfiguration("failed to allocate key buffer")
            }
            guard let valueBuffer = device.makeBuffer(
                length: configuration.valueBytesPerLayer,
                options: [.storageModePrivate]
            ) else {
                throw KVCacheError.invalidConfiguration("failed to allocate value buffer")
            }
            keyBuffers.append(keyBuffer)
            valueBuffers.append(valueBuffer)
        }
    }

    /// Retains the allocated Metal buffers and resets only logical length.
    func reset() {
        sequenceLength = 0
        reservationTokenCount = nil
    }

    /// Cancels an uncommitted write reservation without changing sequence length.
    func cancelReservation() {
        reservationTokenCount = nil
    }

    /// Reserves the next sequence positions for a layer. Every layer in the
    /// current transformer step must use the same token count. The logical
    /// length advances only when `commit` is called after all layer writes are
    /// encoded.
    func reserveWrite(layer: Int, tokenCount: Int) throws -> KVCacheRegion {
        try validateLayer(layer)
        guard tokenCount > 0 else {
            throw KVCacheError.invalidTokenCount(tokenCount)
        }
        if let reserved = reservationTokenCount, reserved != tokenCount {
            throw KVCacheError.reservationInProgress(expected: reserved, requested: tokenCount)
        }

        let available = configuration.maxSequenceLength - sequenceLength
        guard tokenCount <= available else {
            throw KVCacheError.sequenceOverflow(requested: tokenCount, available: available)
        }

        reservationTokenCount = tokenCount
        return KVCacheRegion(
            keyBuffer: keyBuffers[layer],
            valueBuffer: valueBuffers[layer],
            keyOffset: sequenceLength * configuration.keyBytesPerToken,
            valueOffset: sequenceLength * configuration.valueBytesPerToken,
            tokenCount: tokenCount,
            keyStrideBytes: configuration.keyBytesPerToken,
            valueStrideBytes: configuration.valueBytesPerToken
        )
    }

    /// Commits a prefill/decode step after all corresponding layer writes have
    /// been encoded into the command buffer(s).
    func commit(tokenCount: Int) throws {
        guard tokenCount > 0 else {
            throw KVCacheError.invalidTokenCount(tokenCount)
        }
        guard let reserved = reservationTokenCount else {
            throw KVCacheError.noReservation
        }
        guard reserved == tokenCount else {
            throw KVCacheError.reservationInProgress(expected: reserved, requested: tokenCount)
        }

        let available = configuration.maxSequenceLength - sequenceLength
        guard tokenCount <= available else {
            reservationTokenCount = nil
            throw KVCacheError.sequenceOverflow(requested: tokenCount, available: available)
        }

        sequenceLength += tokenCount
        reservationTokenCount = nil
    }

    /// Returns a logical view of all cached positions for attention reads.
    func readRegion(layer: Int) throws -> KVCacheRegion {
        try validateLayer(layer)
        return KVCacheRegion(
            keyBuffer: keyBuffers[layer],
            valueBuffer: valueBuffers[layer],
            keyOffset: 0,
            valueOffset: 0,
            tokenCount: sequenceLength,
            keyStrideBytes: configuration.keyBytesPerToken,
            valueStrideBytes: configuration.valueBytesPerToken
        )
    }

    func keyBuffer(for layer: Int) throws -> MTLBuffer {
        try validateLayer(layer)
        return keyBuffers[layer]
    }

    func valueBuffer(for layer: Int) throws -> MTLBuffer {
        try validateLayer(layer)
        return valueBuffers[layer]
    }

    private func validateLayer(_ layer: Int) throws {
        guard keyBuffers.indices.contains(layer) else {
            throw KVCacheError.invalidLayer(layer)
        }
    }
}
