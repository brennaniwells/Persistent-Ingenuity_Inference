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

        let keyElements = keyHeads.multipliedReportingOverflow(by: headDimension)
        let valueElements = valueHeads.multipliedReportingOverflow(by: headDimension)
        guard !keyElements.overflow, !valueElements.overflow else {
            throw KVCacheError.invalidConfiguration("cache dimensions overflow Int")
        }

        let keyTokenBytes = keyElements.partialValue.multipliedReportingOverflow(by: elementStride)
        let valueTokenBytes = valueElements.partialValue.multipliedReportingOverflow(by: elementStride)
        guard !keyTokenBytes.overflow, !valueTokenBytes.overflow else {
            throw KVCacheError.invalidConfiguration("cache token size overflows Int")
        }

        let keyHeadBytes = maxSequenceLength.multipliedReportingOverflow(by: headDimension * elementStride)
        let valueHeadBytes = maxSequenceLength.multipliedReportingOverflow(by: headDimension * elementStride)
        guard !keyHeadBytes.overflow, !valueHeadBytes.overflow else {
            throw KVCacheError.invalidConfiguration("cache head stride overflows Int")
        }

        let keyLayerBytes = keyHeads.multipliedReportingOverflow(by: keyHeadBytes.partialValue)
        let valueLayerBytes = valueHeads.multipliedReportingOverflow(by: valueHeadBytes.partialValue)
        guard !keyLayerBytes.overflow, !valueLayerBytes.overflow else {
            throw KVCacheError.invalidConfiguration("cache layer size overflows Int")
        }

        self.layerCount = layerCount
        self.keyHeads = keyHeads
        self.valueHeads = valueHeads
        self.headDimension = headDimension
        self.maxSequenceLength = maxSequenceLength
        self.elementStride = elementStride
    }

    /// Number of elements belonging to one token across all heads.
    var keyElementsPerToken: Int { keyHeads * headDimension }
    var valueElementsPerToken: Int { valueHeads * headDimension }
    var keyBytesPerToken: Int { keyElementsPerToken * elementStride }
    var valueBytesPerToken: Int { valueElementsPerToken * elementStride }

    /// Metal attention expects head-major storage: [head, sequence, head_dim].
    var keyBytesPerHead: Int { maxSequenceLength * headDimension * elementStride }
    var valueBytesPerHead: Int { maxSequenceLength * headDimension * elementStride }
    var keyBytesPerLayer: Int { keyHeads * keyBytesPerHead }
    var valueBytesPerLayer: Int { valueHeads * valueBytesPerHead }
}

enum KVCacheError: Error, CustomStringConvertible {
    case invalidConfiguration(String)
    case invalidLayer(Int)
    case sequenceOverflow(requested: Int, available: Int)
    case invalidTokenCount(Int)
    case reservationInProgress(expected: Int, requested: Int)
    case duplicateLayerReservation(Int)
    case incompleteReservation(expectedLayers: Int, reservedLayers: Int)
    case noReservation
    case readWhileReservationActive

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
        case .duplicateLayerReservation(let layer):
            return "KV cache layer \(layer) already has an active reservation"
        case .incompleteReservation(let expectedLayers, let reservedLayers):
            return "KV cache commit requires all layers reserved: expected \(expectedLayers), reserved \(reservedLayers)"
        case .noReservation:
            return "KV cache commit requires an active reservation"
        case .readWhileReservationActive:
            return "KV cache reads are unavailable while a write reservation is active"
        }
    }
}

/// Kernel-facing view of cached positions.
///
/// Storage is head-major to match `attention_decode_f16`:
///   K = [key_head, sequence, head_dimension]
///   V = [value_head, sequence, head_dimension]
///
/// `keyOffset`/`valueOffset` point to the first requested sequence position
/// within head 0. `keyHeadStrideBytes`/`valueHeadStrideBytes` advance to the
/// corresponding position in the next head.
struct KVCacheRegion {
    let keyBuffer: MTLBuffer
    let valueBuffer: MTLBuffer
    let keyOffset: Int
    let valueOffset: Int
    let tokenCount: Int
    let keyStrideBytes: Int
    let valueStrideBytes: Int
    let keyHeadStrideBytes: Int
    let valueHeadStrideBytes: Int

    var perHeadKeyLengthBytes: Int { tokenCount * keyStrideBytes }
    var perHeadValueLengthBytes: Int { tokenCount * valueStrideBytes }

    func keyWriteOffset(head: Int) -> Int {
        keyOffset + head * keyHeadStrideBytes
    }

    func valueWriteOffset(head: Int) -> Int {
        valueOffset + head * valueHeadStrideBytes
    }
}

/// Device-resident K/V storage for autoregressive transformer inference.
///
/// Layout per layer:
///   K = [keyHeads, maxSequenceLength, headDimension]
///   V = [valueHeads, maxSequenceLength, headDimension]
///
/// The cache is allocated once and reused. The logical sequence length is
/// transactional: a generation step reserves its slots, encodes all layer
/// writes, then commits the new length.
final class KVCache {
    let configuration: KVCacheConfiguration
    let device: MTLDevice
    private(set) var sequenceLength: Int = 0

    private var keyBuffers: [MTLBuffer]
    private var valueBuffers: [MTLBuffer]
    private var reservationTokenCount: Int?
    private var reservedLayers: Set<Int> = []

    init(device: MTLDevice, configuration: KVCacheConfiguration) throws {
        self.device = device
        self.configuration = configuration
        self.keyBuffers = []
        self.valueBuffers = []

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

    func reset() {
        sequenceLength = 0
        reservationTokenCount = nil
        reservedLayers.removeAll(keepingCapacity: true)
    }

    func cancelReservation() {
        reservationTokenCount = nil
        reservedLayers.removeAll(keepingCapacity: true)
    }

    /// Reserves the next sequence positions. Every transformer layer in the
    /// step must reserve the same token count exactly once.
    func reserveWrite(layer: Int, tokenCount: Int) throws -> KVCacheRegion {
        try validateLayer(layer)
        guard tokenCount > 0 else {
            throw KVCacheError.invalidTokenCount(tokenCount)
        }

        if let reserved = reservationTokenCount, reserved != tokenCount {
            throw KVCacheError.reservationInProgress(expected: reserved, requested: tokenCount)
        }
        guard !reservedLayers.contains(layer) else {
            throw KVCacheError.duplicateLayerReservation(layer)
        }

        let available = configuration.maxSequenceLength - sequenceLength
        guard tokenCount <= available else {
            throw KVCacheError.sequenceOverflow(requested: tokenCount, available: available)
        }

        reservationTokenCount = tokenCount
        reservedLayers.insert(layer)

        let sequenceOffset = sequenceLength * configuration.headDimension * configuration.elementStride
        return KVCacheRegion(
            keyBuffer: keyBuffers[layer],
            valueBuffer: valueBuffers[layer],
            keyOffset: sequenceOffset,
            valueOffset: sequenceOffset,
            tokenCount: tokenCount,
            keyStrideBytes: configuration.headDimension * configuration.elementStride,
            valueStrideBytes: configuration.headDimension * configuration.elementStride,
            keyHeadStrideBytes: configuration.keyBytesPerHead,
            valueHeadStrideBytes: configuration.valueBytesPerHead
        )
    }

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
        guard reservedLayers.count == configuration.layerCount else {
            throw KVCacheError.incompleteReservation(
                expectedLayers: configuration.layerCount,
                reservedLayers: reservedLayers.count
            )
        }

        sequenceLength += tokenCount
        reservationTokenCount = nil
        reservedLayers.removeAll(keepingCapacity: true)
    }

    func readRegion(layer: Int) throws -> KVCacheRegion {
        try validateLayer(layer)
        guard reservationTokenCount == nil else {
            throw KVCacheError.readWhileReservationActive
        }

        return KVCacheRegion(
            keyBuffer: keyBuffers[layer],
            valueBuffer: valueBuffers[layer],
            keyOffset: 0,
            valueOffset: 0,
            tokenCount: sequenceLength,
            keyStrideBytes: configuration.headDimension * configuration.elementStride,
            valueStrideBytes: configuration.headDimension * configuration.elementStride,
            keyHeadStrideBytes: configuration.keyBytesPerHead,
            valueHeadStrideBytes: configuration.valueBytesPerHead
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
