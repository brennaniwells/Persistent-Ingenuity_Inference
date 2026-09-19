import Foundation

/// Fully checked byte geometry for a device-resident KV cache.
///
/// `KVCacheConfiguration` still exposes convenient arithmetic properties for
/// diagnostics. Allocation code should prefer this plan so every derived size
/// is validated before a Metal buffer is created.
struct KVCacheAllocationPlan: Equatable {
    let keyElementsPerToken: Int
    let valueElementsPerToken: Int
    let keyBytesPerToken: Int
    let valueBytesPerToken: Int
    let keyBytesPerHead: Int
    let valueBytesPerHead: Int
    let keyBytesPerLayer: Int
    let valueBytesPerLayer: Int
    let totalKeyBytes: Int
    let totalValueBytes: Int

    var totalBytes: Int {
        // The initializer guarantees this addition cannot overflow.
        totalKeyBytes + totalValueBytes
    }

    init(configuration: KVCacheConfiguration) throws {
        let stride = configuration.elementStride
        let keyPerToken = try CheckedTensorLayout.checkedProduct(
            configuration.keyHeads,
            configuration.headDimension
        )
        let valuePerToken = try CheckedTensorLayout.checkedProduct(
            configuration.valueHeads,
            configuration.headDimension
        )
        let keyTokenBytes = try CheckedTensorLayout.checkedProduct(keyPerToken, stride)
        let valueTokenBytes = try CheckedTensorLayout.checkedProduct(valuePerToken, stride)
        let keyHeadBytes = try CheckedTensorLayout.checkedProduct(
            configuration.maxSequenceLength,
            configuration.headDimension,
            stride
        )
        let valueHeadBytes = keyHeadBytes
        let keyLayerBytes = try CheckedTensorLayout.checkedProduct(
            configuration.keyHeads,
            keyHeadBytes
        )
        let valueLayerBytes = try CheckedTensorLayout.checkedProduct(
            configuration.valueHeads,
            valueHeadBytes
        )
        let totalKey = try CheckedTensorLayout.checkedProduct(
            configuration.layerCount,
            keyLayerBytes
        )
        let totalValue = try CheckedTensorLayout.checkedProduct(
            configuration.layerCount,
            valueLayerBytes
        )
        _ = try CheckedTensorLayout.checkedSum(totalKey, totalValue)

        self.keyElementsPerToken = keyPerToken
        self.valueElementsPerToken = valuePerToken
        self.keyBytesPerToken = keyTokenBytes
        self.valueBytesPerToken = valueTokenBytes
        self.keyBytesPerHead = keyHeadBytes
        self.valueBytesPerHead = valueHeadBytes
        self.keyBytesPerLayer = keyLayerBytes
        self.valueBytesPerLayer = valueLayerBytes
        self.totalKeyBytes = totalKey
        self.totalValueBytes = totalValue
    }
}

extension KVCacheConfiguration {
    /// Returns validated allocation geometry for all layer buffers.
    func validatedAllocationPlan() throws -> KVCacheAllocationPlan {
        try KVCacheAllocationPlan(configuration: self)
    }
}
