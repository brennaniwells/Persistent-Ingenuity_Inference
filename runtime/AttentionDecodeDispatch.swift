import Foundation
import Metal

/// Parameters mirrored by `kernels/attention_decode_f16.metal`.
/// Keep the field order and scalar widths identical to the MSL struct.
private struct AttentionDecodeKernelParams {
    var headDim: UInt32
    var headCount: UInt32
    var kvHeadCount: UInt32
    var kvLength: UInt32
    var scale: Float
}

enum AttentionDecodeDispatchError: Error, CustomStringConvertible {
    case invalid(String)
    case unsupportedThreadgroup(headDimension: Int, maxThreads: Int)
    case bufferAllocationFailed
    case encoderUnavailable

    var description: String {
        switch self {
        case .invalid(let reason):
            return "Attention decode dispatch is invalid: \(reason)"
        case .unsupportedThreadgroup(let headDimension, let maxThreads):
            return "head dimension \(headDimension) exceeds device threadgroup limit \(maxThreads)"
        case .bufferAllocationFailed:
            return "Metal could not allocate the attention parameter buffer"
        case .encoderUnavailable:
            return "Metal command buffer could not create a compute encoder"
        }
    }
}

/// Encodes the existing single-query attention kernel using one validated plan.
/// This is intentionally a small boundary object: all tensor buffers are supplied
/// by the caller, while pipeline selection and dispatch geometry stay centralized.
final class AttentionDecodeDispatcher {
    private let device: MTLDevice
    private let pipelineCache: KernelPipelineCache

    init(device: MTLDevice, pipelineCache: KernelPipelineCache) {
        self.device = device
        self.pipelineCache = pipelineCache
    }

    @discardableResult
    func encode(commandBuffer: MTLCommandBuffer,
                modelId: String,
                query: MTLBuffer,
                keyCache: MTLBuffer,
                valueCache: MTLBuffer,
                output: MTLBuffer,
                headDimension: Int,
                headCount: Int,
                kvHeadCount: Int,
                kvLength: Int,
                scale: Float? = nil) throws -> MTLComputeCommandEncoder {
        guard headDimension > 0,
              headCount > 0,
              kvHeadCount > 0,
              kvLength > 0 else {
            throw AttentionDecodeDispatchError.invalid("head and cache dimensions must be positive")
        }
        guard headCount % kvHeadCount == 0 else {
            throw AttentionDecodeDispatchError.invalid("headCount must divide evenly into kvHeadCount")
        }
        guard let maxThreads = device.maxThreadsPerThreadgroup.width as Int?,
              headDimension <= maxThreads else {
            throw AttentionDecodeDispatchError.unsupportedThreadgroup(
                headDimension: headDimension,
                maxThreads: device.maxThreadsPerThreadgroup.width)
        }
        guard UInt32(exactly: headDimension) != nil,
              UInt32(exactly: headCount) != nil,
              UInt32(exactly: kvHeadCount) != nil,
              UInt32(exactly: kvLength) != nil else {
            throw AttentionDecodeDispatchError.invalid("dimensions exceed UInt32 kernel parameter range")
        }
        guard scale == nil || scale!.isFinite else {
            throw AttentionDecodeDispatchError.invalid("scale must be finite")
        }

        let plan = try KernelDispatchPlan(
            stage: .attentionDecode,
            sequenceLength: kvLength,
            hiddenSize: headCount * headDimension,
            headDimension: headDimension,
            threadsPerThreadgroup: headDimension,
            threadgroupsPerGrid: headCount)

        let pipeline = try pipelineCache.pipeline(for: plan, modelId: modelId)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw AttentionDecodeDispatchError.encoderUnavailable
        }

        var params = AttentionDecodeKernelParams(
            headDim: UInt32(headDimension),
            headCount: UInt32(headCount),
            kvHeadCount: UInt32(kvHeadCount),
            kvLength: UInt32(kvLength),
            scale: scale ?? (1.0 / sqrt(Float(headDimension))))
        guard let paramsBuffer = device.makeBuffer(
            bytes: &params,
            length: MemoryLayout<AttentionDecodeKernelParams>.stride,
            options: .storageModeShared) else {
            encoder.endEncoding()
            throw AttentionDecodeDispatchError.bufferAllocationFailed
        }

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(keyCache, offset: 0, index: 1)
        encoder.setBuffer(valueCache, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBuffer(paramsBuffer, offset: 0, index: 4)
        encoder.setThreadgroupMemoryLength(headDimension * MemoryLayout<Float>.stride, index: 0)
        encoder.setThreadgroupMemoryLength(headDimension * MemoryLayout<Float>.stride, index: 1)
        encoder.setThreadgroupMemoryLength(MemoryLayout<Float>.stride, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: headCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headDimension, height: 1, depth: 1))
        encoder.endEncoding()
        return encoder
    }
}
