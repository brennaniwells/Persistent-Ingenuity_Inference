import Foundation
import Metal

/// Errors raised when a Hugging Face weight layout cannot be packed into the
/// current Lattice Metal kernel contract.
enum KernelWeightPackError: Error, CustomStringConvertible {
    case unsupportedDType(name: String, dtype: String)
    case missingWeight(String)
    case shapeMismatch(String)
    case allocationFailed(String)

    var description: String {
        switch self {
        case .unsupportedDType(let name, let dtype):
            return "Kernel packing requires F16 for \(name), got \(dtype)"
        case .missingWeight(let name):
            return "Missing weight required for kernel packing: \(name)"
        case .shapeMismatch(let reason):
            return "Kernel weight shape mismatch: \(reason)"
        case .allocationFailed(let name):
            return "Metal buffer allocation failed while packing: \(name)"
        }
    }
}

/// Produces the input-major F16 layouts consumed by the current fused kernels.
/// Hugging Face projection tensors are normally stored output-major as
/// [out_features, in_features]; the kernels expect [in_features, out_features].
final class KernelWeightPackager {
    private let store: WeightStore
    private let modelWeights: ModelWeights
    private var transposeCache: [String: MTLBuffer] = [:]
    private var qkvCache: [Int: MTLBuffer] = [:]

    init(store: WeightStore, modelWeights: ModelWeights) {
        self.store = store
        self.modelWeights = modelWeights
    }

    /// Returns [hidden, q+k+v] in input-major order for rmsnorm_qkv_f16.
    func fusedQKVBuffer(layer: Int) throws -> MTLBuffer {
        if let cached = qkvCache[layer] { return cached }

        let q = try tensorAndBuffer(.qProjection, layer: layer)
        let k = try tensorAndBuffer(.kProjection, layer: layer)
        let v = try tensorAndBuffer(.vProjection, layer: layer)
        guard q.tensor.dtype == "F16", k.tensor.dtype == "F16", v.tensor.dtype == "F16" else {
            let first = [q, k, v].first(where: { $0.tensor.dtype != "F16" })!
            throw KernelWeightPackError.unsupportedDType(name: first.tensor.name, dtype: first.tensor.dtype)
        }

        let hidden = modelWeights.config.hiddenSize
        let qOut = modelWeights.config.numAttentionHeads * modelWeights.config.headDimension
        let kvOut = modelWeights.config.numKeyValueHeads * modelWeights.config.headDimension
        guard q.tensor.shape == [qOut, hidden], k.tensor.shape == [kvOut, hidden], v.tensor.shape == [kvOut, hidden] else {
            throw KernelWeightPackError.shapeMismatch("Q/K/V tensors do not match configured head geometry")
        }

        let totalColumns = qOut + kvOut + kvOut
        let bytesPerRow = totalColumns * MemoryLayout<UInt16>.size
        var packed = [UInt16](repeating: 0, count: hidden * totalColumns)
        copyInputMajor(source: q.buffer, rows: qOut, cols: hidden, destination: &packed, destinationColumnOffset: 0, destinationColumns: totalColumns)
        copyInputMajor(source: k.buffer, rows: kvOut, cols: hidden, destination: &packed, destinationColumnOffset: qOut, destinationColumns: totalColumns)
        copyInputMajor(source: v.buffer, rows: kvOut, cols: hidden, destination: &packed, destinationColumnOffset: qOut + kvOut, destinationColumns: totalColumns)

        guard let buffer = packed.withUnsafeBytes({ raw in
            store.device.makeBuffer(bytes: raw.baseAddress!, length: hidden * bytesPerRow, options: [.storageModeShared])
        }) else {
            throw KernelWeightPackError.allocationFailed("fused qkv layer \(layer)")
        }
        qkvCache[layer] = buffer
        return buffer
    }

    /// Returns gate/up as [hidden, intermediate] and down as [intermediate, hidden].
    func mlpBuffers(layer: Int) throws -> (gate: MTLBuffer, up: MTLBuffer, down: MTLBuffer) {
        let gate = try transposedBuffer(role: .gateProjection, layer: layer)
        let up = try transposedBuffer(role: .upProjection, layer: layer)
        let down = try transposedBuffer(role: .downProjection, layer: layer)
        return (gate, up, down)
    }

    private func transposedBuffer(role: WeightRole, layer: Int) throws -> MTLBuffer {
        let source = try modelWeights.layerBuffer(for: role, layer: layer)
        let name = try modelWeights.layerTensorName(for: role, layer: layer)
        if let cached = transposeCache[name] { return cached }

        guard let tensor = store.tensor(named: name) else {
            throw KernelWeightPackError.missingWeight(name)
        }
        guard tensor.dtype == "F16" else {
            throw KernelWeightPackError.unsupportedDType(name: tensor.name, dtype: tensor.dtype)
        }
        guard tensor.shape.count == 2 else {
            throw KernelWeightPackError.shapeMismatch("\(name) must be rank-2")
        }

        let rows = tensor.shape[0]
        let cols = tensor.shape[1]
        let sourceValues = source.contents().bindMemory(to: UInt16.self, capacity: rows * cols)
        var transposed = [UInt16](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            for c in 0..<cols {
                transposed[c * rows + r] = sourceValues[r * cols + c]
            }
        }
        guard let buffer = transposed.withUnsafeBytes({ raw in
            store.device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: [.storageModeShared])
        }) else {
            throw KernelWeightPackError.allocationFailed("transpose \(name)")
        }
        transposeCache[name] = buffer
        return buffer
    }

    private func tensorAndBuffer(_ role: WeightRole, layer: Int) throws -> (tensor: WeightTensor, buffer: MTLBuffer) {
        let name = try modelWeights.layerTensorName(for: role, layer: layer)
        guard let tensor = store.tensor(named: name), let buffer = store.buffer(named: name) else {
            throw KernelWeightPackError.missingWeight(name)
        }
        return (tensor, buffer)
    }

    private func copyInputMajor(source: MTLBuffer, rows: Int, cols: Int,
                                destination: inout [UInt16], destinationColumnOffset: Int,
                                destinationColumns: Int) {
        let values = source.contents().bindMemory(to: UInt16.self, capacity: rows * cols)
        for row in 0..<rows {
            for col in 0..<cols {
                destination[col * destinationColumns + destinationColumnOffset + row] = values[row * cols + col]
            }
        }
    }
}
