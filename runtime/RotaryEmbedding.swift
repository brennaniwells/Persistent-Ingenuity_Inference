import Foundation

/// Reference implementation of rotary positional embeddings (RoPE).
/// The decode layout is [head, headDimension], matching the attention kernel.
struct RotaryEmbedding: Sendable, Equatable {
    let headDimension: Int
    let theta: Double
    let scalingFactor: Double

    init(headDimension: Int, theta: Double = 10_000.0, scalingFactor: Double = 1.0) throws {
        guard headDimension > 0, headDimension.isMultiple(of: 2) else {
            throw RotaryEmbeddingError.invalidHeadDimension(headDimension)
        }
        guard theta.isFinite, theta > 0 else {
            throw RotaryEmbeddingError.invalidTheta(theta)
        }
        guard scalingFactor.isFinite, scalingFactor > 0 else {
            throw RotaryEmbeddingError.invalidScalingFactor(scalingFactor)
        }
        self.headDimension = headDimension
        self.theta = theta
        self.scalingFactor = scalingFactor
    }

    /// Applies standard interleaved RoPE to one head: (0,1), (2,3), ...
    func applyInterleaved(_ vector: inout [Float16], position: Int) throws {
        try validate(vector: vector, position: position)
        let anglePosition = Double(position) / scalingFactor

        for pair in 0..<(headDimension / 2) {
            let even = pair * 2
            let odd = even + 1
            let frequency = pow(theta, -Double(even) / Double(headDimension))
            let angle = anglePosition * frequency
            let c = Float(cos(angle))
            let s = Float(sin(angle))
            let x = Float(vector[even])
            let y = Float(vector[odd])
            vector[even] = Float16(x * c - y * s)
            vector[odd] = Float16(x * s + y * c)
        }
    }

    /// Applies RoPE to contiguous [head, headDimension] vectors.
    func applyInterleaved(to vectors: inout [Float16], headCount: Int, position: Int) throws {
        guard headCount > 0 else {
            throw RotaryEmbeddingError.invalidHeadCount(headCount)
        }
        let expected = headCount.multipliedReportingOverflow(by: headDimension)
        guard !expected.overflow, vectors.count == expected.partialValue else {
            throw RotaryEmbeddingError.invalidVectorCount(expected: expected.partialValue, actual: vectors.count)
        }
        for head in 0..<headCount {
            let start = head * headDimension
            var slice = Array(vectors[start..<(start + headDimension)])
            try applyInterleaved(&slice, position: position)
            vectors.replaceSubrange(start..<(start + headDimension), with: slice)
        }
    }

    private func validate(vector: [Float16], position: Int) throws {
        guard vector.count == headDimension else {
            throw RotaryEmbeddingError.invalidVectorCount(expected: headDimension, actual: vector.count)
        }
        guard position >= 0 else {
            throw RotaryEmbeddingError.invalidPosition(position)
        }
    }
}

enum RotaryEmbeddingError: Error, CustomStringConvertible, Equatable {
    case invalidHeadDimension(Int)
    case invalidTheta(Double)
    case invalidScalingFactor(Double)
    case invalidHeadCount(Int)
    case invalidVectorCount(expected: Int, actual: Int)
    case invalidPosition(Int)

    var description: String {
        switch self {
        case .invalidHeadDimension(let value): return "RoPE head dimension must be positive and even: \(value)"
        case .invalidTheta(let value): return "RoPE theta must be finite and positive: \(value)"
        case .invalidScalingFactor(let value): return "RoPE scaling factor must be finite and positive: \(value)"
        case .invalidHeadCount(let value): return "RoPE head count must be positive: \(value)"
        case .invalidVectorCount(let expected, let actual): return "RoPE vector has \(actual) elements; expected \(expected)"
        case .invalidPosition(let value): return "RoPE position must be non-negative: \(value)"
        }
    }
}
