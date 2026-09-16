import Foundation

/// Rotary position embedding (RoPE) reference implementation for interleaved
/// even/odd head dimensions. The runtime can use this as the CPU oracle for
/// validating the Metal path before wiring model-specific layout transforms.
struct RoPE {
    let headDimension: Int
    let theta: Float
    let rotaryDimension: Int

    init(headDimension: Int, theta: Float = 10_000.0, rotaryDimension: Int? = nil) throws {
        guard headDimension > 0, headDimension.isMultiple(of: 2) else {
            throw RoPEError.invalidHeadDimension(headDimension)
        }
        guard theta.isFinite, theta > 1.0 else {
            throw RoPEError.invalidTheta(theta)
        }

        let requested = rotaryDimension ?? headDimension
        guard requested > 0,
              requested <= headDimension,
              requested.isMultiple(of: 2) else {
            throw RoPEError.invalidRotaryDimension(requested, headDimension)
        }

        self.headDimension = headDimension
        self.theta = theta
        self.rotaryDimension = requested
    }

    /// Applies RoPE to one token represented as [head, dimension].
    ///
    /// The input and output use row-major head-major storage. Dimensions after
    /// `rotaryDimension` are copied unchanged, which supports partial-RoPE
    /// architectures without introducing a second layout.
    func apply(_ input: [Float], position: Int, headCount: Int) throws -> [Float] {
        guard position >= 0 else { throw RoPEError.invalidPosition(position) }
        guard headCount > 0 else { throw RoPEError.invalidHeadCount(headCount) }
        let expected = headCount * headDimension
        guard input.count == expected else {
            throw RoPEError.invalidInputCount(input.count, expected)
        }

        var output = input
        let invFrequencyBase = 1.0 / theta
        let pairs = rotaryDimension / 2

        for head in 0..<headCount {
            let base = head * headDimension
            for pair in 0..<pairs {
                let exponent = Float(2 * pair) / Float(rotaryDimension)
                let inverseFrequency = pow(invFrequencyBase, exponent)
                let angle = Float(position) * inverseFrequency
                let c = cos(angle)
                let s = sin(angle)

                let evenIndex = base + 2 * pair
                let oddIndex = evenIndex + 1
                let x0 = input[evenIndex]
                let x1 = input[oddIndex]
                output[evenIndex] = x0 * c - x1 * s
                output[oddIndex] = x0 * s + x1 * c
            }
        }

        return output
    }
}

enum RoPEError: Error, CustomStringConvertible, Equatable {
    case invalidHeadDimension(Int)
    case invalidTheta(Float)
    case invalidRotaryDimension(Int, Int)
    case invalidPosition(Int)
    case invalidHeadCount(Int)
    case invalidInputCount(Int, Int)

    var description: String {
        switch self {
        case .invalidHeadDimension(let value):
            return "RoPE head dimension must be positive and even: \(value)"
        case .invalidTheta(let value):
            return "RoPE theta must be finite and greater than 1: \(value)"
        case .invalidRotaryDimension(let value, let headDimension):
            return "RoPE rotary dimension \(value) must be even and within head dimension \(headDimension)"
        case .invalidPosition(let value):
            return "RoPE position must be non-negative: \(value)"
        case .invalidHeadCount(let value):
            return "RoPE head count must be positive: \(value)"
        case .invalidInputCount(let actual, let expected):
            return "RoPE input contains \(actual) values; expected \(expected)"
        }
    }
}
