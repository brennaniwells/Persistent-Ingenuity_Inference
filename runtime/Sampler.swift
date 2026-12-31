import Foundation

struct SamplingConfiguration: Sendable, Equatable {
    let temperature: Float
    let topK: Int
    let topP: Float
    let seed: UInt64?

    init(temperature: Float = 1.0, topK: Int = 0, topP: Float = 1.0, seed: UInt64? = nil) throws {
        guard temperature > 0, temperature.isFinite else {
            throw SamplingError.invalidConfiguration("temperature must be finite and > 0")
        }
        guard topK >= 0 else {
            throw SamplingError.invalidConfiguration("topK must be >= 0")
        }
        guard topP > 0, topP <= 1, topP.isFinite else {
            throw SamplingError.invalidConfiguration("topP must be in (0, 1]")
        }
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.seed = seed
    }
}

enum SamplingError: Error, CustomStringConvertible {
    case invalidConfiguration(String)
    case emptyLogits
    case nonFiniteLogits

    var description: String {
        switch self {
        case .invalidConfiguration(let reason): return "Sampling configuration is invalid: \(reason)"
        case .emptyLogits: return "Cannot sample from an empty logits vector"
        case .nonFiniteLogits: return "Cannot sample from logits containing non-finite values"
        }
    }
}

/// CPU reference sampler used for correctness tests and as a fallback until
/// GPU-side sampling is implemented. The implementation is deliberately
/// deterministic when `seed` is supplied.
struct LogitsSampler {
    func sample(_ logits: [Float], configuration: SamplingConfiguration) throws -> Int {
        guard !logits.isEmpty else { throw SamplingError.emptyLogits }
        guard logits.allSatisfy({ $0.isFinite }) else { throw SamplingError.nonFiniteLogits }

        let scaled = logits.map { $0 / configuration.temperature }
        let candidates: [(Int, Float)]

        if configuration.topK > 0 && configuration.topK < scaled.count {
            candidates = Array(scaled.enumerated())
                .sorted { $0.element > $1.element }
                .prefix(configuration.topK)
                .map { ($0.offset, $0.element) }
        } else {
            candidates = scaled.enumerated().map { ($0.offset, $0.element) }
        }

        let maxLogit = candidates.map(\.1).max() ?? 0
        var probabilities = candidates.map { (index: $0.0, probability: exp($0.1 - maxLogit)) }
        let denominator = probabilities.reduce(0) { $0 + $1.probability }
        guard denominator > 0, denominator.isFinite else {
            throw SamplingError.nonFiniteLogits
        }
        probabilities = probabilities.map { (index: $0.index, probability: $0.probability / denominator) }
        probabilities.sort { $0.probability > $1.probability }

        if configuration.topP < 1 {
            var cumulative: Float = 0
            var kept: [(index: Int, probability: Float)] = []
            for item in probabilities {
                kept.append(item)
                cumulative += item.probability
                if cumulative >= configuration.topP { break }
            }
            let renorm = kept.reduce(Float.zero) { partial, item in
                partial + item.probability
            }
            guard renorm > 0, renorm.isFinite else {
                throw SamplingError.nonFiniteLogits
            }
            probabilities = kept.map {
                (index: $0.index, probability: $0.probability / renorm)
            }
        }

        var rng = SplitMix64(seed: configuration.seed ?? UInt64.random(in: UInt64.min...UInt64.max))
        let draw = rng.nextUnitFloat()
        var cumulative: Float = 0
        for item in probabilities {
            cumulative += item.probability
            if draw < cumulative { return item.index }
        }
        return probabilities[probabilities.count - 1].index
    }
}

private struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { self.state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func nextUnitFloat() -> Float {
        Float(next() >> 40) / Float(1 << 24)
    }
}
