import Foundation

let config = try SamplingConfiguration(temperature: 1.0, topK: 2, topP: 1.0, seed: 42)
let sampler = LogitsSampler()
let token = try sampler.sample([0.0, 4.0, 3.0, -10.0], configuration: config)
precondition(token == 1 || token == 2, "topK sampler returned an excluded token")

let configP = try SamplingConfiguration(temperature: 1.0, topK: 0, topP: 0.5, seed: 42)
let tokenP = try sampler.sample([10.0, 0.0, -1.0], configuration: configP)
precondition(tokenP == 0, "topP sampler failed to retain dominant token")

let seededA = try sampler.sample([1.0, 2.0, 3.0], configuration: config)
let seededB = try sampler.sample([1.0, 2.0, 3.0], configuration: config)
precondition(seededA == seededB, "seeded sampling is not deterministic")

do {
    _ = try sampler.sample([], configuration: config)
    preconditionFailure("empty logits should be rejected")
} catch SamplingError.emptyLogits {
    // Expected.
} catch {
    preconditionFailure("unexpected error for empty logits: \(error)")
}

print("Sampler regression tests: PASS")
