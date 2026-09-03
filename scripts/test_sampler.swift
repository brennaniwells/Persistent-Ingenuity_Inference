import Foundation

let config = try SamplingConfiguration(temperature: 1.0, topK: 2, topP: 1.0, seed: 42)
let sampler = LogitsSampler()
let token = try sampler.sample([0.0, 4.0, 3.0, -10.0], configuration: config)
precondition(token == 1 || token == 2, "topK sampler returned an excluded token")

let configP = try SamplingConfiguration(temperature: 1.0, topK: 0, topP: 0.5, seed: 42)
let tokenP = try sampler.sample([10.0, 0.0, -1.0], configuration: configP)
precondition(tokenP == 0, "topP sampler failed to retain dominant token")

print("Sampler regression tests: PASS")
