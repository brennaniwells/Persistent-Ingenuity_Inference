import Foundation

/// Logical state for batch-1 autoregressive decoding.
/// GPU buffers remain owned by the executor; this type tracks only generation
/// position and validates transitions around the KV cache transaction.
struct DecodeState: Sendable, Equatable {
    let maxSequenceLength: Int
    private(set) var position: Int
    private(set) var finished: Bool

    init(maxSequenceLength: Int) throws {
        guard maxSequenceLength > 0 else {
            throw DecodeStateError.invalidMaxSequenceLength(maxSequenceLength)
        }
        self.maxSequenceLength = maxSequenceLength
        self.position = 0
        self.finished = false
    }

    /// Marks the current token as committed and advances to its successor.
    mutating func advance(tokenCount: Int = 1) throws {
        guard !finished else { throw DecodeStateError.alreadyFinished }
        guard tokenCount > 0 else { throw DecodeStateError.invalidTokenCount(tokenCount) }
        let result = position.addingReportingOverflow(tokenCount)
        guard !result.overflow, result.partialValue <= maxSequenceLength else {
            throw DecodeStateError.sequenceOverflow(requested: tokenCount, available: maxSequenceLength - position)
        }
        position = result.partialValue
    }

    mutating func finish() {
        finished = true
    }

    mutating func reset() {
        position = 0
        finished = false
    }
}

enum DecodeStateError: Error, CustomStringConvertible, Equatable {
    case invalidMaxSequenceLength(Int)
    case invalidTokenCount(Int)
    case sequenceOverflow(requested: Int, available: Int)
    case alreadyFinished

    var description: String {
        switch self {
        case .invalidMaxSequenceLength(let value): return "Maximum sequence length must be positive: \(value)"
        case .invalidTokenCount(let value): return "Decode token count must be positive: \(value)"
        case .sequenceOverflow(let requested, let available): return "Decode would exceed context: requested \(requested), available \(available)"
        case .alreadyFinished: return "Decode state is already finished"
        }
    }
}
