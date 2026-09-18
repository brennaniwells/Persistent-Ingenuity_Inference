import Foundation

/// Overflow-safe activation geometry for the first decode executor.
///
/// The original plan exposes a non-throwing convenience property for logging and
/// diagnostics. The executor should use this throwing contract before creating a
/// Metal buffer so malformed or hostile model metadata cannot wrap an allocation.
extension DecodeExecutionPlan {
    func validatedActivationArenaElements() throws -> Int {
        let hiddenAndQKV = try CheckedTensorLayout.checkedSum(hidden, qkv, hidden)
        let firstCandidate = try CheckedTensorLayout.checkedSum(hiddenAndQKV, model.config.intermediateSize)
        let secondCandidate = try CheckedTensorLayout.checkedSum(qkv, hidden, model.config.intermediateSize)
        return max(firstCandidate, secondCandidate)
    }

    func validatedActivationArenaBytes(elementStride: Int = MemoryLayout<Float16>.stride) throws -> Int {
        let elements = try validatedActivationArenaElements()
        return try CheckedTensorLayout(elementCount: elements, elementStride: elementStride).byteCount
    }
}
