import Foundation

/// Overflow-checked byte geometry for device-resident tensor layouts.
///
/// This is intentionally independent of Metal so it can be used by model loading,
/// KV-cache allocation, and CPU-side contract tests before a GPU buffer is made.
struct CheckedTensorLayout: Equatable {
    let elementCount: Int
    let elementStride: Int

    init(elementCount: Int, elementStride: Int) throws {
        guard elementCount > 0 else {
            throw CheckedTensorLayoutError.invalidValue("elementCount must be positive")
        }
        guard elementStride > 0 else {
            throw CheckedTensorLayoutError.invalidValue("elementStride must be positive")
        }
        self.elementCount = elementCount
        self.elementStride = elementStride
    }

    var byteCount: Int {
        // The initializer guarantees this multiplication cannot overflow.
        elementCount * elementStride
    }

    static func cache(
        heads: Int,
        sequenceLength: Int,
        headDimension: Int,
        elementStride: Int
    ) throws -> CheckedTensorLayout {
        let perHead = try checkedProduct(sequenceLength, headDimension, elementStride)
        let total = try checkedProduct(heads, perHead)
        return try CheckedTensorLayout(elementCount: total / elementStride, elementStride: elementStride)
    }

    static func checkedProduct(_ values: Int...) throws -> Int {
        guard !values.isEmpty else {
            throw CheckedTensorLayoutError.invalidValue("at least one value is required")
        }

        var result = 1
        for value in values {
            guard value > 0 else {
                throw CheckedTensorLayoutError.invalidValue("layout dimensions must be positive")
            }
            let multiplication = result.multipliedReportingOverflow(by: value)
            guard !multiplication.overflow else {
                throw CheckedTensorLayoutError.overflow
            }
            result = multiplication.partialValue
        }
        return result
    }

    static func checkedSum(_ values: Int...) throws -> Int {
        guard !values.isEmpty else {
            throw CheckedTensorLayoutError.invalidValue("at least one value is required")
        }

        var result = 0
        for value in values {
            guard value >= 0 else {
                throw CheckedTensorLayoutError.invalidValue("layout offsets must be non-negative")
            }
            let addition = result.addingReportingOverflow(value)
            guard !addition.overflow else {
                throw CheckedTensorLayoutError.overflow
            }
            result = addition.partialValue
        }
        return result
    }
}

enum CheckedTensorLayoutError: Error, CustomStringConvertible, Equatable {
    case invalidValue(String)
    case overflow

    var description: String {
        switch self {
        case .invalidValue(let reason):
            return "Tensor layout is invalid: \(reason)"
        case .overflow:
            return "Tensor layout exceeds Int capacity"
        }
    }
}
