import Foundation

/// Compile-time marker for the host decode integration boundary.
/// The real Metal command encoder will consume `DecodeStep` directly.
enum DecodeExecutorIntegrationMarker {
    static let batchSize = 1
    static let tokenCountPerStep = 1
}
