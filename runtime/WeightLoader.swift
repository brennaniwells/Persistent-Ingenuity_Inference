import Foundation
import Metal

/// Errors produced while loading model weights.
enum WeightLoaderError: Error, CustomStringConvertible {
    case fileNotFound(String)
    case invalidHeader(String)
    case unsupportedDType(String)
    case invalidTensor(String)
    case truncatedTensor(String)
    case duplicateTensor(String)
    case allocationFailed(String)

    var description: String {
        switch self {
        case .fileNotFound(let path): return "Weight file not found: \(path)"
        case .invalidHeader(let reason): return "Invalid SafeTensors header: \(reason)"
        case .unsupportedDType(let dtype): return "Unsupported SafeTensors dtype: \(dtype)"
        case .invalidTensor(let reason): return "Invalid tensor: \(reason)"
        case .truncatedTensor(let name): return "Tensor data is truncated: \(name)"
        case .duplicateTensor(let name): return "Duplicate tensor across weight shards: \(name)"
        case .allocationFailed(let name): return "Metal buffer allocation failed: \(name)"
        }
    }
}

/// A validated tensor entry from a SafeTensors file.
struct WeightTensor: Sendable {
    let name: String
    let dtype: String
    let shape: [Int]
    let byteOffset: Int
    let byteCount: Int
}

/// Metal-resident model weights. Data is copied once from SafeTensors files
/// and remains resident for inference. The loader intentionally supports the
/// common F16/F32 types first; kernels can consume the buffers without another
/// host-side copy during execution.
final class WeightStore {
    private(set) var tensors: [String: WeightTensor] = [:]
    private var buffers: [String: MTLBuffer] = [:]

    let device: MTLDevice

    init(device: MTLDevice) {
        self.device = device
    }

    func buffer(named name: String) -> MTLBuffer? {
        buffers[name]
    }

    func tensor(named name: String) -> WeightTensor? {
        tensors[name]
    }

    func loadSafeTensors(at url: URL) throws {
        try loadSafeTensors(at: [url])
    }

    /// Loads one or more SafeTensors shards atomically from the caller's point
    /// of view. Existing store contents are replaced only after every file and
    /// tensor has validated and all Metal buffers have been allocated.
    func loadSafeTensors(at urls: [URL]) throws {
        guard !urls.isEmpty else {
            throw WeightLoaderError.invalidHeader("no SafeTensors files supplied")
        }

        var newTensors: [String: WeightTensor] = [:]
        var newBuffers: [String: MTLBuffer] = [:]

        for url in urls {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw WeightLoaderError.fileNotFound(url.path)
            }

            let data = try Data(contentsOf: url, options: [.mappedIfSafe])
            guard data.count >= 8 else {
                throw WeightLoaderError.invalidHeader("\(url.lastPathComponent): file is smaller than the 8-byte header length")
            }

            let headerLength = try readUInt64LE(data, offset: 0)
            guard headerLength <= UInt64(data.count - 8) else {
                throw WeightLoaderError.invalidHeader("\(url.lastPathComponent): declared header exceeds file size")
            }
            guard headerLength <= UInt64(Int.max) else {
                throw WeightLoaderError.invalidHeader("\(url.lastPathComponent): header is too large")
            }

            let headerStart = 8
            let headerEnd = headerStart + Int(headerLength)
            let headerData = data.subdata(in: headerStart..<headerEnd)
            guard let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
                throw WeightLoaderError.invalidHeader("\(url.lastPathComponent): header is not a JSON object")
            }

            let payloadBase = headerEnd
            for (name, rawValue) in header where name != "__metadata__" {
                guard newTensors[name] == nil else {
                    throw WeightLoaderError.duplicateTensor(name)
                }
                guard let entry = rawValue as? [String: Any] else {
                    throw WeightLoaderError.invalidTensor("\(name): entry is not an object")
                }
                guard let dtype = entry["dtype"] as? String else {
                    throw WeightLoaderError.invalidTensor("\(name): missing dtype")
                }
                guard dtype == "F16" || dtype == "F32" else {
                    throw WeightLoaderError.unsupportedDType(dtype)
                }
                guard let shapeRaw = entry["shape"] as? [Any] else {
                    throw WeightLoaderError.invalidTensor("\(name): missing shape")
                }
                let shape = try shapeRaw.map { value -> Int in
                    guard let number = value as? NSNumber, number.int64Value >= 0,
                          number.int64Value <= Int64(Int.max) else {
                        throw WeightLoaderError.invalidTensor("\(name): invalid shape")
                    }
                    return Int(number.int64Value)
                }
                guard let offsets = entry["data_offsets"] as? [Any], offsets.count == 2,
                      let startNumber = offsets[0] as? NSNumber,
                      let endNumber = offsets[1] as? NSNumber else {
                    throw WeightLoaderError.invalidTensor("\(name): invalid data_offsets")
                }

                let start64 = startNumber.int64Value
                let end64 = endNumber.int64Value
                guard start64 >= 0, end64 >= start64,
                      start64 <= Int64(Int.max), end64 <= Int64(Int.max) else {
                    throw WeightLoaderError.invalidTensor("\(name): invalid offsets")
                }
                let start = Int(start64)
                let end = Int(end64)
                guard start <= data.count - payloadBase,
                      end <= data.count - payloadBase else {
                    throw WeightLoaderError.truncatedTensor(name)
                }

                let byteCount = end - start
                let elementSize = dtype == "F16" ? 2 : 4
                let expectedCount = try checkedElementCount(shape)
                guard expectedCount <= Int.max / elementSize,
                      expectedCount * elementSize == byteCount else {
                    throw WeightLoaderError.invalidTensor("\(name): shape does not match byte count")
                }

                let bytes = data.subdata(in: (payloadBase + start)..<(payloadBase + end))
                guard let buffer = device.makeBuffer(bytes: [UInt8](bytes), length: byteCount,
                                                      options: [.storageModeShared]) else {
                    throw WeightLoaderError.allocationFailed(name)
                }

                newTensors[name] = WeightTensor(name: name, dtype: dtype, shape: shape,
                                                 byteOffset: start, byteCount: byteCount)
                newBuffers[name] = buffer
            }
        }

        tensors = newTensors
        buffers = newBuffers
    }

    private func readUInt64LE(_ data: Data, offset: Int) throws -> UInt64 {
        guard offset >= 0, offset <= data.count - 8 else {
            throw WeightLoaderError.invalidHeader("missing header length")
        }
        return data[offset..<offset + 8].enumerated().reduce(UInt64(0)) { result, item in
            result | (UInt64(item.element) << UInt64(item.offset * 8))
        }
    }

    private func checkedElementCount(_ shape: [Int]) throws -> Int {
        var result = 1
        for dimension in shape {
            guard dimension >= 0 else {
                throw WeightLoaderError.invalidTensor("shape contains a negative dimension")
            }
            if dimension == 0 {
                return 0
            }
            guard result <= Int.max / dimension else {
                throw WeightLoaderError.invalidTensor("shape element count overflows Int")
            }
            result *= dimension
        }
        return result
    }
}
