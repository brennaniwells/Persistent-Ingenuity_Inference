// Phase 4: kernel cache.
//
// Cache keys include the Metal source fingerprint so editing a kernel cannot
// accidentally reuse a stale metallib. The source hash is intentionally part
// of the digest rather than relying on a manual model/version bump.

import Foundation
import CryptoKit

struct KernelCacheKey: Hashable {
    let modelId: String
    let kernelName: String
    let shapeSignature: String
    let quantType: String
    let sourceFingerprint: String

    init(modelId: String, kernelName: String, shapeSignature: String,
         quantType: String, sourceFingerprint: String = "unhashed") {
        self.modelId = modelId
        self.kernelName = kernelName
        self.shapeSignature = shapeSignature
        self.quantType = quantType
        self.sourceFingerprint = sourceFingerprint
    }

    func digest(using sourceData: Data? = nil) -> String {
        let sourceHash: String
        if let sourceData {
            let hash = SHA256.hash(data: sourceData)
            sourceHash = hash.map { String(format: "%02x", $0) }.joined()
        } else {
            sourceHash = sourceFingerprint
        }
        let raw = "\(modelId)|\(kernelName)|\(shapeSignature)|\(quantType)|\(sourceHash)"
        let hash = SHA256.hash(data: Data(raw.utf8))
        return hash.map { String(format: "%02x", $0) }.joined()
    }
}

enum KernelCacheError: Error {
    case sourceNotFound(String)
    case compileFailed(String)
}

final class KernelCache {
    let cacheDir: URL
    let kernelsSourceDir: URL

    init(kernelsSourceDir: URL) {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        self.cacheDir = base.appendingPathComponent("Lattice", isDirectory: true)
        self.kernelsSourceDir = kernelsSourceDir
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
    }

    private func sourceURL(for key: KernelCacheKey) -> URL {
        kernelsSourceDir.appendingPathComponent("\(key.kernelName).metal")
    }

    private func metallibPath(for digest: String) -> URL {
        cacheDir.appendingPathComponent("\(digest).metallib")
    }

    /// Resolves a kernel plan through the cache, using the plan's canonical
    /// function name and shape signature. The source bytes are hashed inside
    /// `resolveMetallib(for:)`, so edits invalidate the cached metallib.
    func resolveMetallib(for plan: KernelDispatchPlan,
                         modelId: String,
                         quantType: String = "f16") throws -> URL {
        let key = KernelCacheKey(
            modelId: modelId,
            kernelName: plan.kernelFunctionName,
            shapeSignature: plan.modelShapeSignature,
            quantType: quantType)
        return try resolveMetallib(for: key)
    }

    func resolveMetallib(for key: KernelCacheKey) throws -> URL {
        let sourcePath = sourceURL(for: key)
        guard FileManager.default.fileExists(atPath: sourcePath.path) else {
            throw KernelCacheError.sourceNotFound(sourcePath.path)
        }

        let sourceData = try Data(contentsOf: sourcePath, options: [.mappedIfSafe])
        let digest = key.digest(using: sourceData)
        let cached = metallibPath(for: digest)
        if FileManager.default.fileExists(atPath: cached.path) { return cached }

        let airPath = cacheDir.appendingPathComponent("\(digest).air")
        try runProcess("/usr/bin/xcrun",
                       ["-sdk", "macosx", "metal", "-c", sourcePath.path, "-o", airPath.path])
        try runProcess("/usr/bin/xcrun",
                       ["-sdk", "macosx", "metallib", airPath.path, "-o", cached.path])
        try? FileManager.default.removeItem(at: airPath)
        return cached
    }

    private func runProcess(_ launchPath: String, _ args: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: launchPath)
        process.arguments = args
        let errPipe = Pipe()
        process.standardError = errPipe
        do {
            try process.run()
        } catch {
            throw KernelCacheError.compileFailed("failed to launch \(launchPath): \(error.localizedDescription)")
        }
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            let errStr = String(data: errData, encoding: .utf8) ?? "unknown compile error"
            throw KernelCacheError.compileFailed(errStr)
        }
    }

    func clearAll() throws {
        if FileManager.default.fileExists(atPath: cacheDir.path) {
            try FileManager.default.removeItem(at: cacheDir)
            try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        }
    }
}
