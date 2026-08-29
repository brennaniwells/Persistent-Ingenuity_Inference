// Phase 4: kernel cache.
//
// Key design goal restated from the plan: hash(model_id + shape + quant)
// -> cache key; first run compiles and writes a .metallib to disk; every
// run after that loads directly and skips `xcrun metal` entirely. This is
// the one phase of the whole project that's genuinely simple to get
// right -- it's just a hash, a directory, and a file-exists check -- so
// unlike the kernels above, this should not need hardware debugging.

import Foundation
import CryptoKit

struct KernelCacheKey: Hashable {
    let modelId: String
    let kernelName: String     // e.g. "rmsnorm_qkv_f16"
    let shapeSignature: String // e.g. "hidden=4096,qkv_dim=6144"
    let quantType: String

    var digest: String {
        let raw = "\(modelId)|\(kernelName)|\(shapeSignature)|\(quantType)"
        let hash = SHA256.hash(data: Data(raw.utf8))
        return hash.compactMap { String(format: "%02x", $0) }.joined()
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

    private func metallibPath(for key: KernelCacheKey) -> URL {
        cacheDir.appendingPathComponent("\(key.digest).metallib")
    }

    /// Returns a path to a compiled .metallib for this key, compiling and
    /// caching it first if it doesn't already exist on disk.
    func resolveMetallib(for key: KernelCacheKey) throws -> URL {
        let cached = metallibPath(for: key)
        if FileManager.default.fileExists(atPath: cached.path) {
            return cached
        }

        let sourcePath = kernelsSourceDir.appendingPathComponent("\(key.kernelName).metal")
        guard FileManager.default.fileExists(atPath: sourcePath.path) else {
            throw KernelCacheError.sourceNotFound(sourcePath.path)
        }

        let airPath = cacheDir.appendingPathComponent("\(key.digest).air")

        try runProcess("/usr/bin/xcrun",
                        ["-sdk", "macosx", "metal", "-c", sourcePath.path, "-o", airPath.path])
        try runProcess("/usr/bin/xcrun",
                        ["-sdk", "macosx", "metallib", airPath.path, "-o", cached.path])

        try? FileManager.default.removeItem(at: airPath) // .air is an intermediate, not needed after linking
        return cached
    }

    private func runProcess(_ launchPath: String, _ args: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: launchPath)
        process.arguments = args
        let errPipe = Pipe()
        process.standardError = errPipe
        try process.run()
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            let errStr = String(data: errData, encoding: .utf8) ?? "unknown compile error"
            throw KernelCacheError.compileFailed(errStr)
        }
    }

    /// Wipes the entire cache. Useful when kernel source changes but the
    /// shape signature didn't (the hash wouldn't pick up a source edit
    /// automatically -- this is a known gap, see note in README).
    func clearAll() throws {
        if FileManager.default.fileExists(atPath: cacheDir.path) {
            try FileManager.default.removeItem(at: cacheDir)
            try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        }
    }
}
