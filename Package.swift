// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "LatticeRuntime",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "LatticeRuntime",
            path: "runtime"
        )
    ]
)
