// swift-tools-version:6.0
// Qwen4Core is Metal-free and builds/tests on Linux. Qwen4Metal compiles its
// Metal code only where `canImport(Metal)`; on Linux it exposes stubs.
import PackageDescription

let package = Package(
    name: "qwen4-ipad-engine",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "Qwen4Core", targets: ["Qwen4Core"]),
        .library(name: "Qwen4Metal", targets: ["Qwen4Metal"]),
        .executable(name: "qbench", targets: ["qbench"]),
    ],
    targets: [
        .target(name: "Qwen4Core"),
        .target(
            name: "Qwen4Metal",
            dependencies: ["Qwen4Core"],
            resources: [.copy("Kernels/Qwen4Kernels.metal")]
        ),
        .executableTarget(name: "qbench", dependencies: ["Qwen4Core", "Qwen4Metal"]),
        // Fixtures live in Tests/Fixtures and are located via #filePath.
        .testTarget(name: "Qwen4CoreTests", dependencies: ["Qwen4Core"]),
    ],
    swiftLanguageModes: [.v5]
)
