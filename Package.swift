// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "FastCollision",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "FastCollision", targets: ["FastCollision"]),
        .library(name: "FastCollisionC", type: .dynamic, targets: ["FastCollisionC"]),
        .executable(name: "fcd-bench", targets: ["fcd-bench"]),
    ],
    targets: [
        .target(
            name: "FastCollisionCore",
            path: "core",
            sources: ["src"],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("include"),
                .headerSearchPath("src"),
            ]
        ),
        .target(
            name: "FastCollision",
            dependencies: ["FastCollisionCore"],
            resources: [
                .copy("Resources/fcd_gpu_common.h"),
                .copy("Resources/StKnn.metal"),
                .copy("Resources/StKnnSmall.metal"),
                .copy("Resources/SignedTransport.metal"),
                .copy("Resources/Bvh8.metal"),
                .copy("Resources/GridHash.metal"),
                .copy("Resources/MeshletKnn.metal"),
                .copy("Resources/Segments.metal"),
                .copy("Resources/DirectedVt.metal"),
            ]
        ),
        .target(
            name: "FastCollisionC",
            dependencies: ["FastCollision"]
        ),
        .executableTarget(
            name: "fcd-bench",
            dependencies: ["FastCollision"]
        ),
        .testTarget(name: "OracleTests", dependencies: ["fcd-bench", "FastCollision"]),
        .testTarget(name: "FastCollisionTests", dependencies: ["FastCollision", "FastCollisionC"]),
    ],
    swiftLanguageVersions: [.v5],
    cxxLanguageStandard: .cxx17
)
