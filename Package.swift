// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "FastCollision",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "FastCollision", targets: ["FastCollision"]),
        .library(name: "FastCollisionC", type: .dynamic, targets: ["FastCollisionC"]),
        .executable(name: "fcd-bench", targets: ["fcd-bench"]),
        .executable(name: "fcd-ccd-bench", targets: ["fcd-ccd-bench"]),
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
                .copy("Resources/Bvh8.metal"),
                .copy("Resources/GridHash.metal"),
                .copy("Resources/MeshletKnn.metal"),
                .copy("Resources/fcd_ccd_common.h"),
                .copy("Resources/MeshletCcd.metal"),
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
        .executableTarget(
            name: "fcd-ccd-bench",
            dependencies: ["FastCollision"]
        ),
        .testTarget(name: "OracleTests", dependencies: ["fcd-bench", "FastCollision"]),
        .testTarget(name: "FastCollisionTests", dependencies: ["FastCollision"]),
    ],
    swiftLanguageVersions: [.v5],
    cxxLanguageStandard: .cxx17
)
