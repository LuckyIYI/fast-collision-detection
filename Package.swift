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
            name: "FastCollision",
            resources: [
                .copy("Resources/StKnn.metal"),
                .copy("Resources/Bvh8.metal"),
                .copy("Resources/ConvLine.metal"),
                .copy("Resources/MaterialRegister.metal"),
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
    ],
    swiftLanguageVersions: [.v5]
)
