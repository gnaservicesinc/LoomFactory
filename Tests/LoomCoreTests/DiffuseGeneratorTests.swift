import CoreML
import Foundation
import ImageIO
import LoomNative
import XCTest
@testable import LoomCore

@MainActor
final class DiffuseGeneratorTests: XCTestCase {
    func testCategoryTrainingRandomDrawsReloadAndIdentity() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("Test Material")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let source = folder.appendingPathComponent("wall_diff.png")
        let rgb = (0..<(3 * 1024 * 1024)).map { Float($0 % 31) / 32 }
        try ModelTestImage.writePNG(rgb, channels: 3, width: 1024, height: 1024, to: source)
        try ImageMetadataStore.write(.init(pairingKey: "wall", role: .diffuse, category: "Brick"), to: source)
        let original = try NativeFileHash.sha256(source)
        let project = try LoomProject(sourceFolder: root)
        var settings = DiffuseGeneratorSettings()
        settings.width = 16
        settings.imageSize = 128
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 2
        settings.epochs = 1
        let id = ImageMetadataStore.categoryID("Brick")
        let run = try await project.trainDiffuseGenerator(datasetID: id, settings: settings) { _ in }
        XCTAssertEqual(run.materialCount, 1)
        XCTAssertEqual(run.sourceImageCount, 1)
        XCTAssertEqual(run.updates, 2)
        XCTAssertTrue(run.loss.isFinite)
        XCTAssertGreaterThanOrEqual(run.settings.seed, 0)
        XCTAssertEqual(run.requestedSeed, -1)
        let reopened = try LoomProject(sourceFolder: root)
        let snapshot = try await reopened.snapshot()
        XCTAssertEqual(DiffuseGeneratorRun.saved(in: snapshot), [run])
        XCTAssertTrue(snapshot.artifacts.isEmpty)
        let a = try await reopened.generateDiffuse(runID: run.id, seed: 77, size: 1024, steps: 3) { _ in }
        let b = try await reopened.generateDiffuse(runID: run.id, seed: 77, size: 1024, steps: 3) { _ in }
        let c = try await reopened.generateDiffuse(runID: run.id, seed: -1, size: 1024, steps: 3) { _ in }
        let first = try NativeImages.readRGB(from: a)
        XCTAssertEqual(first.width, 1024)
        XCTAssertEqual(first.height, 1024)
        XCTAssertNotEqual(a, b)
        XCTAssertTrue(try first.values == NativeImages.readRGB(from: b).values)
        XCTAssertFalse(try first.values == NativeImages.readRGB(from: c).values)
        XCTAssertEqual(original, try NativeFileHash.sha256(source))
        let model = a.deletingLastPathComponent().deletingLastPathComponent()
        try Data([0]).write(to: model.appendingPathComponent("weights.safetensors"))
        do {
            _ = try await reopened.generateDiffuse(runID: run.id, seed: 1, size: 1024, steps: 3) { _ in }
            XCTFail("Changed generator weights should be rejected")
        } catch { XCTAssertTrue(error.localizedDescription.contains("changed")) }
    }

    func testNativeCoreMLVelocityParityAndSeparateProduct() throws {
        let architecture = try DiffuseGeneratorSettings().architecture
        XCTAssertEqual(architecture.product.inputChannels, 4)
        XCTAssertEqual(architecture.outputChannels, 3)
        XCTAssertTrue(architecture.isCompactV2)
        XCTAssertThrowsError(try NativeArchitecture(mapKind: "depth", width: 16, blocks: 1, identifier: architecture.identifier))
        XCTAssertThrowsError(try NativeArchitecture(mapKind: architecture.mapKind, width: 16, blocks: 1))
        let session = try NativeTrainingSession(architecture: architecture,
            options: try NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 7)
        let input: [Float] = (0..<(4 * 96 * 96)).map { index in
            Float((index * 113) % 251) / 125 - 1
        }
        let expected = try session.predict(input: input, batchSize: 1, height: 96, width: 96)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        let compiled = try NativeCoreML.export(weights: session.weights(), architecture: architecture, imageSize: 1024, to: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: config)
        let array = try MLMultiArray(shape: [1, 4, 96, 96], dataType: .float32)
        input.withUnsafeBytes { array.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let response = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["noisy_rgb_time": MLFeatureValue(multiArray: array)]))
        let velocity = try XCTUnwrap(response.featureValue(for: "velocity")?.multiArrayValue)
        XCTAssertEqual(velocity.count, expected.count)
        let error = expected.indices.map { abs(expected[$0] - velocity[$0].floatValue) }.max()!
        XCTAssertLessThan(error, 0.0005)
    }

    func testDefaultsMultiResolutionLevelsDistinctCropsAndLegacyDecoding() async throws {
        let defaults = DiffuseGeneratorSettings()
        XCTAssertEqual(defaults.imageSize, 1024)
        XCTAssertEqual(defaults.sourceResolutionLevels, 1)
        XCTAssertEqual(defaults.cropsPerHighResImage, 1)
        XCTAssertFalse(defaults.flipCrops)
        XCTAssertTrue(defaults.cacheImagesInMemory)

        let legacyJSON = """
        {"cropSize": 256, "samplesPerMaterial": 4, "flipHorizontal": true, "epochs": 10, "width": 32, "learningRate": 0.0002, "seed": 42}
        """
        let decoded = try JSONDecoder().decode(DiffuseGeneratorSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.imageSize, 256)
        XCTAssertEqual(decoded.cropsPerHighResImage, 4)
        XCTAssertTrue(decoded.flipCrops)
        XCTAssertNil(decoded.validationIssue)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("diffgen-multires-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("Brick01")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for side in [128, 256] {
            let file = folder.appendingPathComponent("brick_\(side)_diff.png")
            let rgb = (0..<(3 * side * side)).map { Float($0 % 29) / 30 }
            try ModelTestImage.writePNG(rgb, channels: 3, width: side, height: side, to: file)
            try ImageMetadataStore.write(.init(pairingKey: "brick_\(side)", role: .diffuse, category: "Bricks"), to: file)
        }
        let project = try LoomProject(sourceFolder: root)
        let snap = try await project.snapshot()
        let datasetID = ImageMetadataStore.categoryID("Bricks")

        var baseSettings = DiffuseGeneratorSettings()
        baseSettings.imageSize = 128
        baseSettings.sourceResolutionLevels = 1
        baseSettings.cropsPerHighResImage = 4
        let basePlan = DiffuseGeneratorPlan.plan(images: snap.images, datasetID: datasetID, settings: baseSettings)
        XCTAssertEqual(basePlan.materialCount, 1)
        XCTAssertEqual(basePlan.sourceImageCount, 1)
        XCTAssertEqual(basePlan.visitsPerEpoch, 1)

        var multiSettings = baseSettings
        multiSettings.width = 16
        multiSettings.epochs = 1
        multiSettings.sourceResolutionLevels = 2
        multiSettings.flipCrops = true
        multiSettings.seed = 42
        let multiPlan = DiffuseGeneratorPlan.plan(images: snap.images, datasetID: datasetID, settings: multiSettings)
        XCTAssertEqual(multiPlan.materialCount, 1)
        XCTAssertEqual(multiPlan.sourceImageCount, 2)
        XCTAssertEqual(multiPlan.visitsPerEpoch, 5)
        XCTAssertEqual(multiPlan.resolutions.map(\.width), [128, 256])

        var aug = NativeAugmentationPlan(seed: 42, cropRefresh: "per_epoch", augmentationRefresh: "per_epoch")
        let origins = try (0..<4).map { slot -> String in
            let c = try aug.transform(sampleID: "hi", epoch: 0, width: 256, height: 256, size: 128,
                                      flip: false, rotate: false, repeatIndex: slot, repeatsPerEpoch: 4)
            return "\(c.x),\(c.y)"
        }
        XCTAssertEqual(Set(origins).count, 4)

        let run = try await project.trainDiffuseGenerator(datasetID: datasetID, settings: multiSettings) { _ in }
        XCTAssertEqual(run.materialCount, 1)
        XCTAssertEqual(run.sourceImageCount, 2)
        XCTAssertEqual(run.updates, 5)
    }
}
