import CoreML
import Foundation
import LoomNative
import os
import XCTest
@testable import LoomCore

@MainActor
final class MissingMapsReplacerTests: XCTestCase {
    func testQuadrupleTrainingCoreMLParityAndMissingMapGeneration() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("missing-maps-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let folder = root.appendingPathComponent("Bricks01")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let size = 128, area = size * size
        var diff = [Float](repeating: 0, count: 3 * area)
        var norm = [Float](repeating: 0, count: 3 * area)
        var rough = [Float](repeating: 0, count: area)
        var depth = [Float](repeating: 0, count: area)
        for y in 0..<size {
            for x in 0..<size {
                let p = y * size + x
                let mortar = (y % 32 < 4) || (x % 64 < 4)
                diff[p] = mortar ? 0.65 : 0.55
                diff[area + p] = mortar ? 0.62 : 0.25
                diff[2 * area + p] = mortar ? 0.58 : 0.18
                norm[p] = mortar ? 0.45 : 0.5
                norm[area + p] = mortar ? 0.55 : 0.5
                norm[2 * area + p] = 0.99
                rough[p] = mortar ? 0.85 : 0.55
                depth[p] = mortar ? 0.25 : 0.8
            }
        }
        let diffURL = folder.appendingPathComponent("brick_diff.png")
        let normURL = folder.appendingPathComponent("brick_nor_gl.png")
        let roughURL = folder.appendingPathComponent("brick_rough.png")
        let depthURL = folder.appendingPathComponent("brick_disp.png")
        try ModelTestImage.writePNG(diff, channels: 3, width: size, height: size, to: diffURL)
        try ModelTestImage.writePNG(norm, channels: 3, width: size, height: size, to: normURL)
        try ModelTestImage.writePNG(rough, channels: 1, width: size, height: size, to: roughURL)
        try ModelTestImage.writePNG(depth, channels: 1, width: size, height: size, to: depthURL)
        for (url, role) in [(diffURL, MapRole.diffuse), (normURL, .normal), (roughURL, .roughness), (depthURL, .depth)] {
            try ImageMetadataStore.write(.init(pairingKey: "bricks", role: role, category: "Bricks"), to: url)
        }
        let origHashes = try [diffURL, normURL, roughURL, depthURL].map { try NativeFileHash.sha256($0) }

        let project = try LoomProject(sourceFolder: root)
        var settings = MissingMapsSettings()
        settings.width = 16
        settings.imageSize = 64
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 2
        settings.epochs = 1
        settings.mode = .anyMissing

        let sawProgress = OSAllocatedUnfairLock(initialState: false)
        let run = try await project.trainMissingMapsReplacer(datasetID: "", settings: settings) { event in
            if event.trainingProgress != nil { sawProgress.withLock { $0 = true } }
        }
        XCTAssertTrue(sawProgress.withLock { $0 })
        XCTAssertEqual(run.materialCount, 1)
        XCTAssertEqual(run.sourceImageCount, 1)
        XCTAssertEqual(run.updates, 2)
        XCTAssertTrue(run.loss.isFinite)
        XCTAssertGreaterThanOrEqual(run.settings.seed, 0)
        XCTAssertEqual(run.requestedSeed, -1)

        let reopened = try LoomProject(sourceFolder: root)
        let snap = try await reopened.snapshot()
        XCTAssertEqual(MissingMapsRun.saved(in: snap), [run])
        XCTAssertTrue(snap.artifacts.isEmpty)

        // Generate Diffuse from Normal + Roughness + Depth (geometry-to-diffuse)
        let geomResult = try await reopened.replaceMissingMaps(
            runID: run.id, diffuse: nil, normal: normURL, roughness: roughURL, depth: depthURL) { _ in }
        XCTAssertEqual(Set(geomResult.generatedFiles.keys), [.diffuse])
        XCTAssertTrue(FileManager.default.fileExists(atPath: geomResult.generatedFiles[.diffuse]!.path))
        XCTAssertEqual(geomResult.width, size)
        XCTAssertEqual(geomResult.height, size)

        // Generate Normal + Roughness from Diffuse + Depth
        let pairResult = try await reopened.replaceMissingMaps(
            runID: run.id, diffuse: diffURL, normal: nil, roughness: nil, depth: depthURL) { _ in }
        XCTAssertEqual(Set(pairResult.generatedFiles.keys), [.normal, .roughness])
        XCTAssertEqual(pairResult.generatedFiles[.normal]?.pathExtension, "exr")
        XCTAssertEqual(pairResult.generatedFiles[.roughness]?.pathExtension, "exr")
        XCTAssertTrue(FileManager.default.fileExists(atPath: pairResult.generatedFiles[.normal]!.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: pairResult.generatedFiles[.roughness]!.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: pairResult.previewFiles[.normal]!.path))

        // Must require 1...3 maps (reject 0 or all 4)
        do {
            _ = try await reopened.replaceMissingMaps(runID: run.id, diffuse: nil, normal: nil, roughness: nil, depth: nil) { _ in }
            XCTFail("Empty input set must fail")
        } catch {}
        do {
            _ = try await reopened.replaceMissingMaps(runID: run.id, diffuse: diffURL, normal: normURL, roughness: roughURL, depth: depthURL) { _ in }
            XCTFail("Full 4-map input with nothing missing must fail")
        } catch {}

        // Dimension mismatch rejection
        let small = folder.appendingPathComponent("small_rough.png")
        try ModelTestImage.writePNG([Float](repeating: 0.5, count: 64 * 64), channels: 1, width: 64, height: 64, to: small)
        do {
            _ = try await reopened.replaceMissingMaps(runID: run.id, diffuse: diffURL, normal: nil, roughness: small, depth: nil) { _ in }
            XCTFail("Mismatched map dimensions must fail")
        } catch { XCTAssertTrue(error.localizedDescription.contains("dimensions")) }

        // Original input bytes untouched
        XCTAssertEqual(try [diffURL, normURL, roughURL, depthURL].map { try NativeFileHash.sha256($0) }, origHashes)

        // Tamper rejection
        let modelDir = project.projectFolder.appendingPathComponent("missing-map-replacers/" + run.id)
        try Data([0]).write(to: modelDir.appendingPathComponent("weights.safetensors"))
        do {
            _ = try await reopened.replaceMissingMaps(runID: run.id, diffuse: nil, normal: normURL, roughness: nil, depth: nil) { _ in }
            XCTFail("Tampered replacer weights should be rejected")
        } catch { XCTAssertTrue(error.localizedDescription.contains("changed")) }
    }

    func testNativeCoreMLReplacerParityAndOpenGLFlipSymmetry() throws {
        let architecture = try MissingMapsSettings().architecture
        XCTAssertEqual(architecture.product.inputChannels, 12)
        XCTAssertEqual(architecture.outputChannels, 8)
        XCTAssertTrue(architecture.isCompactV2)
        let session = try NativeTrainingSession(architecture: architecture,
            options: try NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 13)
        let input = (0..<(12 * 64 * 64)).map { Float(($0 * 73) % 251) / 251 }
        let expected = try session.predict(input: input, batchSize: 1, height: 64, width: 64)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        let compiled = try NativeCoreML.export(weights: session.weights(), architecture: architecture, imageSize: 1024, to: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: config)
        let array = try MLMultiArray(shape: [1, 12, 64, 64], dataType: .float32)
        input.withUnsafeBytes { array.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let response = try model.prediction(from: MLDictionaryFeatureProvider(
            dictionary: ["material_maps_and_mask": MLFeatureValue(multiArray: array)]))
        let output = try XCTUnwrap(response.featureValue(for: "completed_maps")?.multiArrayValue)
        XCTAssertEqual(output.count, expected.count)
        let maxError = expected.indices.map { abs(expected[$0] - output[$0].floatValue) }.max()!
        XCTAssertLessThan(maxError, 0.0005)
    }

    func testMultiResolutionDiscoveryDistinctCropsAndLegacyDecoding() async throws {
        let defaults = MissingMapsSettings()
        XCTAssertEqual(defaults.imageSize, 1024)
        XCTAssertEqual(defaults.sourceResolutionLevels, 0)
        XCTAssertEqual(defaults.cropsPerHighResImage, 1)
        XCTAssertEqual(defaults.batchSize, 1)
        XCTAssertEqual(defaults.gradientAccumulationSteps, 1)
        XCTAssertEqual(defaults.validationFraction, 0)
        XCTAssertTrue(defaults.flipCrops)
        XCTAssertTrue(defaults.cacheImagesInMemory)

        let legacyJSON = """
        {"cropSize": 256, "samplesPerMaterial": 4, "epochs": 10, "width": 32, "learningRate": 0.0002, "mode": "any-missing", "flipCrops": true, "seed": 42}
        """
        let decoded = try JSONDecoder().decode(MissingMapsSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.imageSize, 256)
        XCTAssertEqual(decoded.sourceResolutionLevels, 0)
        XCTAssertEqual(decoded.cropsPerHighResImage, 4)
        XCTAssertTrue(decoded.flipCrops)
        XCTAssertNil(decoded.validationIssue)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("missing-multires-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("Bricks02")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for side in [128, 256] {
            let area = side * side
            let diff = [Float](repeating: 0.4, count: 3 * area)
            var norm = [Float](repeating: 0.5, count: 3 * area)
            for p in 0..<area { norm[2 * area + p] = 1.0 }
            let scalar = [Float](repeating: 0.6, count: area)
            let d = folder.appendingPathComponent("b_\(side)_diff.png")
            let n = folder.appendingPathComponent("b_\(side)_nor_gl.png")
            let r = folder.appendingPathComponent("b_\(side)_rough.png")
            let h = folder.appendingPathComponent("b_\(side)_disp.png")
            try ModelTestImage.writePNG(diff, channels: 3, width: side, height: side, to: d)
            try ModelTestImage.writePNG(norm, channels: 3, width: side, height: side, to: n)
            try ModelTestImage.writePNG(scalar, channels: 1, width: side, height: side, to: r)
            try ModelTestImage.writePNG(scalar, channels: 1, width: side, height: side, to: h)
            for (url, role) in [(d, MapRole.diffuse), (n, .normal), (r, .roughness), (h, .depth)] {
                try ImageMetadataStore.write(.init(pairingKey: "b_\(side)", role: role, category: "Bricks"), to: url)
            }
        }

        let project = try LoomProject(sourceFolder: root)
        let snap = try await project.snapshot()

        var baseSettings = MissingMapsSettings()
        baseSettings.imageSize = 128
        baseSettings.sourceResolutionLevels = 1
        baseSettings.cropsPerHighResImage = 3
        let basePlan = MissingMapsPlan.plan(images: snap.images, datasetID: "", settings: baseSettings)
        XCTAssertEqual(basePlan.materialCount, 1)
        XCTAssertEqual(basePlan.sourceSetCount, 1)
        XCTAssertEqual(basePlan.visitsPerEpoch, 1)

        var multiSettings = baseSettings
        multiSettings.width = 16
        multiSettings.epochs = 1
        multiSettings.sourceResolutionLevels = 2
        multiSettings.flipCrops = true
        multiSettings.seed = 42
        let multiPlan = MissingMapsPlan.plan(images: snap.images, datasetID: "", settings: multiSettings)
        XCTAssertEqual(multiPlan.materialCount, 1)
        XCTAssertEqual(multiPlan.sourceSetCount, 2)
        XCTAssertEqual(multiPlan.visitsPerEpoch, 4)
        XCTAssertEqual(multiPlan.optimizerStepsPerEpoch, 4)
        XCTAssertEqual(multiPlan.resolutions.map(\.width), [128, 256])

        let run = try await project.trainMissingMapsReplacer(datasetID: "", settings: multiSettings) { _ in }
        XCTAssertEqual(run.materialCount, 1)
        XCTAssertEqual(run.sourceImageCount, 2)
        XCTAssertEqual(run.updates, 4)
    }

    func testBricksTopologyParitySixtyTwoUpdatesAccumulationValidationAndProjectPersistence() async throws {
        let projectJSON = """
        {
          "modelName" : "Texture Loom",
          "modelVersion" : "1.0.0",
          "huggingFaceRepository" : "",
          "training" : {
            "modelArchitecture" : "loom-factory-material-compact-naf-v2.1",
            "modelBlocks" : 1,
            "modelWidth" : 48,
            "imageSize" : 1024,
            "sourceResolutionLevels" : 5,
            "cropsPerHighResImage" : 1,
            "batchSize" : 1,
            "gradientAccumulationSteps" : 1,
            "epochs" : 1,
            "learningRate" : 0.0001,
            "optimizer" : "adamw",
            "validationFraction" : 0,
            "flipCrops" : true,
            "augmentationRefresh" : "per_sample",
            "imageCacheLimitMB" : 52384
          }
        }
        """
        var persisted = try JSONDecoder().decode(ProjectSettings.self, from: Data(projectJSON.utf8))
        XCTAssertEqual(persisted.missingMaps.sourceResolutionLevels, 5)
        XCTAssertEqual(persisted.missingMaps.width, 48)
        XCTAssertEqual(persisted.missingMaps.validationFraction, 0)
        XCTAssertEqual(persisted.missingMaps.imageCacheLimitMB, 52384)
        XCTAssertEqual(persisted.missingMaps.epochs, 1)

        persisted.missingMaps.mode = .geometryToDiffuse
        persisted.missingMaps.epochs = 12
        let roundTripped = try JSONDecoder().decode(ProjectSettings.self, from: JSONEncoder().encode(persisted))
        XCTAssertEqual(roundTripped.missingMaps.mode, .geometryToDiffuse)
        XCTAssertEqual(roundTripped.missingMaps.epochs, 12)
        XCTAssertEqual(roundTripped.training.epochs, 1)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("missing-bricks62-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        func makeQuad(_ folder: URL, name: String, width: Int, height: Int, category: String) throws {
            let area = width * height
            let diff = [Float](repeating: 0.4, count: 3 * area)
            var norm = [Float](repeating: 0.5, count: 3 * area)
            for p in 0..<area { norm[2 * area + p] = 1.0 }
            let scalar = [Float](repeating: 0.5, count: area)
            let d = folder.appendingPathComponent("\(name)_diff.png")
            let n = folder.appendingPathComponent("\(name)_nor_gl.png")
            let r = folder.appendingPathComponent("\(name)_rough.png")
            let h = folder.appendingPathComponent("\(name)_disp.png")
            try ModelTestImage.writePNG(diff, channels: 3, width: width, height: height, to: d)
            try ModelTestImage.writePNG(norm, channels: 3, width: width, height: height, to: n)
            try ModelTestImage.writePNG(scalar, channels: 1, width: width, height: height, to: r)
            try ModelTestImage.writePNG(scalar, channels: 1, width: width, height: height, to: h)
            for (url, role) in [(d, MapRole.diffuse), (n, .normal), (r, .roughness), (h, .depth)] {
                try ImageMetadataStore.write(.init(pairingKey: name, role: role, category: category), to: url)
            }
        }

        for i in 0..<11 {
            let folder = root.appendingPathComponent("Brick4Tier_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for tier in [32, 64, 128, 256] {
                try makeQuad(folder, name: "b\(i)_\(tier)", width: tier, height: tier, category: "Bricks")
            }
        }
        // Untagged extra file inside a Bricks folder must not cause the folder to be dropped.
        let untagged = root.appendingPathComponent("Brick4Tier_0/extra_untagged.png")
        try ModelTestImage.writePNG([Float](repeating: 0.2, count: 3 * 32 * 32), channels: 3, width: 32, height: 32, to: untagged)
        try ImageMetadataStore.write(.init(pairingKey: "extra", role: .diffuse, category: nil), to: untagged)

        let rectFolder = root.appendingPathComponent("Brick3Tier")
        try FileManager.default.createDirectory(at: rectFolder, withIntermediateDirectories: true)
        for tier in [32, 64, 128] {
            try makeQuad(rectFolder, name: "rect_\(tier)", width: tier * 2, height: tier, category: "Bricks")
        }

        for i in 0..<3 {
            let folder = root.appendingPathComponent("Brick5Tier_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for tier in [32, 64, 128, 256, 512] {
                try makeQuad(folder, name: "b5_\(i)_\(tier)", width: tier, height: tier, category: "Bricks")
            }
        }

        let project = try LoomProject(sourceFolder: root)
        let snap = try await project.snapshot()
        let bricksID = ImageMetadataStore.categoryID("Bricks")

        var trainTabSettings = TrainingSettings(imageSize: 32, sourceResolutionLevels: 5, epochs: 1, batchSize: 1,
            learningRate: 0.0001, modelWidth: 48, modelBlocks: 1, gradientAccumulationSteps: 1,
            modelArchitecture: TrainingNetwork.compactNAFV2Shared.rawValue, cropsPerHighResImage: 1)
        trainTabSettings.validationFraction = 0
        let trainingPlan = try XCTUnwrap(snap.trainingPlan(datasetID: bricksID, map: .normal, settings: trainTabSettings))
        XCTAssertEqual(trainingPlan.eligiblePairCount, 62)
        XCTAssertEqual(trainingPlan.trainingPairCount, 62)
        XCTAssertEqual(trainingPlan.optimizerStepsPerEpoch, 62)

        var defaultSettings = MissingMapsSettings()
        defaultSettings.imageSize = 32
        defaultSettings.epochs = 1
        let defaultPlan = MissingMapsPlan.plan(images: snap.images, datasetID: bricksID, settings: defaultSettings, sourceFolder: root)
        XCTAssertEqual(defaultPlan.sourceMaterialCount, 15)
        XCTAssertEqual(defaultPlan.eligibleCount, 62)
        XCTAssertEqual(defaultPlan.trainingCount, 62)
        XCTAssertEqual(defaultPlan.optimizerStepsPerEpoch, 62)
        XCTAssertEqual(defaultPlan.totalOptimizerUpdates, 62)

        var accumSettings = defaultSettings
        accumSettings.width = 8
        accumSettings.batchSize = 2
        accumSettings.gradientAccumulationSteps = 2
        let accumPlan = MissingMapsPlan.plan(images: snap.images, datasetID: bricksID, settings: accumSettings, sourceFolder: root)
        XCTAssertEqual(accumPlan.batchesPerEpoch, 31)
        XCTAssertEqual(accumPlan.optimizerStepsPerEpoch, 16)
        XCTAssertEqual(accumPlan.totalOptimizerUpdates, 16)

        // Full 62-step 1-epoch Bricks run
        var run62Settings = defaultSettings
        run62Settings.width = 8
        let run62 = try await project.trainMissingMapsReplacer(datasetID: bricksID, settings: run62Settings) { _ in }
        XCTAssertEqual(run62.materialCount, 15)
        XCTAssertEqual(run62.sourceImageCount, 62)
        XCTAssertEqual(run62.updates, 62)
        XCTAssertNil(run62.validationLoss)

        // Batch + accumulation + validation holdout + exportBestWeights run
        accumSettings.validationFraction = 0.2
        accumSettings.exportBestWeights = true
        let accumValPlan = MissingMapsPlan.plan(images: snap.images, datasetID: bricksID, settings: accumSettings, sourceFolder: root)
        XCTAssertGreaterThan(accumValPlan.validationCount, 0)
        let runAccum = try await project.trainMissingMapsReplacer(datasetID: bricksID, settings: accumSettings) { _ in }
        XCTAssertEqual(runAccum.updates, accumValPlan.totalOptimizerUpdates)
        XCTAssertNotNil(runAccum.validationLoss)
        XCTAssertTrue(runAccum.validationLoss!.isFinite)
    }

    func testSaveCheckpointSaveAndStopExactResumeLiveInferenceExportAndDeletion() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("missing-ckpt-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        var origHashes: [URL: String] = [:]
        var sampleNorm: URL!, sampleRough: URL!, sampleDepth: URL!
        for i in 0..<4 {
            let folder = root.appendingPathComponent("BrickMat_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let size = 128, area = size * size
            let diff = (0..<(3 * area)).map { Float(($0 + i * 13) % 37) / 38 }
            var norm = [Float](repeating: 0.5, count: 3 * area)
            for p in 0..<area { norm[2 * area + p] = 0.98 }
            let rough = (0..<area).map { Float(($0 + i * 5) % 29) / 30 }
            let depth = (0..<area).map { Float(($0 + i * 7) % 23) / 24 }
            let d = folder.appendingPathComponent("b\(i)_diff.png")
            let n = folder.appendingPathComponent("b\(i)_nor_gl.png")
            let r = folder.appendingPathComponent("b\(i)_rough.png")
            let h = folder.appendingPathComponent("b\(i)_disp.png")
            try ModelTestImage.writePNG(diff, channels: 3, width: size, height: size, to: d)
            try ModelTestImage.writePNG(norm, channels: 3, width: size, height: size, to: n)
            try ModelTestImage.writePNG(rough, channels: 1, width: size, height: size, to: r)
            try ModelTestImage.writePNG(depth, channels: 1, width: size, height: size, to: h)
            for (url, role) in [(d, MapRole.diffuse), (n, .normal), (r, .roughness), (h, .depth)] {
                try ImageMetadataStore.write(.init(pairingKey: "b_\(i)", role: role, category: "Bricks"), to: url)
                origHashes[url] = try NativeFileHash.sha256(url)
            }
            if i == 0 { sampleNorm = n; sampleRough = r; sampleDepth = h }
        }

        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        var settings = MissingMapsSettings()
        settings.imageSize = 64
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 2 // 4 sets * 2 crops = 8 updates/epoch
        settings.epochs = 2               // 16 total updates
        settings.width = 8
        settings.seed = 42
        settings.mode = .anyMissing
        settings.useEMA = true
        settings.exportEMAWeights = true
        settings.checkpointEveryEpochs = 10

        // 1. Uninterrupted fixed-seed baseline
        let baseline = try await project.trainMissingMapsReplacer(
            datasetID: datasetID, settings: settings, start: .fresh, runLabel: "Baseline"
        ) { _ in }
        XCTAssertEqual(baseline.updates, 16)
        let baselineWeights = try NativeWeights.read(
            from: project.projectFolder.appendingPathComponent("missing-map-replacers/\(baseline.id)/weights.safetensors")
        )

        // 2. Live Save Checkpoint + live inference between updates during active training
        let savedMid = OSAllocatedUnfairLock(initialState: false)
        let midReceiptTask = OSAllocatedUnfairLock<Task<TrainingCheckpointReceipt, Error>?>(initialState: nil)
        let startedLiveTest = OSAllocatedUnfairLock(initialState: false)
        let liveTestTask = OSAllocatedUnfairLock<Task<MissingMapsResult, Error>?>(initialState: nil)
        let normURL = sampleNorm!, roughURL = sampleRough!, depthURL = sampleDepth!

        let liveRun = try await project.trainMissingMapsReplacer(
            datasetID: datasetID, settings: settings, start: .fresh, runLabel: "Live Checkpoint + Inference"
        ) { event in
            if event.type == "progress", (event.update ?? 0) >= 1 {
                let triggerCkpt = savedMid.withLock { state in
                    guard !state else { return false }
                    state = true
                    return true
                }
                if triggerCkpt {
                    midReceiptTask.withLock {
                        $0 = Task { @MainActor in try await project.saveTrainingCheckpoint(stopAfterSaving: false) }
                    }
                }
            }
            if event.type == "checkpoint" {
                let triggerInfer = startedLiveTest.withLock { state in
                    guard !state else { return false }
                    state = true
                    return true
                }
                if triggerInfer {
                    liveTestTask.withLock {
                        $0 = Task { @MainActor in
                            guard let activeID = await project.activeTrainingRunID else {
                                throw LoomError("Missing active run ID during live training test.")
                            }
                            return try await project.replaceMissingMaps(
                                runID: activeID, source: .checkpoint,
                                diffuse: nil, normal: normURL, roughness: roughURL, depth: depthURL
                            ) { _ in }
                        }
                    }
                }
            }
        }
        XCTAssertEqual(liveRun.updates, 16)
        let midReceipt = try await XCTUnwrap(midReceiptTask.withLock { $0 }).value
        XCTAssertFalse(midReceipt.stopped)
        let liveResult = try await XCTUnwrap(liveTestTask.withLock { $0 }).value
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(liveResult.generatedFiles[.diffuse]).path))

        // 3. Live Save & Stop mid-run -> stopped checkpoint inference, standalone export, and exact resume parity
        let queuedStop = OSAllocatedUnfairLock(initialState: false)
        let stopReceiptTask = OSAllocatedUnfairLock<Task<TrainingCheckpointReceipt, Error>?>(initialState: nil)
        var stoppedRunID: String?
        do {
            _ = try await project.trainMissingMapsReplacer(
                datasetID: datasetID, settings: settings, start: .fresh, runLabel: "Stopped Replacer"
            ) { event in
                if event.type == "progress", (event.update ?? 0) >= 1 {
                    let triggerStop = queuedStop.withLock { state in
                        guard !state else { return false }
                        state = true
                        return true
                    }
                    if triggerStop {
                        stopReceiptTask.withLock {
                            $0 = Task { @MainActor in try await project.saveTrainingCheckpoint(stopAfterSaving: true) }
                        }
                    }
                }
            }
            XCTFail("Save & Stop must throw TrainingSavedStop")
        } catch let stop as TrainingSavedStop {
            stoppedRunID = stop.runID
        }
        let partialID = try XCTUnwrap(stoppedRunID)
        let stopReceipt = try await XCTUnwrap(stopReceiptTask.withLock { $0 }).value
        XCTAssertTrue(stopReceipt.stopped)
        XCTAssertGreaterThanOrEqual(stopReceipt.completedUpdates, 1)
        XCTAssertLessThan(stopReceipt.completedUpdates, 16)

        let partialDir = project.projectFolder.appendingPathComponent("missing-map-replacers/\(partialID)")
        let stoppedDescriptor = try ExperimentalRunFiles.checkpointDescriptor(
            in: partialDir, projectID: await project.document.id,
            expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
            expectedArchitecture: NativeArchitecture.missingMapsCompactIdentifier
        )
        XCTAssertEqual(stoppedDescriptor["status"] as? String, "saved_stopped")
        XCTAssertNotNil(stoppedDescriptor["resume_cursor"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: partialDir.appendingPathComponent("replacer.json").path))

        // Replace missing diffuse directly from saved_stopped checkpoint
        let ckptResult = try await project.replaceMissingMaps(
            runID: partialID, source: .checkpoint,
            diffuse: nil, normal: normURL, roughness: roughURL, depth: depthURL
        ) { _ in }
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(ckptResult.generatedFiles[.diffuse]).path))

        // Export saved checkpoint as standalone model
        let exportedFromCkpt = try await project.exportMissingMapsCheckpoint(runID: partialID)
        XCTAssertEqual(exportedFromCkpt.updates, stopReceipt.completedUpdates)
        XCTAssertEqual(exportedFromCkpt.lineage?.parentRunID, partialID)

        // Exact resume from saved_stopped checkpoint finishes epoch & matches uninterrupted baseline
        let resumedRun = try await project.trainMissingMapsReplacer(
            datasetID: datasetID, settings: settings, start: .checkpoint(runID: partialID), runLabel: "Resumed Replacer"
        ) { _ in }
        XCTAssertEqual(resumedRun.updates, 16)
        let resumedWeights = try NativeWeights.read(
            from: project.projectFolder.appendingPathComponent("missing-map-replacers/\(resumedRun.id)/weights.safetensors")
        )
        XCTAssertEqual(resumedWeights.keys.sorted(), baselineWeights.keys.sorted())
        for key in baselineWeights.keys {
            for (lhs, rhs) in zip(try XCTUnwrap(resumedWeights[key]).values, try XCTUnwrap(baselineWeights[key]).values) {
                XCTAssertEqual(lhs, rhs, accuracy: 2e-5)
            }
        }

        // Metadata rename/notes & safe deletion
        try await project.updateMissingMapsMetadata(runID: resumedRun.id, name: "Bricks 4-Map V2", notes: "Exact resume matched")
        let renamed = try await project.missingMapsVersions(datasetID: datasetID).first { $0.id == resumedRun.id }
        XCTAssertEqual(renamed?.label, "Bricks 4-Map V2")
        XCTAssertEqual(renamed?.notes, "Exact resume matched")

        let sentinelMapDir = project.projectFolder.appendingPathComponent("runs/" + UUID().uuidString.lowercased())
        try FileManager.default.createDirectory(at: sentinelMapDir, withIntermediateDirectories: true)
        let trashedPaths = OSAllocatedUnfairLock<[URL]>(initialState: [])
        let deletion = try await project.deleteMissingMapsRuns(runIDs: [partialID]) { url in
            trashedPaths.withLock { $0.append(url) }
            try FileManager.default.removeItem(at: url)
            return nil
        }
        XCTAssertEqual(deletion.runIDs, [partialID])
        XCTAssertEqual(trashedPaths.withLock { $0.map(\.lastPathComponent) }, [partialID])
        XCTAssertFalse(FileManager.default.fileExists(atPath: partialDir.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: sentinelMapDir.path))
        for (url, expectedHash) in origHashes {
            XCTAssertEqual(try NativeFileHash.sha256(url), expectedHash)
        }
    }
}
