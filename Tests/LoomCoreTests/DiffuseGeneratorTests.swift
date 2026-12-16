import CoreML
import Foundation
import ImageIO
import LoomNative
import os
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
        let sawProgress = OSAllocatedUnfairLock(initialState: false)
        let run = try await project.trainDiffuseGenerator(datasetID: id, settings: settings) { event in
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
        XCTAssertEqual(defaults.sourceResolutionLevels, 0)
        XCTAssertEqual(defaults.cropsPerHighResImage, 1)
        XCTAssertEqual(defaults.batchSize, 1)
        XCTAssertEqual(defaults.gradientAccumulationSteps, 1)
        XCTAssertTrue(defaults.flipCrops)
        XCTAssertTrue(defaults.cacheImagesInMemory)

        let legacyJSON = """
        {"cropSize": 256, "samplesPerMaterial": 4, "flipHorizontal": true, "validationFraction": 0.2, "earlyStoppingPatience": 3, "epochs": 10, "width": 32, "learningRate": 0.0002, "seed": 42}
        """
        let decoded = try JSONDecoder().decode(DiffuseGeneratorSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.imageSize, 256)
        XCTAssertEqual(decoded.sourceResolutionLevels, 0)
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
        XCTAssertEqual(multiPlan.optimizerStepsPerEpoch, 5)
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

    func testBricksTopologyParitySixtyTwoUpdatesBatchAccumulationAndProjectPersistence() async throws {
        // Test ProjectSettings seeding & independent persistence (ignores legacy validation keys cleanly)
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
            "validationFraction" : 0.1,
            "flipCrops" : true,
            "augmentationRefresh" : "per_sample",
            "imageCacheLimitMB" : 52384
          }
        }
        """
        var persisted = try JSONDecoder().decode(ProjectSettings.self, from: Data(projectJSON.utf8))
        XCTAssertEqual(persisted.diffuseGenerator.sourceResolutionLevels, 5)
        XCTAssertEqual(persisted.diffuseGenerator.width, 48)
        XCTAssertEqual(persisted.diffuseGenerator.imageCacheLimitMB, 52384)
        XCTAssertEqual(persisted.diffuseGenerator.epochs, 1)
        XCTAssertTrue(persisted.diffuseGenerator.flipCrops)

        persisted.diffuseGenerator.epochs = 17
        persisted.diffuseGenerator.batchSize = 2
        let roundTripped = try JSONDecoder().decode(ProjectSettings.self, from: JSONEncoder().encode(persisted))
        XCTAssertEqual(roundTripped.diffuseGenerator.epochs, 17)
        XCTAssertEqual(roundTripped.diffuseGenerator.batchSize, 2)
        XCTAssertEqual(roundTripped.training.epochs, 1)

        // Build Bricks-topology fixture: 15 folders (11x4 tiers, 1x3 tiers, 3x5 tiers = 62 items)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("diffgen-bricks62-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        func makeTier(_ folder: URL, name: String, width: Int, height: Int, category: String) throws {
            let area = width * height
            let diff = [Float](repeating: 0.4, count: 3 * area)
            let depth = [Float](repeating: 0.5, count: area)
            let diffURL = folder.appendingPathComponent("\(name)_diff.png")
            let depthURL = folder.appendingPathComponent("\(name)_disp.png")
            try ModelTestImage.writePNG(diff, channels: 3, width: width, height: height, to: diffURL)
            try ModelTestImage.writePNG(depth, channels: 1, width: width, height: height, to: depthURL)
            try ImageMetadataStore.write(.init(pairingKey: name, role: .diffuse, category: category), to: diffURL)
            try ImageMetadataStore.write(.init(pairingKey: name, role: .depth, category: category), to: depthURL)
        }

        // 11 folders x 4 tiers (32, 64, 128, 256)
        for i in 0..<11 {
            let folder = root.appendingPathComponent("Brick4Tier_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for tier in [32, 64, 128, 256] {
                try makeTier(folder, name: "b\(i)_\(tier)", width: tier, height: tier, category: "Bricks")
            }
        }
        // Add an extra untagged file inside one Bricks folder to ensure it does not drop the folder
        let untagged = root.appendingPathComponent("Brick4Tier_0/extra_untagged.png")
        try ModelTestImage.writePNG([Float](repeating: 0.2, count: 3 * 32 * 32), channels: 3, width: 32, height: 32, to: untagged)
        try ImageMetadataStore.write(.init(pairingKey: "extra", role: .diffuse, category: nil), to: untagged)

        // 1 folder x 3 tiers (64x32, 128x64, 256x128)
        let rectFolder = root.appendingPathComponent("Brick3Tier")
        try FileManager.default.createDirectory(at: rectFolder, withIntermediateDirectories: true)
        for tier in [32, 64, 128] {
            try makeTier(rectFolder, name: "rect_\(tier)", width: tier * 2, height: tier, category: "Bricks")
        }

        // 3 folders x 5 tiers (32, 64, 128, 256, 512)
        for i in 0..<3 {
            let folder = root.appendingPathComponent("Brick5Tier_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for tier in [32, 64, 128, 256, 512] {
                try makeTier(folder, name: "b5_\(i)_\(tier)", width: tier, height: tier, category: "Bricks")
            }
        }

        let project = try LoomProject(sourceFolder: root)
        let snap = try await project.snapshot()
        let bricksID = ImageMetadataStore.categoryID("Bricks")

        var trainTabSettings = TrainingSettings(imageSize: 32, sourceResolutionLevels: 5, epochs: 1, batchSize: 1,
            learningRate: 0.0001, modelWidth: 48, modelBlocks: 1, gradientAccumulationSteps: 1,
            modelArchitecture: TrainingNetwork.compactNAFV2Shared.rawValue, cropsPerHighResImage: 1)
        trainTabSettings.validationFraction = 0
        let trainingPlan = try XCTUnwrap(snap.trainingPlan(datasetID: bricksID, map: .depth, settings: trainTabSettings))
        XCTAssertEqual(trainingPlan.eligiblePairCount, 62)
        XCTAssertEqual(trainingPlan.trainingPairCount, 62)
        XCTAssertEqual(trainingPlan.optimizerStepsPerEpoch, 62)
        XCTAssertEqual(trainingPlan.totalOptimizerUpdates, 62)

        var defaultGenSettings = DiffuseGeneratorSettings()
        defaultGenSettings.imageSize = 32
        defaultGenSettings.epochs = 1
        let defaultGenPlan = DiffuseGeneratorPlan.plan(images: snap.images, datasetID: bricksID, settings: defaultGenSettings)
        XCTAssertEqual(defaultGenPlan.sourceMaterialCount, 15)
        XCTAssertEqual(defaultGenPlan.eligibleCount, 62)
        XCTAssertEqual(defaultGenPlan.trainingCount, 62)
        XCTAssertEqual(defaultGenPlan.optimizerStepsPerEpoch, 62)
        XCTAssertEqual(defaultGenPlan.totalOptimizerUpdates, 62)

        // Batch accumulation math check: 62 items / (batch 2 * accum 2 = 4) = 16 updates/epoch
        var accumSettings = defaultGenSettings
        accumSettings.width = 8
        accumSettings.batchSize = 2
        accumSettings.gradientAccumulationSteps = 2
        let accumPlan = DiffuseGeneratorPlan.plan(images: snap.images, datasetID: bricksID, settings: accumSettings)
        XCTAssertEqual(accumPlan.batchesPerEpoch, 31)
        XCTAssertEqual(accumPlan.optimizerStepsPerEpoch, 16)
        XCTAssertEqual(accumPlan.totalOptimizerUpdates, 16)

        // Execute full 62-step 1-epoch Bricks run
        var run62Settings = defaultGenSettings
        run62Settings.width = 8
        let run62 = try await project.trainDiffuseGenerator(datasetID: bricksID, settings: run62Settings) { _ in }
        XCTAssertEqual(run62.materialCount, 15)
        XCTAssertEqual(run62.sourceImageCount, 62)
        XCTAssertEqual(run62.updates, 62)

        // Execute batch + accumulation run (batchSize 2 * gradientAccumulationSteps 2 = 16 updates)
        let runAccum = try await project.trainDiffuseGenerator(datasetID: bricksID, settings: accumSettings) { _ in }
        XCTAssertEqual(runAccum.updates, accumPlan.totalOptimizerUpdates)
        XCTAssertTrue(runAccum.loss.isFinite)
    }

    func testSaveCheckpointSaveAndStopExactResumeCheckpointExportAndDeletion() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("diffgen-ckpt-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        var originalHashes: [URL: String] = [:]
        for i in 0..<4 {
            let folder = root.appendingPathComponent("BrickMat_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let url = folder.appendingPathComponent("brick\(i)_diff.png")
            let rgb = (0..<(3 * 128 * 128)).map { Float(($0 + i * 17) % 41) / 42 }
            try ModelTestImage.writePNG(rgb, channels: 3, width: 128, height: 128, to: url)
            try ImageMetadataStore.write(.init(pairingKey: "brick_\(i)", role: .diffuse, category: "Bricks"), to: url)
            originalHashes[url] = try NativeFileHash.sha256(url)
        }

        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        var settings = DiffuseGeneratorSettings()
        settings.imageSize = 64
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 2 // 4 images * 2 crops = 8 updates/epoch
        settings.epochs = 2               // 16 total updates
        settings.width = 8
        settings.seed = 42
        settings.useEMA = true
        settings.exportEMAWeights = true
        settings.checkpointEveryEpochs = 10

        // 1. Uninterrupted fixed-seed baseline
        let baseline = try await project.trainDiffuseGenerator(
            datasetID: datasetID, settings: settings, start: .fresh, runLabel: "Baseline"
        ) { _ in }
        XCTAssertEqual(baseline.updates, 16)
        let baselineWeights = try NativeWeights.read(
            from: project.projectFolder.appendingPathComponent("diffuse-generators/\(baseline.id)/weights.safetensors")
        )

        // 2. Live Save Checkpoint mid-run (training continues to completion with immutable revisions)
        let queuedSave = OSAllocatedUnfairLock(initialState: false)
        let midReceiptTask = OSAllocatedUnfairLock<Task<TrainingCheckpointReceipt, Error>?>(initialState: nil)
        let continuedRun = try await project.trainDiffuseGenerator(
            datasetID: datasetID, settings: settings, start: .fresh, runLabel: "Mid Checkpoint"
        ) { event in
            if event.type == "progress", (event.update ?? 0) >= 1 {
                let shouldTrigger = queuedSave.withLock { state in
                    guard !state else { return false }
                    state = true
                    return true
                }
                if shouldTrigger {
                    midReceiptTask.withLock {
                        $0 = Task { @MainActor in try await project.saveTrainingCheckpoint(stopAfterSaving: false) }
                    }
                }
            }
        }
        XCTAssertEqual(continuedRun.updates, 16)
        let midReceipt = try await XCTUnwrap(midReceiptTask.withLock { $0 }).value
        XCTAssertFalse(midReceipt.stopped)
        XCTAssertGreaterThanOrEqual(midReceipt.completedUpdates, 1)
        let continuedVersions = try await project.diffuseGeneratorVersions(datasetID: datasetID)
        let continuedVer = try XCTUnwrap(continuedVersions.first { $0.id == continuedRun.id })
        XCTAssertGreaterThanOrEqual(continuedVer.checkpointVersions.count, 2)
        XCTAssertTrue(continuedVer.checkpointVersions.allSatisfy { $0.restoresOptimizer && $0.hasEMAWeights })

        // 3. Live Save & Stop mid-run -> stopped checkpoint inference, standalone export, and exact resume parity
        let queuedStop = OSAllocatedUnfairLock(initialState: false)
        let stopReceiptTask = OSAllocatedUnfairLock<Task<TrainingCheckpointReceipt, Error>?>(initialState: nil)
        var stoppedRunID: String?
        do {
            _ = try await project.trainDiffuseGenerator(
                datasetID: datasetID, settings: settings, start: .fresh, runLabel: "Stopped Run"
            ) { event in
                if event.type == "progress", (event.update ?? 0) >= 1 {
                    let shouldStop = queuedStop.withLock { state in
                        guard !state else { return false }
                        state = true
                        return true
                    }
                    if shouldStop {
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

        let partialDir = project.projectFolder.appendingPathComponent("diffuse-generators/\(partialID)")
        let stoppedDescriptor = try ExperimentalRunFiles.checkpointDescriptor(
            in: partialDir, projectID: await project.document.id,
            expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
            expectedArchitecture: NativeArchitecture.diffuseFlowIdentifier
        )
        XCTAssertEqual(stoppedDescriptor["status"] as? String, "saved_stopped")
        XCTAssertNotNil(stoppedDescriptor["resume_cursor"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: partialDir.appendingPathComponent("generator.json").path))

        // Generate directly from saved_stopped checkpoint
        let ckptSample = try await project.generateDiffuse(
            runID: partialID, source: .checkpoint, seed: 99, size: 1024, steps: 2
        ) { _ in }
        XCTAssertTrue(FileManager.default.fileExists(atPath: ckptSample.path))

        // Export saved checkpoint as standalone model without modifying original run
        let exportedFromCkpt = try await project.exportDiffuseGeneratorCheckpoint(runID: partialID)
        XCTAssertEqual(exportedFromCkpt.updates, stopReceipt.completedUpdates)
        XCTAssertEqual(exportedFromCkpt.lineage?.parentRunID, partialID)
        XCTAssertEqual(exportedFromCkpt.lineage?.source, .checkpoint)

        // Exact resume from saved_stopped checkpoint finishes epoch & matches uninterrupted baseline
        let resumedRun = try await project.trainDiffuseGenerator(
            datasetID: datasetID, settings: settings, start: .checkpoint(runID: partialID), runLabel: "Resumed Run"
        ) { _ in }
        XCTAssertEqual(resumedRun.updates, 16)
        XCTAssertEqual(resumedRun.lineage?.parentRunID, partialID)
        XCTAssertEqual(resumedRun.lineage?.source, .checkpoint)
        let resumedWeights = try NativeWeights.read(
            from: project.projectFolder.appendingPathComponent("diffuse-generators/\(resumedRun.id)/weights.safetensors")
        )
        XCTAssertEqual(resumedWeights.keys.sorted(), baselineWeights.keys.sorted())
        for key in baselineWeights.keys {
            for (lhs, rhs) in zip(try XCTUnwrap(resumedWeights[key]).values, try XCTUnwrap(baselineWeights[key]).values) {
                XCTAssertEqual(lhs, rhs, accuracy: 2e-5)
            }
        }

        // Continue from exported model with random seed -1 -> fresh optimizer & inherits prior work
        var freshContSettings = settings
        freshContSettings.seed = -1
        freshContSettings.epochs = 1
        let modelContinued = try await project.trainDiffuseGenerator(
            datasetID: datasetID, settings: freshContSettings,
            start: .model(runID: exportedFromCkpt.id), runLabel: "Continued Export"
        ) { _ in }
        XCTAssertEqual(modelContinued.lineage?.parentRunID, exportedFromCkpt.id)
        XCTAssertEqual(modelContinued.lineage?.source, .model)
        XCTAssertEqual(modelContinued.priorUpdates, stopReceipt.completedUpdates)
        XCTAssertEqual(modelContinued.updates, stopReceipt.completedUpdates + 8)

        // Metadata rename/notes + isolated deletion (keeps unrelated map runs & originals)
        try await project.updateDiffuseGeneratorMetadata(runID: resumedRun.id, name: "Bricks Best Flow", notes: "Matched baseline")
        let renamed = try await project.diffuseGeneratorVersions(datasetID: datasetID).first { $0.id == resumedRun.id }
        XCTAssertEqual(renamed?.label, "Bricks Best Flow")
        XCTAssertEqual(renamed?.notes, "Matched baseline")

        let sentinelMapDir = project.projectFolder.appendingPathComponent("runs/" + UUID().uuidString.lowercased())
        try FileManager.default.createDirectory(at: sentinelMapDir, withIntermediateDirectories: true)
        let trashedPaths = OSAllocatedUnfairLock<[URL]>(initialState: [])
        let deletion = try await project.deleteDiffuseGeneratorRuns(runIDs: [partialID]) { url in
            trashedPaths.withLock { $0.append(url) }
            try FileManager.default.removeItem(at: url)
            return nil
        }
        XCTAssertEqual(deletion.runIDs, [partialID])
        XCTAssertEqual(trashedPaths.withLock { $0.map(\.lastPathComponent) }, [partialID])
        XCTAssertFalse(FileManager.default.fileExists(atPath: partialDir.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: sentinelMapDir.path))
        for (url, expectedHash) in originalHashes {
            XCTAssertEqual(try NativeFileHash.sha256(url), expectedHash)
        }
    }
}
