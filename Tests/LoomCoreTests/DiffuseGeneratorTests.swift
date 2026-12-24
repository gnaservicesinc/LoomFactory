import CoreML
import Foundation
import ImageIO
import LoomNative
import os
import XCTest
@testable import LoomCore

@MainActor
final class DiffuseGeneratorTests: XCTestCase {
    func testFlow24CompletedCheckpointRestartsCosineWithoutResettingAdam() async throws {
        try await checkFlow24Continuation(cascaded: false)
    }

    func testFlow24RefinerCheckpointRestoresStateOnlyToRefiner() async throws {
        try await checkFlow24Continuation(cascaded: true)
    }

    private func checkFlow24Continuation(cascaded: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("Stone")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let source = folder.appendingPathComponent("stone.png")
        let side = cascaded ? 128 : 64
        let rgb = (0..<(3 * side * side)).map { Float($0 % 59) / 59 }
        try ModelTestImage.writePNG(rgb, channels: 3, width: side, height: side, to: source)
        try ImageMetadataStore.write(.init(pairingKey: "stone", role: .diffuse, category: "Stone"), to: source)
        let project = try LoomProject(sourceFolder: root)
        let category = ImageMetadataStore.categoryID("Stone")
        var settings = DiffuseGeneratorSettings()
        settings.architectureMode = cascaded ? .cascaded : .singleStep
        settings.flowVersion = .v24
        settings.imageSize = side
        settings.width = 8
        settings.refinerWidth = 8
        settings.epochs = 2
        settings.refinerEpochs = 2
        settings.gradientAccumulationSteps = 1
        settings.learningRateSchedule = .cosine
        settings.minimumLearningRateRatio = 0
        settings.warmupUpdates = 0
        settings.useEMA = true
        settings.exportEMAWeights = false
        settings.seed = 91
        let first = try await project.trainDiffuseGenerator(datasetID: category, settings: settings) { _ in }
        let second = try await project.trainDiffuseGenerator(datasetID: category, settings: settings,
            start: .checkpoint(runID: first.id)) { _ in }
        let runs = project.projectFolder.appendingPathComponent("diffuse-generators")
        let dir = runs.appendingPathComponent(second.id)
        let saved = try NativeFactoryTraining.json(dir.appendingPathComponent("checkpoint.json"))
        let rows = try XCTUnwrap(saved["history"] as? [[String: Any]])
        XCTAssertEqual(rows.compactMap { $0["learning_rate"] as? Double },
                       cascaded ? [settings.learningRate, 0, settings.learningRate, 0] : [settings.learningRate, 0])
        XCTAssertEqual(saved["optimizer_updates"] as? Int, 4)
        let before = try NativeWeights.read(from: runs.appendingPathComponent(first.id + "/weights.safetensors"))
        let after = try NativeWeights.read(from: dir.appendingPathComponent("weights.safetensors"))
        XCTAssertNotEqual(before["output.bias"], after["output.bias"])
        if cascaded {
            let plan = try CheckpointCleanup.diffusePlan(run: second, directory: dir)
            XCTAssertGreaterThan(plan.checkpointCount, 0)
            XCTAssertFalse(plan.files.contains { $0.lastPathComponent.hasPrefix("base") })
            // Reopen at a real base save from the second run. Its refiner already
            // had two updates before this run, even though the base started at zero.
            let baseSave = try XCTUnwrap(try CheckpointArchive.descriptors(in: dir)
                .map { try NativeFactoryTraining.json($0) }
                .first { $0["stage"] as? String == "base" && $0["epochs_completed"] as? Int == 1 })
            XCTAssertEqual(baseSave["optimizer_updates"] as? Int, 1)
            XCTAssertNotNil(baseSave["pending_refiner"])
            try ExperimentalRunFiles.writeJSON(baseSave, to: dir.appendingPathComponent("checkpoint.json"))
            let resumed = try await project.trainDiffuseGenerator(datasetID: category, settings: settings,
                start: .checkpoint(runID: second.id)) { _ in }
            let replay = runs.appendingPathComponent(resumed.id)
            let replaySave = try NativeFactoryTraining.json(replay.appendingPathComponent("checkpoint.json"))
            XCTAssertEqual(replaySave["optimizer_updates"] as? Int, 4)
            for key in ["weights_sha256", "optimizer_sha256", "ema_weights_sha256", "base_weights_sha256"] {
                XCTAssertEqual(try XCTUnwrap(replaySave[key] as? String), try XCTUnwrap(saved[key] as? String), key)
            }
            try Data("damaged".utf8).write(to: dir.appendingPathComponent("initial-refiner-weights.safetensors"))
            do {
                _ = try await project.trainDiffuseGenerator(datasetID: category, settings: settings,
                    start: .checkpoint(runID: second.id)) { _ in }
                XCTFail("A damaged pending refiner cannot be replaced with random weights")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("Stage 2 refiner"), error.localizedDescription)
            }
        } else {
            let ema = dir.appendingPathComponent(try XCTUnwrap(saved["ema_weights_path"] as? String))
            let bytes = try Data(contentsOf: ema)
            try Data("corrupt".utf8).write(to: ema)
            XCTAssertThrowsError(try CheckpointCleanup.diffusePlan(run: second, directory: dir))
            try bytes.write(to: ema)
            let plan = try CheckpointCleanup.diffusePlan(run: second, directory: dir)
            XCTAssertGreaterThan(plan.checkpointCount, 0)
            let prefix = "diffuse/stone/demo/" + second.id
            var blobs = [PublishedRegistry.Info.Blob]()
            var files = [PublishedRegistry.Manifest.Entry.File]()
            for filename in ["generator.json", "generator.mlmodel", "weights.safetensors"] {
                let url = dir.appendingPathComponent(filename)
                let size = Int64(try Data(contentsOf: url).count)
                let sha = try NativeFileHash.sha256(url)
                let path = prefix + "/" + filename
                blobs.append(.init(rfilename: path, size: size, blobId: "", lfs: .init(sha256: sha)))
                files.append(.init(path: path, sha256: sha, size: size))
            }
            let manifest = PublishedRegistry.Manifest(projectID: second.projectID, schema: "texture-loom-hf-manifest-v1",
                repository: "fixture/models", diffuse: [.init(datasetID: category, runID: second.id,
                architecture: second.architecture, pathPrefix: prefix, files: files)])
            let registry = PublishedRegistry(info: .init(sha: "fixture", siblings: blobs), manifest: manifest)
            try registry.verify(second, directory: dir)
            let incomplete = PublishedRegistry(info: .init(sha: "fixture", siblings: Array(blobs.dropLast())), manifest: manifest)
            XCTAssertThrowsError(try incomplete.verify(second, directory: dir))
            let invalid = blobs.removeLast()
            blobs.append(.init(rfilename: invalid.rfilename, size: invalid.size, blobId: "", lfs: .init(sha256: "mismatch")))
            let corrupt = PublishedRegistry(info: .init(sha: "fixture", siblings: blobs), manifest: manifest)
            XCTAssertThrowsError(try corrupt.verify(second, directory: dir))
            try await checkAutomaticCleanup(project: project, first: first, second: second,
                registry: registry, corrupt: corrupt, plan: plan)
            XCTAssertEqual(try CheckpointCleanup.diffusePlan(run: second, directory: dir).checkpointCount, 0)
            XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("pruned-checkpoints.json").path))
            XCTAssertEqual(try Data(contentsOf: ema), bytes)
            try registry.verify(second, directory: dir)
            let third = try await project.trainDiffuseGenerator(datasetID: category, settings: settings,
                start: .checkpoint(runID: second.id)) { _ in }
            XCTAssertEqual(third.priorUpdates, second.updates)
        }
    }

    private func checkAutomaticCleanup(project: LoomProject, first: DiffuseGeneratorRun, second: DiffuseGeneratorRun,
                                       registry: PublishedRegistry, corrupt: PublishedRegistry,
                                       plan: CheckpointCleanup.Plan) async throws {
        let repo = registry.manifest.repository
        let selected = DiffusePackageSelection(datasetID: second.datasetID, runID: second.id, name: "Stone")
        func push(_ release: PublishedRegistry, enabled: Bool = true, revision: String = "fixture") async -> String? {
            await project.cleanupAfterPush(enabled: enabled, submitted: [selected], repository: repo, revision: revision,
                                           progress: { _ in }, fetch: { _ in release })
        }
        // A release cannot nominate a run that is no longer selected.
        _ = await push(registry)
        try await project.setDiffuseModelSelection(datasetID: second.datasetID, runID: second.id, selected: true,
                                                  name: selected.name, description: "", defaultSize: selected.defaultSize)
        let disabled = await push(registry, enabled: false)
        XCTAssertNil(disabled)
        let changed = await push(registry, revision: "different")
        XCTAssertTrue(changed?.contains("does not match") == true)
        let failed = await push(corrupt)
        XCTAssertTrue(failed?.contains("Skipped Stone") == true)
        do {
            let lease = try TrainingQueueLease.requireExclusive(projectFolder: project.projectFolder)
            defer { withExtendedLifetime(lease) {} }
            let locked = await push(registry)
            XCTAssertTrue(locked?.contains("Another model operation") == true)
        }
        let offline = await project.cleanupAfterPush(enabled: true, submitted: [selected], repository: repo,
            revision: "fixture", progress: { _ in }, fetch: { _ in throw URLError(.notConnectedToInternet) })
        XCTAssertTrue(offline?.hasPrefix("Published.") == true)
        let cancelled = await Task {
            await project.cleanupAfterPush(enabled: true, submitted: [selected], repository: repo,
                revision: "fixture", progress: { _ in }, fetch: { _ in
                    withUnsafeCurrentTask { $0?.cancel() }
                    return registry
                })
        }.value
        XCTAssertTrue(cancelled?.contains("cancelled") == true)
        XCTAssertTrue(plan.files.allSatisfy { FileManager.default.fileExists(atPath: $0.path) })

        // A second selection has no matching release. Its files must survive
        // while the verified run is cleaned, including on a duplicate push.
        try await project.setDiffuseModelSelection(datasetID: first.datasetID, runID: first.id,
                                                  selected: true, name: "Other")
        let choices = try await project.selectedDiffuseModels()
        let other = project.projectFolder.appendingPathComponent("diffuse-generators/" + first.id)
        let before = try CheckpointArchive.descriptors(in: other)
        XCTAssertGreaterThan(before.count, 1)
        let message = await project.cleanupAfterPush(enabled: true, submitted: choices, repository: repo,
            revision: "fixture", progress: { _ in }, fetch: { _ in registry })
        XCTAssertTrue(message?.contains("Removed \(plan.checkpointCount) older") == true, message ?? "")
        XCTAssertTrue(message?.contains("Skipped Other") == true, message ?? "")
        XCTAssertTrue(plan.files.allSatisfy { !FileManager.default.fileExists(atPath: $0.path) })
        let repeated = await push(registry)
        XCTAssertTrue(repeated?.contains("No older checkpoints") == true)
        XCTAssertEqual(Set(try CheckpointArchive.descriptors(in: other)), Set(before))
    }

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
        settings.architectureMode = .legacyCompact
        settings.width = 16
        settings.imageSize = 128
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 2
        settings.gradientAccumulationSteps = 1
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
        var settings = DiffuseGeneratorSettings()
        settings.architectureMode = .legacyCompact
        let architecture = try settings.architecture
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
        XCTAssertEqual(defaults.architectureMode, .singleStep)
        XCTAssertEqual(defaults.flowVersion, .v24)
        XCTAssertEqual(defaults.targetMode, .diffuseOnly)
        XCTAssertEqual(defaults.imageSize, 1024)
        XCTAssertEqual(defaults.sourceResolutionLevels, 0)
        XCTAssertEqual(defaults.cropsPerHighResImage, 1)
        XCTAssertEqual(defaults.batchSize, 1)
        XCTAssertEqual(defaults.gradientAccumulationSteps, 16)
        XCTAssertEqual(defaults.width, 48)
        XCTAssertEqual(defaults.refinerWidth, 32)
        XCTAssertEqual(defaults.refinerEpochs, 50)
        XCTAssertEqual(defaults.learningRate, 0.0002, accuracy: 1e-8)
        XCTAssertEqual(defaults.learningRateSchedule, .cosine)
        XCTAssertEqual(defaults.warmupUpdates, 100)
        XCTAssertEqual(defaults.gradientClipPolicy, .fixed)
        XCTAssertEqual(defaults.gradientClipNorm, 1.0, accuracy: 1e-8)
        XCTAssertTrue(defaults.useEMA)
        XCTAssertTrue(defaults.circularRoll)
        XCTAssertTrue(defaults.exportLinearEXR)
        XCTAssertTrue(defaults.flipCrops)
        XCTAssertTrue(defaults.cacheImagesInMemory)

        let seeded = DiffuseGeneratorSettings.seeded(from: TrainingSettings())
        XCTAssertEqual(seeded.architectureMode, .singleStep)
        XCTAssertEqual(seeded.targetMode, .diffuseOnly)
        XCTAssertEqual(seeded.gradientAccumulationSteps, 16)
        XCTAssertTrue(seeded.useEMA)
        XCTAssertEqual(seeded.learningRateSchedule, .cosine)

        let legacyJSON = """
        {"cropSize": 256, "samplesPerMaterial": 4, "flipHorizontal": true, "validationFraction": 0.2, "earlyStoppingPatience": 3, "epochs": 10, "width": 32, "learningRate": 0.0002, "seed": 42}
        """
        let decoded = try JSONDecoder().decode(DiffuseGeneratorSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.flowVersion, .v24)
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
        multiSettings.cropsPerHighResImage = 4
        multiSettings.gradientAccumulationSteps = 1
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
        defaultGenSettings.architectureMode = .legacyCompact
        defaultGenSettings.imageSize = 32
        defaultGenSettings.gradientAccumulationSteps = 1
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
        settings.architectureMode = .legacyCompact
        settings.imageSize = 64
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 2 // 4 images * 2 crops = 8 updates/epoch
        settings.epochs = 2               // 16 total updates
        settings.width = 8
        settings.gradientAccumulationSteps = 1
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

    func testFlowV2SingleStepDiffuseAndLinearEXRExport() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("flowv2-diffuse-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("BrickWall")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let source = folder.appendingPathComponent("brick_wall_diff.png")
        let rgb = (0..<(3 * 128 * 128)).map { Float(($0 * 13) % 97) / 97 }
        try ModelTestImage.writePNG(rgb, channels: 3, width: 128, height: 128, to: source)
        try ImageMetadataStore.write(.init(pairingKey: "brick_wall", role: .diffuse, category: "Bricks"), to: source)
        let originalHash = try NativeFileHash.sha256(source)

        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        var settings = DiffuseGeneratorSettings()
        settings.architectureMode = .singleStep
        settings.targetMode = .diffuseOnly
        settings.imageSize = 128
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 1
        settings.width = 8
        settings.gradientAccumulationSteps = 1
        settings.epochs = 1
        settings.seed = 21
        settings.exportLinearEXR = true

        let run = try await project.trainDiffuseGenerator(datasetID: datasetID, settings: settings) { _ in }
        XCTAssertEqual(run.resolvedArchitectureMode, .singleStep)
        XCTAssertEqual(run.resolvedTargetMode, .diffuseOnly)
        XCTAssertEqual(run.product, NativeModelProduct.diffuseFlowV2.rawValue)
        XCTAssertEqual(run.architecture, NativeArchitecture.diffuseFlowUNetV24Identifier)
        XCTAssertEqual(run.sampler, DiffuseFlowV2.v24Identifier)
        XCTAssertEqual(run.updates, 1)

        let withEXR = try await project.generateMaterial(
            runID: run.id, source: .model, seed: 77, size: 1024, steps: 3, exportLinearEXR: true
        ) { _ in }
        XCTAssertFalse(withEXR.isBaseStagePreview)
        XCTAssertTrue(FileManager.default.fileExists(atPath: withEXR.diffusePNG.path))
        let exrURL = try XCTUnwrap(withEXR.diffuseLinearEXR)
        XCTAssertTrue(FileManager.default.fileExists(atPath: exrURL.path))
        XCTAssertNil(withEXR.normalEXR)

        let pngData = try NativeImages.readRGB(from: withEXR.diffusePNG)
        let exrData = try NativeImages.readRGB(from: exrURL)
        XCTAssertEqual(pngData.width, 1024)
        XCTAssertEqual(pngData.height, 1024)
        XCTAssertEqual(exrData.width, 1024)
        XCTAssertEqual(exrData.height, 1024)
        // NativeImages.readRGB converts linear EXR to sRGB [0,1] on read; verify exact round-trip parity.
        let maxDiff = zip(pngData.values, exrData.values).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(maxDiff, 1e-3)

        let noEXR = try await project.generateMaterial(
            runID: run.id, source: .model, seed: 77, size: 1024, steps: 3, exportLinearEXR: false
        ) { _ in }
        XCTAssertNil(noEXR.diffuseLinearEXR)
        XCTAssertEqual(try NativeFileHash.sha256(source), originalHash)
    }

    func testFlowV2JointPBRPlanTrainingAndOutputs() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("flowv2-pbr-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        var originalHashes: [URL: String] = [:]

        let pbrDir = root.appendingPathComponent("Cobble_01")
        try FileManager.default.createDirectory(at: pbrDir, withIntermediateDirectories: true)
        let maps: [(MapRole, String, Int, (Int) -> Float)] = [
            (.diffuse, "cobble_diff.png", 3, { Float(($0 * 7) % 53) / 53 }),
            (.normal, "cobble_nor_gl.png", 3, { i in i % 3 == 2 ? 0.9 : 0.5 }),
            (.roughness, "cobble_rough.png", 1, { Float(($0 * 3) % 41) / 41 * 0.8 + 0.1 }),
            (.depth, "cobble_disp.png", 1, { Float(($0 * 5) % 47) / 47 }),
        ]
        for (role, filename, channels, gen) in maps {
            let url = pbrDir.appendingPathComponent(filename)
            let values = (0..<(channels * 128 * 128)).map(gen)
            try ModelTestImage.writePNG(values, channels: channels, width: 128, height: 128, to: url)
            try ImageMetadataStore.write(.init(pairingKey: "cobble_01", role: role, category: "Bricks"), to: url)
            originalHashes[url] = try NativeFileHash.sha256(url)
        }
        // Extra diffuse-only material without normal/roughness/depth must be ignored by Joint PBR plan.
        let incompleteDir = root.appendingPathComponent("Cobble_Incomplete")
        try FileManager.default.createDirectory(at: incompleteDir, withIntermediateDirectories: true)
        let incompleteURL = incompleteDir.appendingPathComponent("incomplete_diff.png")
        try ModelTestImage.writePNG([Float](repeating: 0.4, count: 3 * 128 * 128), channels: 3, width: 128, height: 128, to: incompleteURL)
        try ImageMetadataStore.write(.init(pairingKey: "cobble_incomplete", role: .diffuse, category: "Bricks"), to: incompleteURL)
        originalHashes[incompleteURL] = try NativeFileHash.sha256(incompleteURL)

        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        let snapshot = try await project.snapshot()

        var settings = DiffuseGeneratorSettings()
        settings.architectureMode = .singleStep
        settings.targetMode = .jointPBR
        settings.imageSize = 128
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 1
        settings.width = 8
        settings.gradientAccumulationSteps = 1
        settings.epochs = 1
        settings.seed = 9

        let plan = DiffuseGeneratorPlan.plan(images: snapshot.images, datasetID: datasetID, settings: settings)
        XCTAssertTrue(plan.samples.first?.normalFile != nil)
        XCTAssertEqual(plan.sourceMaterialCount, 2)
        XCTAssertEqual(plan.trainingMaterialCount, 1)
        XCTAssertEqual(plan.trainingCount, 1)
        XCTAssertEqual(plan.unavailableMaterialCount, 1)

        let run = try await project.trainDiffuseGenerator(datasetID: datasetID, settings: settings) { _ in }
        XCTAssertEqual(run.resolvedTargetMode, .jointPBR)
        XCTAssertEqual(run.product, NativeModelProduct.pbrFlowV2.rawValue)
        XCTAssertEqual(run.architecture, NativeArchitecture.pbrFlowUNetV24Identifier)
        XCTAssertEqual(run.sampler, DiffuseFlowV2.v24Identifier)

        let result = try await project.generateMaterial(
            runID: run.id, source: .model, seed: 55, size: 1024, steps: 2, exportLinearEXR: true
        ) { _ in }
        XCTAssertTrue(FileManager.default.fileExists(atPath: result.diffusePNG.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.diffuseLinearEXR).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.normalEXR).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.normalPreviewPNG).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.roughnessEXR).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.roughnessPreviewPNG).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.heightEXR).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(result.heightPreviewPNG).path))

        let normalPreview = try NativeImages.readRGB(from: try XCTUnwrap(result.normalPreviewPNG))
        XCTAssertEqual(normalPreview.width, 1024)
        XCTAssertEqual(normalPreview.height, 1024)
        for (url, expectedHash) in originalHashes {
            XCTAssertEqual(try NativeFileHash.sha256(url), expectedHash)
        }
    }

    func testFlowV2CascadedTwoStageTrainingPreviewAndExactResume() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("flowv2-cascade-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        for i in 0..<2 {
            let folder = root.appendingPathComponent("Stone_\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let url = folder.appendingPathComponent("stone\(i)_diff.png")
            let rgb = (0..<(3 * 256 * 256)).map { Float(($0 + i * 23) % 59) / 59 }
            try ModelTestImage.writePNG(rgb, channels: 3, width: 256, height: 256, to: url)
            try ImageMetadataStore.write(.init(pairingKey: "stone_\(i)", role: .diffuse, category: "Stone"), to: url)
        }

        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Stone")
        var settings = DiffuseGeneratorSettings()
        settings.architectureMode = .cascaded
        settings.targetMode = .diffuseOnly
        settings.imageSize = 256
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 1
        settings.width = 8
        settings.refinerWidth = 8
        settings.epochs = 2        // 4 base updates (2 images * 2 epochs)
        settings.refinerEpochs = 1 // 2 refiner updates (2 images * 1 epoch)
        settings.gradientAccumulationSteps = 1
        settings.seed = 42

        // Save & Stop during Stage 1 (base) -> Stage 1 preview generation -> exact resume through Stage 2
        let queuedStop = OSAllocatedUnfairLock(initialState: false)
        let stopTask = OSAllocatedUnfairLock<Task<TrainingCheckpointReceipt, Error>?>(initialState: nil)
        var partialID: String?
        do {
            _ = try await project.trainDiffuseGenerator(datasetID: datasetID, settings: settings, start: .fresh) { event in
                if event.type == "progress", (event.update ?? 0) >= 1 {
                    let trigger = queuedStop.withLock { state -> Bool in
                        guard !state else { return false }
                        state = true
                        return true
                    }
                    if trigger {
                        stopTask.withLock {
                            $0 = Task { @MainActor in try await project.saveTrainingCheckpoint(stopAfterSaving: true) }
                        }
                    }
                }
            }
            XCTFail("Expected TrainingSavedStop during Stage 1")
        } catch let stop as TrainingSavedStop {
            partialID = stop.runID
        }
        let stoppedID = try XCTUnwrap(partialID)
        let stopReceipt = try await XCTUnwrap(stopTask.withLock { $0 }).value
        XCTAssertTrue(stopReceipt.stopped)

        let partialDir = project.projectFolder.appendingPathComponent("diffuse-generators/\(stoppedID)")
        let stoppedDescriptor = try ExperimentalRunFiles.checkpointDescriptor(
            in: partialDir, projectID: await project.document.id,
            expectedProducts: DiffuseGeneratorRun.validProducts,
            expectedArchitectures: DiffuseGeneratorRun.validArchitectures
        )
        XCTAssertEqual(stoppedDescriptor["stage"] as? String, "base")

        let stage1Preview = try await project.generateMaterial(
            runID: stoppedID, source: .checkpoint, seed: 11, size: 1024, steps: 2, exportLinearEXR: false
        ) { _ in }
        XCTAssertTrue(stage1Preview.isBaseStagePreview)
        XCTAssertEqual(stage1Preview.width, 256)
        XCTAssertEqual(stage1Preview.height, 256)
        XCTAssertTrue(FileManager.default.fileExists(atPath: stage1Preview.diffusePNG.path))

        let resumed = try await project.trainDiffuseGenerator(
            datasetID: datasetID, settings: settings, start: .checkpoint(runID: stoppedID), runLabel: "Cascaded Complete"
        ) { _ in }
        XCTAssertEqual(resumed.resolvedArchitectureMode, .cascaded)
        XCTAssertEqual(resumed.product, NativeModelProduct.diffuseCascadeRefinerV2.rawValue)
        XCTAssertEqual(resumed.architecture, NativeArchitecture.diffuseCascadeRefinerV24Identifier)
        XCTAssertEqual(resumed.baseArchitecture, NativeArchitecture.diffuseCascadeBaseV24Identifier)
        XCTAssertEqual(resumed.sampler, DiffuseFlowV2.v24Identifier)
        XCTAssertNotNil(resumed.baseWeightsSHA256)
        XCTAssertNotNil(resumed.baseCoreMLSHA256)
        XCTAssertGreaterThan(resumed.updates, stopReceipt.completedUpdates)

        let fullSample = try await project.generateMaterial(
            runID: resumed.id, source: .model, seed: 11, size: 1024, steps: 2, exportLinearEXR: true
        ) { _ in }
        XCTAssertFalse(fullSample.isBaseStagePreview)
        XCTAssertEqual(fullSample.width, 1024)
        XCTAssertEqual(fullSample.height, 1024)
        XCTAssertTrue(FileManager.default.fileExists(atPath: fullSample.diffusePNG.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(fullSample.diffuseLinearEXR).path))
    }

    func testFlowV21TimestepScheduleAndSamplingGridBounds() {
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: false, isCascadeBase: false, version: .v21), 3.0, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 256, isRefiner: false, isCascadeBase: true, version: .v21), 2.5, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: true, isCascadeBase: false, version: .v21), 2.0, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: false, isCascadeBase: false, version: .v2), 6.0, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: false, isCascadeBase: false, version: .v22), 2.0, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 256, isRefiner: false, isCascadeBase: true, version: .v22), 1.5, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: true, isCascadeBase: false, version: .v22), 1.5, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: false, isCascadeBase: false, version: .v23), 2.0, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 256, isRefiner: false, isCascadeBase: true, version: .v23), 1.5, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: true, isCascadeBase: false, version: .v23), 1.25, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: false, isCascadeBase: false, version: .v24), 2.0, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 256, isRefiner: false, isCascadeBase: true, version: .v24), 1.5, accuracy: 1e-6)
        XCTAssertEqual(DiffuseFlowV2.shiftAlpha(side: 1024, isRefiner: true, isCascadeBase: false, version: .v24), 1.25, accuracy: 1e-6)

        let times = DiffuseFlowV2.stratifiedWindowTimes(count: 64, alpha: 3.0, seed: 17, maxTime: 0.95)
        XCTAssertEqual(times.count, 64)
        XCTAssertTrue(times.allSatisfy { $0 >= 0.001 && $0 <= 0.95 + 1e-6 })

        let lnSingle = DiffuseFlowV2.stratifiedWindowTimes(count: 1, alpha: 2.0, seed: 17, maxTime: 0.999, useLogitNormal: true)
        XCTAssertEqual(lnSingle.count, 1)
        XCTAssertTrue(lnSingle[0] >= 0.001 && lnSingle[0] <= 0.999)

        let lnTimes = DiffuseFlowV2.stratifiedWindowTimes(count: 64, alpha: 2.0, seed: 17, maxTime: 0.999, useLogitNormal: true)
        XCTAssertEqual(lnTimes.count, 64)
        XCTAssertTrue(lnTimes.allSatisfy { $0 >= 0.001 && $0 <= 0.999 })
        XCTAssertTrue(lnTimes.contains { $0 < 0.2 })
        XCTAssertTrue(lnTimes.contains { $0 > 0.7 })

        let tbSingle = DiffuseFlowV2.stratifiedWindowTimes(count: 1, alpha: 2.0, seed: 17, maxTime: 0.999, useTailBalanced: true)
        XCTAssertEqual(tbSingle.count, 1)
        XCTAssertTrue(tbSingle[0] >= 0.001 && tbSingle[0] <= 0.999)

        let tbTimes = DiffuseFlowV2.stratifiedWindowTimes(count: 100, alpha: 2.0, seed: 17, maxTime: 0.999, useTailBalanced: true)
        XCTAssertEqual(tbTimes.count, 100)
        XCTAssertTrue(tbTimes.allSatisfy { $0 >= 0.001 && $0 <= 0.999 })
        XCTAssertGreaterThanOrEqual(tbTimes.filter { $0 < 0.15 }.count, 10)
        XCTAssertGreaterThanOrEqual(tbTimes.filter { $0 > 0.85 }.count, 10)

        for steps in [2, 32, 64, 100, 128] {
            let grid = DiffuseFlowV2.samplingGrid(steps: steps, alpha: 3.0, version: .v21, velocityDenomMin: 0.05)
            XCTAssertEqual(grid.count, steps + 1)
            XCTAssertEqual(grid.first ?? -1, 0, accuracy: 1e-6)
            XCTAssertEqual(grid.last ?? -1, 1, accuracy: 1e-6)
            XCTAssertLessThanOrEqual(grid[steps - 1], 0.95 + 1e-6)
            for idx in 0..<steps {
                XCTAssertLessThan(grid[idx], grid[idx + 1], "Sampling grid must be strictly increasing at step \(steps)")
            }

            let grid22 = DiffuseFlowV2.samplingGrid(steps: steps, alpha: 2.0, version: .v22, velocityDenomMin: 0.05)
            XCTAssertEqual(grid22.count, steps + 1)
            XCTAssertEqual(grid22.first ?? -1, 0, accuracy: 1e-6)
            XCTAssertEqual(grid22.last ?? -1, 1, accuracy: 1e-6)
            if steps == 100 {
                XCTAssertGreaterThan(grid22[steps - 1], 0.95)
            }
            for idx in 0..<steps {
                XCTAssertLessThan(grid22[idx], grid22[idx + 1], "v2.2 sampling grid must be strictly increasing at step \(steps)")
            }

            let grid23 = DiffuseFlowV2.samplingGrid(steps: steps, alpha: 2.0, version: .v23, velocityDenomMin: 0.05)
            XCTAssertEqual(grid23, grid22)

            let grid24 = DiffuseFlowV2.samplingGrid(steps: steps, alpha: 2.0, version: .v24, velocityDenomMin: 0.05)
            XCTAssertEqual(grid24, grid22)
        }
    }

    func testLegacyFlowV2CheckpointPreservesV2ArchitectureOnGenerateAndContinue() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("flowv2-legacy-preserve-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("BrickWall")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let source = folder.appendingPathComponent("brick_diff.png")
        let rgb = (0..<(3 * 128 * 128)).map { Float(($0 * 11) % 73) / 73 }
        try ModelTestImage.writePNG(rgb, channels: 3, width: 128, height: 128, to: source)
        try ImageMetadataStore.write(.init(pairingKey: "brick", role: .diffuse, category: "Bricks"), to: source)

        let project = try LoomProject(sourceFolder: root)
        let projectID = await project.document.id
        let datasetID = ImageMetadataStore.categoryID("Bricks")

        for (legacyID, expectedSampler) in [
            (NativeArchitecture.diffuseFlowUNetV2Identifier, DiffuseFlowV2.identifier),
            (NativeArchitecture.diffuseFlowUNetV21Identifier, DiffuseFlowV2.v21Identifier),
            (NativeArchitecture.diffuseFlowUNetV22Identifier, DiffuseFlowV2.v22Identifier),
            (NativeArchitecture.diffuseFlowUNetV23Identifier, DiffuseFlowV2.v23Identifier),
        ] {
            var settings = DiffuseGeneratorSettings()
            settings.architectureMode = .singleStep
            settings.targetMode = .diffuseOnly
            settings.imageSize = 128
            settings.sourceResolutionLevels = 1
            settings.cropsPerHighResImage = 1
            settings.width = 8
            settings.gradientAccumulationSteps = 1
            settings.epochs = 1
            settings.seed = 42

            let legacyArch = try NativeArchitecture(
                mapKind: NativeModelProduct.diffuseFlowV2.rawValue,
                width: 8, blocks: 1,
                identifier: legacyID
            )
            let session = try NativeTrainingSession(
                architecture: legacyArch,
                options: try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2, emaDecay: settings.emaDecay),
                seed: 42
            )
            let legacyRunID = UUID().uuidString.lowercased()
            let runDir = project.projectFolder.appendingPathComponent("diffuse-generators/\(legacyRunID)", isDirectory: true)
            try FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(settings).write(to: runDir.appendingPathComponent("settings.json"), options: .atomic)
            let runMeta = ExperimentalRunMetadataFile(
                projectID: projectID, runID: legacyRunID, product: legacyArch.mapKind,
                datasetID: datasetID, category: "Bricks", label: "Legacy \(legacyID)",
                createdAt: .now, settings: settings, requestedSeed: 42,
                lineage: nil, status: "completed"
            )
            try ExperimentalRunFiles.writeRunMetadata(runMeta, to: runDir)
            let settingsDict = try ExperimentalRunFiles.encodeDictionary(settings)
            let weights = try session.weights()
            let emaWeights = try session.emaWeights()
            let optState = try session.optimizerState()
            let weightsURL = runDir.appendingPathComponent("weights.safetensors")
            let coreMLURL = runDir.appendingPathComponent("generator.mlmodel")
            try NativeWeights.write(emaWeights ?? weights, to: weightsURL)
            let compiled = try NativeCoreML.export(weights: emaWeights ?? weights, architecture: legacyArch, imageSize: 128, to: coreMLURL)
            try? FileManager.default.removeItem(at: compiled)

            let descriptor: [String: Any] = [
                "schema": "loom-factory-checkpoint-v1",
                "status": "completed",
                "project_id": projectID,
                "dataset_id": datasetID,
                "dataset_name": "Bricks",
                "kind": "experimental",
                "product": legacyArch.mapKind,
                "architecture": legacyArch.identifier,
                "architecture_config": legacyArch.descriptor,
                "settings": settingsDict,
                "requested_seed": 42,
                "material_count": 1,
                "source_image_count": 1,
                "epochs_completed": 1,
                "updates": 1,
                "history": [[
                    "epoch": 1, "loss": 1.1, "learning_rate": 0.0002,
                    "update": 1, "mean_gradient_norm": 0.5, "peak_gradient_norm": 0.5,
                    "clipped_updates": 0, "optimizer_updates": 1, "gradient_clip_threshold": 1.0
                ]],
                "optimizer_updates": 0,
                "backend": "swift-mpsgraph-metal",
                "saved_at": ISO8601DateFormatter().string(from: .now)
            ]
            try TrainingCheckpointFiles.write(
                weights: weights, optimizer: optState, bestWeights: nil, emaWeights: emaWeights,
                descriptor: descriptor, directory: runDir
            )
            let legacyRun = DiffuseGeneratorRun(
                id: legacyRunID, projectID: projectID, datasetID: datasetID, category: "Bricks",
                settings: settings, createdAt: runMeta.createdAt, materialCount: 1, sourceImageCount: 1,
                updates: 1, loss: 1.1,
                weightsSHA256: try NativeFileHash.sha256(weightsURL),
                coreMLSHA256: try NativeFileHash.sha256(coreMLURL),
                architecture: legacyArch.identifier, product: legacyArch.mapKind,
                sampler: expectedSampler, requestedSeed: 42, label: "Legacy \(legacyID)",
                epochsCompleted: 1, priorEpochs: 0, priorUpdates: 0,
                architectureMode: .singleStep, targetMode: .diffuseOnly
            )
            try encoder.encode(legacyRun).write(to: runDir.appendingPathComponent("generator.json"), options: .atomic)

            // Generate from both saved model and checkpoint -> preserves v2 / v2.1
            let genFromModel = try await project.generateMaterial(
                runID: legacyRunID, source: .model, seed: 5, size: 1024, steps: 2, exportLinearEXR: false
            ) { _ in }
            XCTAssertTrue(FileManager.default.fileExists(atPath: genFromModel.diffusePNG.path))

            let genFromCkpt = try await project.generateMaterial(
                runID: legacyRunID, source: .checkpoint, seed: 5, size: 1024, steps: 2, exportLinearEXR: false
            ) { _ in }
            XCTAssertTrue(FileManager.default.fileExists(atPath: genFromCkpt.diffusePNG.path))

            // Export checkpoint and continue model/checkpoint -> preserves exact v2 or v2.1 ID, never migrates to v2.2
            let exported = try await project.exportDiffuseGeneratorCheckpoint(runID: legacyRunID)
            XCTAssertEqual(exported.architecture, legacyID)
            XCTAssertEqual(exported.sampler, expectedSampler)

            let continuedCkpt = try await project.trainDiffuseGenerator(
                datasetID: datasetID, settings: settings, start: .checkpoint(runID: legacyRunID), runLabel: "Cont \(legacyID) ckpt"
            ) { _ in }
            XCTAssertEqual(continuedCkpt.architecture, legacyID)
            XCTAssertEqual(continuedCkpt.sampler, expectedSampler)

            let continuedModel = try await project.trainDiffuseGenerator(
                datasetID: datasetID, settings: settings, start: .model(runID: legacyRunID), runLabel: "Cont \(legacyID) model"
            ) { _ in }
            XCTAssertEqual(continuedModel.architecture, legacyID)
            XCTAssertEqual(continuedModel.sampler, expectedSampler)
        }
    }

    func testFlowV23CircularBlurPresetWarningsAndStage1FusedBatching() async throws {
        // 1. Toroidal circular 3x3 binomial blur preserves wrap-around symmetry and identity at blend = 0
        let side = 8
        var img = [Float](repeating: 0, count: 3 * side * side)
        img[0 * side + 0] = 1.0
        img[side * side + (side - 1) * side + (side - 1)] = -1.0
        let zeroBlend = DiffuseFlowV2.circularBlur3x3(nchw: img, channels: 3, size: side, blend: 0)
        XCTAssertEqual(zeroBlend, img)
        let fullBlend = DiffuseFlowV2.circularBlur3x3(nchw: img, channels: 3, size: side, blend: 1)
        // Impulse at (0, 0) wraps equally to (7, 0), (0, 7), (7, 7)
        XCTAssertEqual(fullBlend[0], 0.25, accuracy: 1e-6)
        XCTAssertEqual(fullBlend[7], 0.125, accuracy: 1e-6)
        XCTAssertEqual(fullBlend[7 * side], 0.125, accuracy: 1e-6)
        XCTAssertEqual(fullBlend[7 * side + 7], 0.0625, accuracy: 1e-6)
        XCTAssertEqual(fullBlend.reduce(0, +), img.reduce(0, +), accuracy: 1e-5)

        // 2. Recommended flow preset + non-blocking configuration warnings
        for mode in [DiffuseGeneratorArchitectureMode.singleStep, .cascaded] {
            let preset = DiffuseGeneratorSettings.recommendedFlowPreset(
                architectureMode: mode, targetMode: .diffuseOnly, visitsPerEpoch: 15
            )
            XCTAssertNil(preset.validationIssue)
            XCTAssertTrue(preset.circularRoll)
            XCTAssertEqual(preset.weightDecay, 0.01, accuracy: 1e-9)
            XCTAssertTrue(preset.excludeNormAndBiasFromWeightDecay)
            XCTAssertEqual(preset.gradientClipPolicy, .fixed)
            XCTAssertEqual(preset.learningRateSchedule, .cosine)
            XCTAssertEqual(preset.gradientAccumulationSteps, 8)
            XCTAssertEqual(preset.flowConfigurationWarnings(visitsPerEpoch: 15), [])
        }

        var risky = DiffuseGeneratorSettings()
        risky.architectureMode = .singleStep
        risky.circularRoll = false
        risky.weightDecay = 0.1
        risky.gradientClipPolicy = .off
        risky.gradientAccumulationSteps = 1
        risky.learningRateSchedule = .constant
        risky.epochs = 250
        let warnings = risky.flowConfigurationWarnings(visitsPerEpoch: 15)
        XCTAssertEqual(warnings.count, 5)
        XCTAssertNil(risky.validationIssue) // Always non-blocking

        // 3. Stage 1 fused batching (batchSize=1, gradAccum=2, 2 materials -> fused single trainStep per epoch)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("flowv23-fused-stage1-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        for i in 0..<2 {
            let folder = root.appendingPathComponent("Brick\(i)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let url = folder.appendingPathComponent("brick\(i)_diff.png")
            let rgb = (0..<(3 * 128 * 128)).map { Float((($0 + i * 23) * 19) % 89) / 89 }
            try ModelTestImage.writePNG(rgb, channels: 3, width: 128, height: 128, to: url)
            try ImageMetadataStore.write(.init(pairingKey: "brick\(i)", role: .diffuse, category: "Bricks"), to: url)
        }
        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        var settings = DiffuseGeneratorSettings()
        settings.architectureMode = .cascaded
        settings.targetMode = .diffuseOnly
        settings.imageSize = 128
        settings.sourceResolutionLevels = 1
        settings.cropsPerHighResImage = 1
        settings.width = 8
        settings.refinerWidth = 8
        settings.batchSize = 1
        settings.gradientAccumulationSteps = 2
        settings.epochs = 2
        settings.refinerEpochs = 1
        settings.seed = 303

        let run = try await project.trainDiffuseGenerator(datasetID: datasetID, settings: settings) { _ in }
        XCTAssertEqual(run.architecture, NativeArchitecture.diffuseCascadeRefinerV24Identifier)
        XCTAssertEqual(run.baseArchitecture, NativeArchitecture.diffuseCascadeBaseV24Identifier)
        XCTAssertEqual(run.sampler, DiffuseFlowV2.v24Identifier)
        XCTAssertEqual(run.updates, 3) // 2 base epochs * 1 fused step + 1 refiner epoch * 1 step
        let draw = try await project.generateMaterial(
            runID: run.id, source: .model, seed: 12, size: 1024, steps: 2, exportLinearEXR: false
        ) { _ in }
        XCTAssertTrue(FileManager.default.fileExists(atPath: draw.diffusePNG.path))
    }

    func testFlowVersionSelectionTrainsRequestedVersionAndPreservesLegacyResumeWithoutFlowVersionKey() async throws {
        XCTAssertEqual(DiffuseGeneratorFlowVersion.selectableCases, [.v24, .v23])
        XCTAssertEqual(
            DiffuseGeneratorSettings().normalized(forRecordedArchitecture: NativeArchitecture.diffuseFlowUNetV2Identifier).flowVersion,
            .v2
        )
        XCTAssertEqual(
            DiffuseGeneratorSettings().normalized(forRecordedArchitecture: NativeArchitecture.diffuseFlowUNetV21Identifier).flowVersion,
            .v21
        )
        XCTAssertEqual(
            DiffuseGeneratorSettings().normalized(forRecordedArchitecture: NativeArchitecture.diffuseFlowUNetV22Identifier).flowVersion,
            .v22
        )
        XCTAssertEqual(
            DiffuseGeneratorSettings().normalized(forRecordedArchitecture: NativeArchitecture.diffuseFlowUNetV23Identifier).flowVersion,
            .v23
        )
        XCTAssertEqual(
            DiffuseGeneratorSettings().normalized(forRecordedArchitecture: NativeArchitecture.diffuseFlowUNetV24Identifier).flowVersion,
            .v24
        )
        XCTAssertEqual(
            DiffuseGeneratorSettings().normalized(forRecordedArchitecture: NativeArchitecture.diffuseFlowIdentifier).architectureMode,
            .legacyCompact
        )

        var v24Settings = DiffuseGeneratorSettings()
        v24Settings.width = 8
        var v23Settings = DiffuseGeneratorSettings()
        v23Settings.flowVersion = .v23
        v23Settings.width = 8
        XCTAssertNotEqual(v24Settings.parameterCount(), v23Settings.parameterCount())
        XCTAssertEqual(v23Settings.architectureSummaryLabel, "Single-step Flow v2.3")
        XCTAssertEqual(v24Settings.architectureSummaryLabel, "Single-step Flow v2.4")

        var cascaded23 = DiffuseGeneratorSettings()
        cascaded23.architectureMode = .cascaded
        cascaded23.flowVersion = .v23
        cascaded23.width = 8
        cascaded23.refinerWidth = 8
        XCTAssertEqual(try cascaded23.primaryArchitecture.identifier, NativeArchitecture.diffuseCascadeBaseV23Identifier)
        XCTAssertEqual(try cascaded23.refinerArchitecture?.identifier, NativeArchitecture.diffuseCascadeRefinerV23Identifier)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("flow-version-select-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("Brick")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let imgURL = folder.appendingPathComponent("brick_diff.png")
        let rgb = (0..<(3 * 128 * 128)).map { Float(($0 * 17) % 97) / 97 }
        try ModelTestImage.writePNG(rgb, channels: 3, width: 128, height: 128, to: imgURL)
        try ImageMetadataStore.write(.init(pairingKey: "brick", role: .diffuse, category: "Bricks"), to: imgURL)

        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")

        v23Settings.imageSize = 128
        v23Settings.sourceResolutionLevels = 1
        v23Settings.cropsPerHighResImage = 1
        v23Settings.gradientAccumulationSteps = 1
        v23Settings.epochs = 1
        v23Settings.seed = 99
        let v23Run = try await project.trainDiffuseGenerator(datasetID: datasetID, settings: v23Settings) { _ in }
        XCTAssertEqual(v23Run.architecture, NativeArchitecture.diffuseFlowUNetV23Identifier)
        XCTAssertEqual(v23Run.sampler, DiffuseFlowV2.v23Identifier)
        XCTAssertEqual(v23Run.normalizedSettings.flowVersion, .v23)

        // Simulate a legacy saved_stopped checkpoint written before "flowVersion" existed in JSON,
        // and verify exact cursor/optimizer resume + recorded version preservation.
        let runDir = project.projectFolder.appendingPathComponent("diffuse-generators/\(v23Run.id)", isDirectory: true)
        let ckptJSONURL = runDir.appendingPathComponent("checkpoint.json")
        var rawCkpt = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: ckptJSONURL)) as? [String: Any])
        var ckptSettings = try XCTUnwrap(rawCkpt["settings"] as? [String: Any])
        ckptSettings.removeValue(forKey: "flowVersion")
        rawCkpt["settings"] = ckptSettings
        rawCkpt["status"] = "saved_stopped"
        try ExperimentalRunFiles.writeJSON(rawCkpt, to: ckptJSONURL)

        let reopened = try LoomProject(sourceFolder: root)
        let snap = try await reopened.snapshot()
        let savedVersions = DiffuseGeneratorVersion.saved(in: snap)
        XCTAssertEqual(savedVersions.first?.settings.flowVersion, .v23)

        var continueSettings = v23Settings
        continueSettings.flowVersion = .v24 // Overridden by recorded checkpoint architecture
        let continued = try await reopened.trainDiffuseGenerator(
            datasetID: datasetID, settings: continueSettings, start: .checkpoint(runID: v23Run.id)
        ) { _ in }
        XCTAssertEqual(continued.architecture, NativeArchitecture.diffuseFlowUNetV23Identifier)
        XCTAssertEqual(continued.sampler, DiffuseFlowV2.v23Identifier)
        XCTAssertEqual(continued.normalizedSettings.flowVersion, .v23)
    }
}
