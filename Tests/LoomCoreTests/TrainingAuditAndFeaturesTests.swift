import CoreGraphics
import Foundation
import ImageIO
import LoomNative
import Metal
import UniformTypeIdentifiers
import XCTest
@testable import LoomCore

final class TrainingAuditAndFeaturesTests: XCTestCase {
    func testWideAndTallValidationCropsCoverTheAvailableRange() {
        let expected = Array(stride(from: 0, through: 1024, by: 128))
        let wide = factoryValidationCrops(width: 2048, height: 1024, size: 1024, count: 9, spreadSingleAxis: true)
        let tall = factoryValidationCrops(width: 1024, height: 2048, size: 1024, count: 9, spreadSingleAxis: true)
        XCTAssertEqual(wide.map(\.x), expected)
        XCTAssertEqual(tall.map(\.y), expected)
        XCTAssertTrue(wide.allSatisfy { $0.y == 0 })
        XCTAssertTrue(tall.allSatisfy { $0.x == 0 })
        XCTAssertEqual(factoryValidationCrops(width: 65, height: 64, size: 64, count: 9, spreadSingleAxis: true).map(\.x), [0, 1])
    }

    func testContinuedNoiseAndShuffleStreamsDoNotReplayTheFirstRun() {
        var first = FactoryRandom(seed: 0)
        let original = Set((0..<32).map { _ in first.next() })
        var continuation = FactoryRandom(seed: 0, priorEpochs: 4)
        var repeated = FactoryRandom(seed: 0, priorEpochs: 4)
        for _ in 0..<32 {
            let next = continuation.next()
            XCTAssertFalse(original.contains(next))
            XCTAssertEqual(next, repeated.next())
        }
    }

    func testCompact21SkippedResolutionDoesNotChooseBestWeightsOrBlockResume() async throws {
        let root = try makeMaterialDataset(resolutions: [64, 128], includeValidation: true, fixedHeight: 64)
        defer { try? FileManager.default.removeItem(at: root) }
        let project = try LoomProject(sourceFolder: root)
        let category = ImageMetadataStore.categoryID("Bricks")
        let settings = TrainingSettings(imageSize: 64, sourceResolutionLevels: 0, epochs: 2, seed: 77,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0.5, exportBestWeights: true,
            modelArchitecture: NativeArchitecture.compactV2SharedIdentifier, useEMA: true,
            visitsPerResolution: ["64x64": 0, "128x64": 2], validationCropsPerImage: 4)
        let snapshot = try await project.snapshot()
        let plan = try XCTUnwrap(snapshot.trainingPlan(datasetID: category, map: .depth, settings: settings))
        XCTAssertEqual(plan.validation.map(\.input.width), [128])
        XCTAssertEqual(plan.epochValidationVisits, 4)
        let trained = try await project.trainMap(datasetID: category, map: .depth, settings: settings) { _ in }
        let request = try NativeFactoryTraining.json(trained.directory.appendingPathComponent("request.json"))
        XCTAssertEqual((request["samples"] as? [[String: Any]])?.count, 2)
        XCTAssertEqual(request["validation_crop_grid"] as? String, "single-axis-v2")
        let checkpoints = try CheckpointArchive.descriptors(in: trained.directory)
            .map { try NativeFactoryTraining.json($0) }
        let epochSave = try XCTUnwrap(checkpoints.first {
            $0["status"] as? String == "training" && $0["epochs_completed"] as? Int == 1
        })
        XCTAssertNotNil(epochSave["resume_cursor"])
        let latest = trained.directory.appendingPathComponent("checkpoint.json")
        let completed = try NativeFactoryTraining.json(latest)
        let best = try XCTUnwrap(completed["best_weights_path"] as? String)
        let exported = try NativeWeights.read(from: trained.directory.appendingPathComponent("model.safetensors"))
        XCTAssertTrue(try NativeWeights.read(from: trained.directory.appendingPathComponent(best)) == exported)
        try ExperimentalRunFiles.writeJSON(epochSave, to: latest)
        let resumed = try await project.trainMap(datasetID: category, map: .depth, settings: settings,
            start: .checkpoint(runID: trained.id)) { _ in }
        let replay = try NativeFactoryTraining.json(resumed.directory.appendingPathComponent("checkpoint.json"))
        XCTAssertEqual(replay["updates"] as? Int, 4)
        XCTAssertEqual(replay["optimizer_updates"] as? Int, 4)
        for key in ["weights_sha256", "optimizer_sha256", "ema_weights_sha256", "best_weights_sha256"] {
            XCTAssertEqual(try XCTUnwrap(replay[key] as? String), try XCTUnwrap(completed[key] as? String), key)
        }
        var damaged = epochSave
        damaged.removeValue(forKey: "best_weights_path")
        try ExperimentalRunFiles.writeJSON(damaged, to: latest)
        do {
            _ = try await project.trainMap(datasetID: category, map: .depth, settings: settings,
                start: .checkpoint(runID: trained.id)) { _ in }
            XCTFail("A saved best score requires its matching weights")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("best validation"), error.localizedDescription)
        }
    }

    func testCompact21ValidationChangesCannotReuseIncomparableBestEpoch() {
        var settings = TrainingSettings(validationFraction: 0.5, modelArchitecture: NativeArchitecture.compactV2SharedIdentifier,
                                        useEMA: true, exportEMAWeights: true, validationCropsPerImage: 4)
        let saved = NativeFactoryTraining.settingsJSON(settings)
        settings.exportEMAWeights = false
        XCTAssertFalse(TrainingCheckpointCursor.compatibleSettings(saved, current: NativeFactoryTraining.settingsJSON(settings)))
        settings.exportEMAWeights = true
        settings.validationCropsPerImage = 1
        XCTAssertFalse(TrainingCheckpointCursor.compatibleSettings(saved, current: NativeFactoryTraining.settingsJSON(settings)))
    }

    func testNativePreparationPipelineCloseCancelsWorkerWithoutCancellingRunToken() throws {
        let sharedCancellation = NativeCancellation()
        let pipeline = NativePreparationPipeline<Int>(cancellation: sharedCancellation, capacity: 1)
        let started = expectation(description: "Worker began")
        let workerSawCancel = expectation(description: "Worker observed cancellation on close")
        try pipeline.submit { workerCancel in
            started.fulfill()
            while !workerCancel.isCancelled {
                Thread.sleep(forTimeInterval: 0.002)
            }
            workerSawCancel.fulfill()
            try workerCancel.check()
            return 1
        }
        wait(for: [started], timeout: 2)
        pipeline.close()
        wait(for: [workerSawCancel], timeout: 2)
        XCTAssertFalse(sharedCancellation.isCancelled)
    }

    func testModelComparisonUsesFloat32CPUAndSupportsCompactV2() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        let root = try makeMaterialDataset(resolutions: [64], includeValidation: false)
        defer { try? FileManager.default.removeItem(at: root); NativeImages.clearDecodedPixelCache() }
        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        let aSettings = TrainingSettings(imageSize: 64, epochs: 1, shuffleEachEpoch: false, seed: 11,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0, modelArchitecture: NativeArchitecture.compactV2Identifier)
        let bSettings = TrainingSettings(imageSize: 64, epochs: 1, shuffleEachEpoch: false, seed: 29,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0, modelArchitecture: NativeArchitecture.compactV2SharedIdentifier)
        let a = try await project.trainMap(datasetID: datasetID, map: .depth, settings: aSettings, progress: { _ in })
        let b = try await project.trainMap(datasetID: datasetID, map: .depth, settings: bSettings, progress: { _ in })
        let pairs = try await project.comparePairOptions(datasetID: datasetID, map: .depth, artifactIDs: [a.id, b.id])
        XCTAssertEqual(pairs.count, 1)
        let comparison = try await project.compareModels(firstArtifactID: a.id, secondArtifactID: b.id, pairID: pairs[0].id, progress: { _ in })
        XCTAssertTrue(comparison.firstMAE.isFinite)
        XCTAssertTrue(comparison.secondMAE.isFinite)
        XCTAssertTrue(FileManager.default.fileExists(atPath: comparison.firstOutputURL.path))
    }

    func testCompactV21CheckpointCopyUsesSelectedRevisionAndCanContinueTraining() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        let root = try makeMaterialDataset(resolutions: [64], includeValidation: false)
        defer { try? FileManager.default.removeItem(at: root); NativeImages.clearDecodedPixelCache() }
        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        var settings = TrainingSettings(imageSize: 64, epochs: 2, seed: 11, modelWidth: 8, modelBlocks: 1,
            validationFraction: 0, checkpointEveryEpochs: 1, modelArchitecture: NativeArchitecture.compactV2Identifier)
        let parent = try await project.trainMap(datasetID: datasetID, map: .depth, settings: settings, progress: { _ in })
        try await project.selectModelVersion(runID: parent.id, datasetID: datasetID, map: .depth)
        let versions = try await project.modelVersions()
        let checkpoint = try XCTUnwrap(versions.first?.checkpointVersions.first { $0.epochsCompleted == 1 })
        let revision = try XCTUnwrap(checkpoint.revisionID)
        let original = try TrainingRunFiles.descriptor(at: parent.directory, source: .checkpoint, checkpointID: revision)
        let path = parent.directory.appendingPathComponent(try XCTUnwrap(original["weights_path"] as? String))
        let before = try Data(contentsOf: path)
        let copy = try await project.createCompactV21Copy(runID: parent.id, datasetID: datasetID, map: .depth,
                                                         source: .checkpoint, checkpointID: revision)
        XCTAssertEqual(try Data(contentsOf: path), before)
        let active = try await project.selectedModelArtifact(datasetID: datasetID, map: .depth)
        XCTAssertEqual(active?.id, parent.id)
        XCTAssertEqual(copy.architecture, NativeArchitecture.compactV2SharedIdentifier)
        XCTAssertNil(copy.loss)
        let saved = try TrainingRunFiles.descriptor(at: copy.directory, source: .model)
        XCTAssertEqual(saved["parent_checkpoint_id"] as? String, revision)
        XCTAssertNil(saved["checkpoint_id"])
        let updated = try await project.modelVersions()
        let version = try XCTUnwrap(updated.first { $0.id == copy.id })
        XCTAssertEqual(version.lineage?.weightsSHA256, original["weights_sha256"] as? String)
        XCTAssertEqual(version.exportedEpochsCompleted, 1)
        XCTAssertFalse(version.isApproved)
        XCTAssertNil(version.checkpoint)
        settings = try XCTUnwrap(version.settings)
        settings.epochs = 1
        let continued = try await project.trainMap(datasetID: datasetID, map: .depth, settings: settings,
            start: .model(runID: copy.id), progress: { _ in })
        XCTAssertEqual(continued.architecture, copy.architecture)
        do {
            _ = try await project.createCompactV21Copy(runID: copy.id, datasetID: datasetID, map: .depth, source: .model)
            XCTFail("A shared decoder cannot be converted twice")
        } catch { XCTAssertTrue(error.localizedDescription.contains("Compact NAF v2")) }
    }

    func testFixedSeedContinuationAdvancesCropEpochOffset() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        let root = try makeMaterialDataset(resolutions: [128], includeValidation: false)
        defer { try? FileManager.default.removeItem(at: root); NativeImages.clearDecodedPixelCache() }
        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        let settings = TrainingSettings(imageSize: 64, epochs: 1, shuffleEachEpoch: false, seed: 42,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0,
            modelArchitecture: NativeArchitecture.compactV2Identifier)
        let run1 = try await project.trainMap(datasetID: datasetID, map: .depth, settings: settings, start: .fresh, progress: { _ in })
        let run2 = try await project.trainMap(datasetID: datasetID, map: .depth, settings: settings, start: .model(runID: run1.id), progress: { _ in })
        // Evaluate crop sampler epoch offset directly as used during continuation
        var first = NativeAugmentationPlan(seed: 42, cropRefresh: "per_epoch", augmentationRefresh: "per_epoch")
        let c0 = try first.transform(sampleID: "p", epoch: 0, width: 128, height: 128, size: 64, flip: true, rotate: false)
        var second = NativeAugmentationPlan(seed: 42, cropRefresh: "per_epoch", augmentationRefresh: "per_epoch")
        second.setContinuationEpochOffset(1)
        let c1 = try second.transform(sampleID: "p", epoch: 0, width: 128, height: 128, size: 64, flip: true, rotate: false)
        XCTAssertNotEqual(c0, c1)
        let req = try NativeFactoryTraining.json(run2.directory.appendingPathComponent("request.json"))
        XCTAssertEqual(req["seed"] as? Int, 42)
    }

    func testPreparingFreshNonCompactNormalResetsCompactScalarObjective() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("scalar-reset-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let project = try LoomProject(sourceFolder: root)
        var settings = TrainingSettings(imageSize: 64, modelWidth: 8, modelBlocks: 1,
            modelArchitecture: NativeArchitecture.compactV2Identifier, scalarLoss: .sharpDetailV2)
        settings.modelArchitecture = NativeArchitecture.identifier
        let prepared = try await project.prepareTrainingStart(.fresh, datasetID: "bricks", map: .normal, settings: settings)
        XCTAssertFalse(prepared.settings.scalarLoss.isCompactObjective)
    }

    func testHighResMultiCropPlanMultiCropValidationAndEMACheckpointResumeAndV2ContextTest() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        // Build 1K (64x64) + 2K (128x128) materials (train + val) scaled down by 16x using imageSize=64.
        let root = try makeMaterialDataset(resolutions: [64, 128], includeValidation: true)
        defer { try? FileManager.default.removeItem(at: root); NativeImages.clearDecodedPixelCache() }
        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        let snapshot = try await project.snapshot()

        let settings = TrainingSettings(imageSize: 64, sourceResolutionLevels: 2, epochs: 1, batchSize: 1,
            learningRate: 0.0001, shuffleEachEpoch: true, flipCrops: true, seed: 77,
            modelWidth: 8, modelBlocks: 1, optimizer: .adamW, weightDecay: 0.01,
            gradientAccumulationSteps: 1, gradientClipNorm: 0, gradientClipPolicy: .off,
            learningRateSchedule: .wsd, warmupEpochs: 0, minimumLearningRateRatio: 0.1,
            validationFraction: 0.5, validationSeed: 42, earlyStoppingPatience: 0,
            exportBestWeights: true, checkpointEveryEpochs: 1,
            modelArchitecture: NativeArchitecture.compactV2Identifier, scalarLoss: .sharpDetailV2,
            excludeNormAndBiasFromWeightDecay: true, useEMA: true, emaDecay: 0.9, exportEMAWeights: true,
            warmupUpdates: 1, cropsPerHighResImage: 3, validationCropsPerImage: 4)
        XCTAssertNil(settings.validationIssue)
        let plan = try XCTUnwrap(snapshot.trainingPlan(datasetID: datasetID, map: .depth, settings: settings))
        // 1 base pair (64x64 -> 1 visit) + 1 higher-res pair (128x128 -> 3 visits) = 4 training visits
        XCTAssertEqual(plan.trainingPairCount, 2)
        XCTAssertEqual(plan.epochTrainingVisits, 4)
        XCTAssertEqual(plan.trainingSampleVisits, 4)
        // Validation: 1 base (1 visit) + 1 higher-res (4 visits) = 5 validation visits
        XCTAssertEqual(plan.validationPairCount, 2)
        XCTAssertEqual(plan.epochValidationVisits, 5)
        XCTAssertEqual(plan.validationSampleVisits, 5)

        let artifact = try await project.trainMap(datasetID: datasetID, map: .depth, settings: settings, start: .fresh, progress: { _ in })
        let checkpoint = try NativeFactoryTraining.json(artifact.directory.appendingPathComponent("checkpoint.json"))
        XCTAssertNotNil(checkpoint["ema_weights_path"] as? String)
        XCTAssertNotNil(checkpoint["ema_weights_sha256"] as? String)
        XCTAssertEqual((checkpoint["settings"] as? [String: Any])?["use_ema"] as? Bool, true)
        XCTAssertEqual((checkpoint["settings"] as? [String: Any])?["crops_per_high_res_image"] as? Int, 3)

        let modelDesc = try NativeFactoryTraining.json(artifact.directory.appendingPathComponent("model.json"))
        let training = try XCTUnwrap(modelDesc["training"] as? [String: Any])
        XCTAssertEqual(training["exported_weights_source"] as? String, "ema")
        XCTAssertEqual(training["validation_crop"] as? String, "fixed-multicrop-native-no-augmentation")

        // Resume checkpoint into a 2-epoch run and verify EMA & settings restore cleanly.
        var resumedSettings = settings
        resumedSettings.epochs = 2
        let resumed = try await project.trainMap(datasetID: datasetID, map: .depth, settings: resumedSettings,
            start: .checkpoint(runID: artifact.id), progress: { _ in })
        XCTAssertEqual(resumed.epochs, 2)

        // Export best validation from checkpoint.
        let bestExport = try await project.exportCheckpointModelVersion(runID: resumed.id, datasetID: datasetID, map: .depth,
            preferBestValidation: true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: bestExport.directory.appendingPathComponent("model.mlmodel").path))

        // Test Compact NAF v2 on a >1K image (2K/larger than 1024 or any non-multiple-of-8 150x137 image) via context-reflect-valid-v1!
        let largeExternal = root.appendingPathComponent("external-150x137.png")
        let rw = 150, rh = 137
        let pixels = (0..<(rw * rh * 3)).map { Float($0 % 251) / 250 }
        try ModelTestImage.writePNG(pixels, channels: 3, width: rw, height: rh, to: largeExternal)
        let testResult = try await project.testModel(datasetID: datasetID, map: .depth, runID: resumed.id,
            source: .model, inputURL: largeExternal, boundaryHandling: .context, progress: { _ in })
        let testJSON = try NativeFactoryTraining.json(testResult.directory.appendingPathComponent("test.json"))
        XCTAssertEqual(testJSON["stitching"] as? String, ModelTestBoundaryHandling.context.rawValue)
        XCTAssertEqual(testJSON["width"] as? Int, rw)
        XCTAssertEqual(testJSON["height"] as? Int, rh)
        XCTAssertEqual(testJSON["head_activation"] as? String, "linear")
        XCTAssertEqual((testJSON["context"] as? [String: Any])?["halo"] as? Int, 144)
        XCTAssertEqual((testJSON["context"] as? [String: Any])?["phase_alignment"] as? Int, 8)
    }

    func testContextTiledCompactV2MatchesWholeFieldExactlyInInterior() throws {
        try checkContextTiles(identifier: NativeArchitecture.compactV2Identifier)
    }

    func testContextTiledSharedDecoderMatchesWholeFieldInInterior() throws {
        try checkContextTiles(identifier: NativeArchitecture.compactV2SharedIdentifier)
    }

    private func checkContextTiles(identifier: String) throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        let architecture = try NativeArchitecture(mapKind: "depth", width: 8, blocks: 1,
                                                  identifier: identifier)
        let session = try NativeTrainingSession(architecture: architecture,
            options: NativeTrainingOptions(scalarLoss: .sharpDetailV2), seed: 13)
        let w = 384, h = 384, plane = w * h
        let hwc = (0..<(plane * 3)).map { Float(($0 * 19 + 5) % 251) / 250 }
        var nchw = [Float](repeating: 0, count: plane * 3)
        for p in 0..<plane {
            for c in 0..<3 { nchw[c * plane + p] = hwc[p * 3 + c] }
        }
        let whole = try session.predict(input: nchw, batchSize: 1, height: h, width: w)
        let (halo, phase) = try ModelTestContextPlan.halo(for: architecture)
        XCTAssertEqual(halo, 144)
        XCTAssertEqual(phase, 8)
        let plan = try ModelTestContextPlan(width: w, height: h, tileSize: 368, halo: halo, phase: phase)
        let image = NativeImage(width: w, height: h, channels: 3, values: hwc)
        let tiled = try ModelTestImage.predictContext(image: image, plan: plan, map: .depth,
            rawLinear: true, cancellation: NativeCancellation(), progress: { _ in }) { tileInput, th, tw in
            try session.predict(input: tileInput, batchSize: 1, height: th, width: tw)
        }
        var maxInteriorError: Float = 0
        for y in 144..<(h - 144) {
            for x in 144..<(w - 144) {
                let err = abs(tiled[y * w + x] - whole[y * w + x])
                maxInteriorError = max(maxInteriorError, err)
            }
        }
        XCTAssertLessThan(maxInteriorError, 1e-5)
    }

    func testMidValidationCheckpointRequestRemainsConsistentWithBestValidationHistory() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        let root = try makeMaterialDataset(resolutions: [64, 128], includeValidation: true)
        defer { try? FileManager.default.removeItem(at: root); NativeImages.clearDecodedPixelCache() }
        let project = try LoomProject(sourceFolder: root)
        let datasetID = ImageMetadataStore.categoryID("Bricks")
        let settings = TrainingSettings(imageSize: 64, sourceResolutionLevels: 2, epochs: 2, batchSize: 1,
            seed: 5, modelWidth: 8, modelBlocks: 1, validationFraction: 0.5,
            modelArchitecture: NativeArchitecture.compactV2Identifier, scalarLoss: .sharpDetailV2)
        final class Box<T>: @unchecked Sendable {
            private let lock = NSLock()
            var value: T
            init(_ value: T) { self.value = value }
            func withLock<R>(_ body: (inout T) -> R) -> R {
                lock.lock(); defer { lock.unlock() }
                return body(&value)
            }
        }
        let requested = Box(false)
        let saveReceiptTask = Box<Task<TrainingCheckpointReceipt, Error>?>(nil)
        do {
            _ = try await project.trainMap(datasetID: datasetID, map: .depth, settings: settings) { event in
                if event.type == "validation_image" {
                    let shouldTrigger = requested.withLock { value in
                        if !value { value = true; return true }
                        return false
                    }
                    if shouldTrigger {
                        let task = Task { try await project.saveTrainingCheckpoint(stopAfterSaving: true) }
                        saveReceiptTask.withLock { $0 = task }
                    }
                }
            }
            XCTFail("Expected TrainingSavedStop from mid-validation stop request")
        } catch is TrainingSavedStop {
            let receipt = try await saveReceiptTask.withLock { $0 }!.value
            let checkpoint = try NativeFactoryTraining.json(receipt.runDirectory.appendingPathComponent("checkpoint.json"))
            let epochsCompleted = try XCTUnwrap(checkpoint["epochs_completed"] as? Int)
            let history = try XCTUnwrap(checkpoint["history"] as? [[String: Any]])
            XCTAssertEqual(history.count, epochsCompleted)
            if let bestEpoch = checkpoint["best_epoch"] as? Int {
                XCTAssertLessThanOrEqual(bestEpoch, history.count)
                let exported = try await project.exportCheckpointModelVersion(
                    runID: receipt.runDirectory.lastPathComponent, datasetID: datasetID,
                    map: .depth, preferBestValidation: true)
                XCTAssertTrue(FileManager.default.fileExists(atPath: exported.directory.appendingPathComponent("model.mlmodel").path))
            }
        }
    }

    func testConcurrentRawPixelDecodeCoalescesWithoutDuplicateFailure() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("coalesce-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir); NativeImages.clearDecodedPixelCache() }
        let file = dir.appendingPathComponent("test.png")
        try ModelTestImage.writePNG(Array(repeating: Float(0.4), count: 64 * 64 * 3), channels: 3, width: 64, height: 64, to: file)
        let cache = NativeImageCache(policy: .bounded(byteLimit: 32 * 1024 * 1024))
        let group = DispatchGroup()
        let queue = DispatchQueue(label: "coalesce-test", attributes: .concurrent)
        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var count = 0
            func increment() { lock.withLock { count += 1 } }
            var value: Int { lock.withLock { count } }
        }
        let failures = Counter()
        for _ in 0..<8 {
            group.enter()
            queue.async {
                do {
                    _ = try NativeImages.readRGBCrop(from: file, crop: NativeCropTransform(x: 0, y: 0, size: 32), imageCache: cache)
                } catch {
                    failures.increment()
                }
                group.leave()
            }
        }
        group.wait()
        XCTAssertEqual(failures.value, 0)
    }

    func testCompactV2DefaultsToLinearDetailV1() {
        var settings = TrainingSettings(modelArchitecture: NativeArchitecture.compactV2Identifier)
        XCTAssertEqual(settings.scalarLoss, .linearDetailV1)
        settings.scalarLoss = .absoluteV1
        settings.useFullResolutionForFreshRun(map: .depth)
        XCTAssertEqual(settings.scalarLoss, .linearDetailV1)
        XCTAssertEqual(TrainingNetwork.compactNAF.defaultObjective(for: .depth), .linearDetailV1)
        XCTAssertEqual(TrainingNetwork.compactNAFV2.defaultObjective(for: .normal), .linearDetailV1)
        XCTAssertEqual(TrainingNetwork.residual.defaultObjective(for: .depth), .absoluteV1)
        XCTAssertEqual(TrainingNetwork.residual.defaultObjective(for: .roughness), .logitCrossEntropyV2)
    }

    private func makeMaterialDataset(resolutions: [Int], includeValidation: Bool, fixedHeight: Int? = nil) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("loom-audit-" + UUID().uuidString)
        let materials = includeValidation ? ["brick_a", "brick_b"] : ["brick_a"]
        for material in materials {
            let folder = root.appendingPathComponent(material, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for size in resolutions {
                let height = fixedHeight ?? size
                for (suffix, role, ch) in [("diff", MapRole.diffuse, 3), ("disp", MapRole.depth, 1)] {
                    let url = folder.appendingPathComponent("\(material)_\(suffix)_\(size).png")
                    let pixels = (0..<(size * height * ch)).map { Float(($0 * 13 + 7) % 241) / 240 }
                    try ModelTestImage.writePNG(pixels, channels: ch, width: size, height: height, to: url)
                    var metadata = ImageMetadata(pairingKey: "\(material)_\(size)", role: role, category: "Bricks")
                    metadata.roleWasManuallySelected = true; metadata.pairingWasManuallySelected = true
                    try ImageMetadataStore.write(metadata, to: url)
                }
            }
        }
        return root
    }
}
