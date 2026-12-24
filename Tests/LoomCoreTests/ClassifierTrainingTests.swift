import CoreML
import CryptoKit
import Foundation
import ImageIO
@testable import LoomNative
import UniformTypeIdentifiers
import XCTest
@testable import LoomCore

@MainActor
final class ClassifierTrainingTests: XCTestCase {
    func testPatchEncoderRequiresVerifiedWeights() throws {
        XCTAssertThrowsError(try NativeClassifier(size: 1024, width: 16, labels: ["A", "B"], network: .texturePatch))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("truncated".utf8).write(to: url)
        XCTAssertThrowsError(try TexturePatchEncoder(checkpoint: url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("checksum"))
        }
        XCTAssertThrowsError(try TexturePatchEncoder(checkpoint: url, checkCancellation: { throw CancellationError() })) {
            XCTAssertTrue($0 is CancellationError)
        }
    }

    func testPatchDownloadRecoversInvalidCacheWhenConfigured() async throws {
        guard ProcessInfo.processInfo.environment["LOOM_TEST_PATCH_DOWNLOAD"] == "1" else {
            throw XCTSkip("Set LOOM_TEST_PATCH_DOWNLOAD=1 for the live encoder download.")
        }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let cached = folder.appendingPathComponent("dinov2-small-\(TexturePatchEncoder.sha256).safetensors")
        let invalid = Data("incomplete".utf8)
        try invalid.write(to: cached)
        let stop = NativeCancellation()
        do {
            _ = try await PatchEncoderStore.load(cacheDirectory: folder, cancellation: stop) { event in
                if event.message.contains("Fetching") { stop.cancel() }
            }
            XCTFail("Stop did not cancel the download.")
        } catch is CancellationError {}
        XCTAssertEqual(try Data(contentsOf: cached), invalid)
        _ = try await PatchEncoderStore.load(cacheDirectory: folder, cancellation: NativeCancellation()) { _ in }
        XCTAssertEqual(try NativeFileHash.sha256(cached), TexturePatchEncoder.sha256)
        _ = try await PatchEncoderStore.load(cacheDirectory: folder, cancellation: NativeCancellation()) { event in
            XCTAssertFalse(event.message.contains("Fetching"))
        }
    }

    func testPatchFeaturesMatchReferenceWhenConfigured() async throws {
        guard ProcessInfo.processInfo.environment["LOOM_TEST_PATCH_ENCODER"] == "1" else {
            throw XCTSkip("Enable the 88 MB DINOv2 Small fixture with LOOM_TEST_PATCH_ENCODER=1")
        }
        let encoder = try await PatchEncoderStore.load(cancellation: NativeCancellation(), progress: { _ in })
        let model = try NativeClassifier(size: 1024, width: 16, labels: ["A", "B"], network: .texturePatch, patchEncoder: encoder)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: file) }
        try model.exportStatistics(to: file)
        let compiled = try await MLModel.compileModel(at: file)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let native = try MLModel(contentsOf: compiled, configuration: config)
        let grid = try MLMultiArray(shape: [1, 3, 1024, 1024], dataType: .float32)
        let p = grid.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<grid.count { p[i] = Float((i * 23 + i / 1024 * 35) % 256) / 255 }
        let input = try MLDictionaryFeatureProvider(dictionary: ["native_rgb": MLFeatureValue(multiArray: grid)])
        let prediction = try await native.prediction(from: input)
        let values = try XCTUnwrap(prediction.featureValue(for: "features")?.multiArrayValue)
        XCTAssertEqual(values.count, 1152)
        // Independent Float32 PyTorch implementation, including Core ML's
        // ROI_ALIGN_MODE grid, bilinear positions and layer-scale residuals.
        for (index, target) in [(0, -0.7402), (1, 2.2248), (3, -6.2249), (384, 0.34926),
                                (767, 1.73025), (1147, 2.9627), (1151, 1.2630)] {
            XCTAssertEqual(values[index].doubleValue, target, accuracy: 0.01)
        }
    }

    func testTextureFeaturesSeparateGrainScaleAndDirectionAtIdenticalColorHistogram() throws {
        let encoder = try NativeClassifier(size: 1024, width: 8, labels: ["A", "B"], network: .textureStatistics)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: file) }
        try encoder.exportStatistics(to: file)
        let compiled = try MLModel.compileModel(at: file)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: config)
        func bands(period: Int, horizontal: Bool) throws -> [Float] {
            let grid = try MLMultiArray(shape: [1, 3, 1024, 1152], dataType: .float32)
            let pointer = grid.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<grid.count {
                let coordinate = horizontal ? i / 1152 % 1024 : i % 1152
                pointer[i] = (coordinate / period) % 2 == 0 ? 0.25 : 0.75
            }
            let input = try MLDictionaryFeatureProvider(dictionary: ["native_rgb": MLFeatureValue(multiArray: grid)])
            let response = try XCTUnwrap(model.prediction(from: input).featureValue(for: "features")?.multiArrayValue)
            return (0..<response.count).map { response[$0].floatValue }
        }
        let fine = try bands(period: 1, horizontal: false)
        let rotated = try bands(period: 1, horizontal: true)
        let wide = try bands(period: 32, horizontal: false)
        XCTAssertEqual(fine.count, 126)
        XCTAssertEqual(fine.prefix(6), rotated.prefix(6))
        XCTAssertEqual(fine.prefix(6), wide.prefix(6))
        XCTAssertGreaterThan(fine[6], rotated[6] + 0.4)
        XCTAssertGreaterThan(rotated[7], fine[7] + 0.4)
        XCTAssertGreaterThan(fine[6], wide[6] + 0.4)
        XCTAssertGreaterThan(wide[6 + 5 * 15], fine[6 + 5 * 15] + 0.4)
    }

    func testTextureStatisticsTrainingAndCoreMLExport() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        var settings = fixture.settings
        settings.network = .textureStatistics
        settings.epochs = 4
        let artifact = try await fixture.project.trainClassifier(settings: settings) { _ in }
        XCTAssertEqual(artifact.architecture, settings.network.rawValue)
        let report = try XCTUnwrap(artifact.classifierReport)
        XCTAssertEqual(report.settings.network, .textureStatistics)
        XCTAssertNotNil(report.validationAccuracy)
        let weights = try NativeWeights.read(from: artifact.directory.appendingPathComponent("weights.safetensors"))
        XCTAssertEqual(weights["head.weight"]?.shape, [2, NativeClassifier.statisticsCount, 1, 1])
        XCTAssertTrue(try XCTUnwrap(weights["scale"]).values.allSatisfy { $0.isFinite && $0 > 0 })
        try await fixture.project.selectClassifierVersion(runID: artifact.id)
    }

    // The source project supplies inputs only. Checkpoints and candidate
    // exports stay in the evaluation directory, outside the active registry.
    func testTextureStatisticsRealMaterialComparisonWhenConfigured() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let source = env["LOOM_TEXTURE_EVALUATION_SOURCE"],
              let output = env["LOOM_TEXTURE_EVALUATION_OUTPUT"] else { throw XCTSkip("Set evaluation source and output") }
        let project = try LoomProject(sourceFolder: URL(fileURLWithPath: source))
        let images = try await project.scanImages()
        let root = URL(fileURLWithPath: output).appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var settings = ClassifierSettings()
        switch env["LOOM_TEXTURE_EVALUATION_NETWORK"] ?? "V3" {
        case "V3": settings.network = .textureStatistics
        case "V4": settings.network = .texturePatch
        default: return XCTFail("Choose V3 or V4.")
        }
        settings.seed = Int(env["LOOM_TEXTURE_EVALUATION_SEED"] ?? "") ?? 536277435
        settings.validationPercent = 50
        settings.epochs = 50
        settings.patience = 0
        settings.transform = false
        let token = NativeCancellation()
        let encoder = settings.network == .texturePatch
            ? try await PatchEncoderStore.load(cancellation: token, progress: { print($0.message) }) : nil
        let inputs = ClassifierSources(images: images, minimumSize: settings.imageSize)
        let trainer = try ClassifierTraining(source: inputs,
            settings: settings, requestedSeed: settings.seed, projectID: UUID().uuidString,
            runID: UUID().uuidString.lowercased(), stage: root, checkpoints: root.appendingPathComponent("checkpoints"),
            runs: root, cancellation: token, patchEncoder: encoder, progress: { _ in })
        // Compare labels and bytes without publishing a file inventory.
        func digest(_ samples: [ClassifierSample]) throws -> String {
            var hash = SHA256()
            for sample in samples {
                let checksum = try NativeFileHash.sha256(sample.file)
                hash.update(data: Data((sample.categoryID + ":" + checksum).utf8))
            }
            return hash.finalize().map { String(format: "%02x", $0) }.joined()
        }
        print("SPLIT", settings.seed, "train", try digest(trainer.plan.training),
              "validation", try digest(trainer.plan.validation))
        let results = try trainer.run()
        for result in results {
            let report = try XCTUnwrap(result.classifierReport)
            print("HELDOUT \(settings.network.rawValue) seed \(settings.seed) epoch \(report.savedEpoch) correct \(report.correctByCategory.values.reduce(0,+))/\(trainer.plan.validation.count) loss \(report.validationLoss ?? -1) run \(result.id)")
        }
        try ClassifierTraining.verify(trainer.stamps)
        let current = ClassifierSources(images: try await project.scanImages(), minimumSize: settings.imageSize)
        XCTAssertTrue(current.samples == inputs.samples, "Classifier sources changed during evaluation.")
        if let baseline = env["LOOM_TEXTURE_EVALUATION_BASELINE"] {
            let v2 = try trainer.evaluateExport(at: URL(fileURLWithPath: baseline))
            print("HELDOUT baseline correct \(v2.correct.values.reduce(0,+))/\(trainer.plan.validation.count) loss \(v2.loss ?? -1)")
        }
    }

    func testPlanUsesWholeMaterialsAndStratifiedRepeatableHoldout() throws {
        func image(_ folder: String, _ name: String, _ category: String?, _ side: Int = 1024,
                   role: MapRole = .diffuse, ignored: Bool = false) -> SourceImage {
            let path = "/materials/\(folder)/\(name).png"
            return SourceImage(id: path, url: URL(fileURLWithPath: path), displayName: name, role: role,
                category: category, verified: false, note: "", pairingKey: folder, width: side, height: side,
                normalConvention: nil, ignored: ignored)
        }
        var images = [image("A", "first", "Bark", 2048), image("A", "second", "Bark", 1024),
                      image("A", "ignored", "Other", role: .depth, ignored: true),
                      image("B", "only", "Bark"), image("C", "single", "Paper"),
                      image("D", "conflict", "Bark"), image("D", "map", "Wood", role: .depth),
                      image("E", "untagged", nil), image("F", "map", "Wood", role: .roughness),
                      image("G", "ignored", "Metal", ignored: true)]
        images += (0..<5).map { image("Wood-\($0)", "wood", "Wood") }
        var settings = ClassifierSettings()
        let plan = ClassifierDataPlan(images: images, settings: settings)
        XCTAssertEqual(plan.trainingCount, 6)
        XCTAssertEqual(plan.validationCount, 2)
        XCTAssertEqual(plan.categories.first { $0.name == "Paper" }?.validation, 0)
        XCTAssertEqual(Set(plan.skippedFolders.map(\.lastPathComponent)), ["D", "E", "F"])
        XCTAssertTrue(Set(plan.training.map(\.folder)).isDisjoint(with: plan.validation.map(\.folder)))
        XCTAssertEqual((plan.training + plan.validation).first { $0.folder.lastPathComponent == "A" }?.width, 1024)
        XCTAssertEqual(plan.validation, ClassifierDataPlan(images: images.reversed(), settings: settings).validation)
        var random = FactoryRandom(seed: 42)
        let epoch = plan.epoch(using: &random, views: settings.views)
        XCTAssertEqual(epoch.count, 3 * 4 * settings.views)
        XCTAssertEqual(Set(epoch.map { $0.sample.file }), Set(plan.training.map(\.file)))
        settings.balance = false
        settings.validationPercent = 0
        let full = ClassifierDataPlan(images: images, settings: settings)
        XCTAssertEqual(full.trainingCount, 8)
        XCTAssertEqual(full.validationCount, 0)
        XCTAssertEqual(full.examplesPerEpoch, 8 * settings.views)
        settings.learningRate = .nan
        XCTAssertNotNil(settings.validationIssue)
    }

    func testRetiredSettingsKeepRunHistoryButNewTrainingAlwaysUsesTextureCNN() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        var preferences = ProjectSettings()
        preferences.classifier = fixture.settings
        let json = try JSONEncoder().encode(preferences)
        let legacyJSON = String(decoding: json, as: UTF8.self)
            .replacingOccurrences(of: ClassifierNetwork.textureCNN.rawValue, with: "loom-factory-vision-mlp-v1")
        let restored = try JSONDecoder().decode(ProjectSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(restored.classifier, fixture.settings)
        let nested = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(legacyJSON.utf8)) as? [String: Any])
        let settings = try JSONDecoder().decode(ClassifierSettings.self, from:
            JSONSerialization.data(withJSONObject: try XCTUnwrap(nested["classifierSettings"])))
        XCTAssertEqual(settings.network, .legacy)
        let run = try await fixture.project.trainClassifier(settings: settings) { _ in }
        XCTAssertEqual(run.architecture, ClassifierNetwork.textureCNN.rawValue)
        XCTAssertEqual(run.classifierReport?.settings, fixture.settings)
        XCTAssertEqual(settings.network, .legacy)
    }

    func testV1MigrationClampsOversizedBatchSizeAndLearningRate() throws {
        let legacyJSON = """
        {
          "network": "loom-factory-texture-cnn-v1",
          "epochs": 10,
          "batchSize": 128,
          "learningRate": 0.05,
          "weightDecay": 0.01,
          "imageSize": 512,
          "width": 16,
          "views": 4,
          "transform": true,
          "balance": true,
          "validationPercent": 20,
          "patience": 5,
          "seed": 42
        }
        """
        let restored = try JSONDecoder().decode(ClassifierSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(restored.network, .textureV1)
        let migrated = restored.forTraining
        XCTAssertEqual(migrated.network, .textureCNN)
        XCTAssertEqual(migrated.imageSize, 1024)
        XCTAssertEqual(migrated.views, 1)
        XCTAssertEqual(migrated.batchSize, 16)
        XCTAssertEqual(migrated.learningRate, 0.005)

        var modest = restored
        modest.batchSize = 8
        modest.learningRate = 0.001
        let modestMigrated = modest.forTraining
        XCTAssertEqual(modestMigrated.batchSize, 8)
        XCTAssertEqual(modestMigrated.learningRate, 0.001)
    }

    func testImportClassifierRejectsInvalidNativeRGBContracts() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let temp = FileManager.default.temporaryDirectory
        let badSize = temp.appendingPathComponent("bad-size-\(UUID().uuidString).mlmodel")
        let badOutput = temp.appendingPathComponent("bad-output-\(UUID().uuidString).mlmodel")
        defer { try? FileManager.default.removeItem(at: badSize); try? FileManager.default.removeItem(at: badOutput) }

        try writeSyntheticNativeRGBClassifier(size: 512, outputName: "category", to: badSize)
        do {
            _ = try await fixture.project.importClassifier(from: badSize)
            XCTFail("native_rgb model with 512x512 input should be rejected")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("native_rgb"), error.localizedDescription)
        }

        try writeSyntheticNativeRGBClassifier(size: 1024, outputName: "wrong_label", to: badOutput)
        do {
            _ = try await fixture.project.importClassifier(from: badOutput)
            XCTFail("native_rgb model without 'category' output should be rejected")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("native_rgb"), error.localizedDescription)
        }
    }

    private func writeSyntheticNativeRGBClassifier(size: Int, outputName: String, to url: URL) throws {
        func feature(_ name: String, _ field: Int, _ value: CoreMLWire) -> CoreMLWire {
            var type = CoreMLWire(); type.message(field, value)
            var out = CoreMLWire(); out.string(1, name); out.message(3, type)
            return out
        }
        var array = CoreMLWire(); array.integers(1, [1, 3, size, size]); array.integer(2, 65568)
        var rank = CoreMLWire(); rank.integer(1, 4)
        var pool = CoreMLWire(); pool.integers(1, [2, 3]); pool.integer(2, 1)
        var poolNode = CoreMLWire()
        poolNode.string(1, "pool"); poolNode.string(2, "native_rgb"); poolNode.string(3, "pool")
        poolNode.message(4, rank); poolNode.message(5, rank); poolNode.message(1280, pool)

        var conv = CoreMLWire()
        conv.integer(1, 2); conv.integer(2, 3); conv.integer(10, 1)
        conv.integers(20, [1, 1]); conv.integers(30, [1, 1]); conv.integers(40, [1, 1])
        var edge = CoreMLWire(); edge.integer(1, 0); edge.integer(2, 0)
        var borders = CoreMLWire(); borders.message(10, edge); borders.message(10, edge)
        var padding = CoreMLWire(); padding.message(1, borders)
        conv.message(50, padding)
        conv.integer(70, 1)
        var weights = CoreMLWire(); weights.floats(1, [Float](repeating: 0, count: 6))
        var bias = CoreMLWire(); bias.floats(1, [Float](repeating: 0, count: 2))
        conv.message(90, weights); conv.message(91, bias)
        var convNode = CoreMLWire()
        convNode.string(1, "head"); convNode.string(2, "pool"); convNode.string(3, "head")
        convNode.message(4, rank); convNode.message(5, rank); convNode.message(100, conv)

        var predNode = CoreMLWire()
        predNode.string(1, "predictions"); predNode.string(2, "head"); predNode.string(3, "predictions")
        predNode.message(4, rank); predNode.message(5, rank); predNode.message(175, CoreMLWire())

        var classes = CoreMLWire()
        for label in ["Brick", "Water"] { classes.string(1, label) }
        var network = CoreMLWire()
        network.integer(5, 1); network.integer(6, 1)
        network.message(1, poolNode); network.message(1, convNode); network.message(1, predNode)
        network.message(100, classes); network.string(200, "predictions")

        var dict = CoreMLWire(); dict.message(2, CoreMLWire())
        var desc = CoreMLWire()
        desc.message(1, feature("native_rgb", 5, array))
        desc.message(10, feature(outputName, 3, CoreMLWire()))
        desc.message(10, feature("probabilities", 6, dict))
        desc.string(11, outputName); desc.string(12, "probabilities")

        var model = CoreMLWire()
        model.integer(1, 8); model.message(2, desc); model.message(403, network)
        try model.data.write(to: url, options: .atomic)
    }

    func testNoMissingMaterialWhenSmallPercentIsRequested() throws {
        var sources = [SourceImage]()
        for i in 0..<174 {
            let file = URL(fileURLWithPath: "/sample/\(i)/diffuse.png")
            sources.append(SourceImage(id: String(i), url: file, displayName: "diffuse", role: .diffuse,
                category: "Category \(i % 15)", verified: false, note: "", pairingKey: String(i),
                width: i < 9 ? 2048 : 1024, height: i < 9 ? 4096 : 1024))
        }
        var settings = ClassifierSettings()
        settings.validationPercent = 5
        let plan = ClassifierDataPlan(images: sources, settings: settings)
        XCTAssertEqual(plan.materialCount, 174)
        XCTAssertEqual(plan.trainingCount, 165)
        XCTAssertEqual(plan.validationCount, 9)
        settings.validationPercent = 0
        XCTAssertEqual(ClassifierDataPlan(images: sources, settings: settings).trainingCount, 174)
        settings.imageSize = 2048
        XCTAssertEqual(ClassifierDataPlan(images: sources, settings: settings).trainingCount, 9)
        settings.seed = -1
        XCTAssertNil(settings.validationIssue)
        XCTAssertNotEqual(settings.resolvedForRun().seed, settings.resolvedForRun().seed)
        XCTAssertEqual(settings.seed, -1)
        settings.seed = -2
        XCTAssertNotNil(settings.validationIssue)
    }

    func testFullResolutionViewsPermuteAllNativePixelsAndRejectSmallSources() throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let file = try fixture.add(folder: "Pattern", category: "Brick", red: true, pattern: true)
        XCTAssertThrowsError(try ClassifierField(file: file, minimum: 2048))
        let original = try ClassifierField(file: file, minimum: 1024)
        let side = 1024, area = side * side
        for orientation in 0..<8 {
            let view = try ClassifierField(file: file, minimum: side, orientation: orientation)
            XCTAssertEqual(view.rgb.count, 3 * area)
            for y in [0, 1, 41, 1023] {
                for x in [0, 8, 47, 1023] {
                    let u = orientation & 1 == 0 ? x : side - 1 - x
                    let v = orientation & 2 == 0 ? y : side - 1 - y
                    let index = orientation & 4 == 0 ? v * side + u : u * side + v
                    for c in 0..<3 { XCTAssertEqual(view.rgb[c * area + y * side + x], original.rgb[c * area + index]) }
                }
            }
        }
    }

    func testTrainTextureCNNRestoreChoiceCategorizeAndPackage() async throws {
        try await checkTrainingAndPackage(.textureCNN)
    }

    func testTrainTextureStatisticsRestoreChoiceCategorizeAndPackage() async throws {
        try await checkTrainingAndPackage(.textureStatistics)
    }

    func testTrainTexturePatchRestoreChoiceCategorizeAndPackage() async throws {
        guard ProcessInfo.processInfo.environment["LOOM_TEST_PATCH_ENCODER"] == "1" else {
            throw XCTSkip("Enable the 88 MB DINOv2 Small fixture with LOOM_TEST_PATCH_ENCODER=1")
        }
        try await checkTrainingAndPackage(.texturePatch)
    }

    private func checkTrainingAndPackage(_ network: ClassifierNetwork) async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let project = fixture.project
        let data = try Data(contentsOf: fixture.first)
        var settings = fixture.settings
        settings.network = network
        var preferences = ProjectSettings()
        preferences.classifier = settings
        try await project.updateSettings(preferences)
        let trained = try await project.trainClassifier(settings: settings) { _ in }
        let report = try XCTUnwrap(trained.classifierReport)
        XCTAssertEqual(trained.architecture, network.rawValue)
        XCTAssertNotNil(report.validationAccuracy)
        XCTAssertEqual(report.categories.map(\.validation), [1, 1])
        XCTAssertTrue((1...settings.epochs).contains(report.savedEpoch))
        let weights = try NativeWeights.read(from: trained.directory.appendingPathComponent("weights.safetensors"))
        if network == .textureCNN { XCTAssertEqual(weights["stage0.weight"]?.shape, [8, 3, 3, 3]) }
        if network == .texturePatch {
            XCTAssertEqual(weights["head.weight"]?.shape, [2, 1152, 1, 1])
            XCTAssertEqual(weights.count, 4)
        }
        try await project.selectClassifierVersion(runID: trained.id)
        settings.validationPercent = 0
        let second = try await project.trainClassifier(settings: settings) { _ in }
        XCTAssertNil(second.classifierReport?.validationAccuracy)
        XCTAssertEqual(second.epochs, settings.epochs)
        let reopened = try LoomProject(sourceFolder: fixture.root)
        let restored = try await reopened.snapshot()
        XCTAssertEqual(restored.settings.classifier, preferences.classifier)
        let selected = try await reopened.selectedClassifierArtifact()
        XCTAssertEqual(selected?.id, trained.id)
        XCTAssertEqual(selected?.classifierReport, report)
        try await reopened.selectClassifierVersion(runID: nil)
        let latest = try await reopened.selectedClassifierArtifact()
        XCTAssertEqual(latest?.id, second.id)
        try await reopened.selectClassifierVersion(runID: trained.id)
        let unknown = try fixture.add(folder: "Unknown", category: nil, red: true)
        let small = fixture.root.appendingPathComponent("Small/color_diff.png")
        try FileManager.default.createDirectory(at: small.deletingLastPathComponent(), withIntermediateDirectories: true)
        try ModelTestImage.writePNG(Array(repeating: 0.5, count: 3 * 64 * 64), channels: 3, width: 64, height: 64, to: small)
        try ImageMetadataStore.write(.init(pairingKey: "Small", role: .diffuse), to: small)
        let summary = try await reopened.categorize(using: trained.directory.appendingPathComponent("model.mlmodel")) { _, _ in }
        XCTAssertEqual(summary.predictionCount, 1)
        XCTAssertEqual(summary.unsupportedSizeFolders.map(\.lastPathComponent), ["Small"])
        XCTAssertNil(try ImageMetadataStore.read(small)?.category)
        try FileManager.default.removeItem(at: small)
        let category = try XCTUnwrap(ImageMetadataStore.read(unknown)?.category)
        XCTAssertTrue(["Brick", "Water"].contains(category))
        XCTAssertEqual(try Data(contentsOf: fixture.first), data)
        XCTAssertEqual(try ImageMetadataStore.read(fixture.first)?.verified, false)
        for dataset in restored.datasets {
            var options = TrainingSettings(imageSize: 64, epochs: 1, batchSize: 1, modelWidth: 8, modelBlocks: 1)
            options.validationFraction = 0
            _ = try await reopened.trainMap(datasetID: dataset.id, map: .depth, settings: options) { _ in }
        }
        let archive = try await reopened.exportPackage(name: "Classifier Test", version: "1.0.0")
        let destination = reopened.projectFolder.appendingPathComponent("unpacked")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        process.arguments = ["-x", "-k", archive.path, destination.path]
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)
        let manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf:
            destination.appendingPathComponent("manifest.json"))) as? [String: Any])
        let classifier = try XCTUnwrap(manifest["classifier"] as? [String: Any])
        XCTAssertEqual(classifier["architecture"] as? String, trained.architecture)
        XCTAssertEqual(classifier["inputType"] as? String, "multiArray")
        XCTAssertEqual(classifier["inputWidth"] as? Int, settings.imageSize)
        let packaged = destination.appendingPathComponent(try XCTUnwrap(classifier["weightsPath"] as? String))
        XCTAssertEqual(try NativeWeights.read(from: packaged), weights)
        if let folder = ProcessInfo.processInfo.environment["LOOM_FACTORY_CLASSIFIER_TEST_OUTPUT"] {
            let output = URL(fileURLWithPath: folder).appendingPathComponent(network.rawValue + ".textureloom")
            try FileManager.default.copyItem(at: archive, to: output)
        }
        try Data("changed".utf8).write(to: trained.directory.appendingPathComponent("weights.safetensors"))
        let coverage = try await reopened.modelCoverage()
        XCTAssertEqual(coverage.first { $0.slot.product == .classifier }?.status, .stale)
        do {
            _ = try await reopened.exportPackage(name: "Damaged", version: "1.0.0")
            XCTFail("Corrupted classifier weights were exported")
        } catch { XCTAssertTrue(error.localizedDescription.contains("weights")) }
    }

    func testConflictingDuplicateIsRejectedEvenWithoutValidation() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let other = fixture.root.appendingPathComponent("Water-0/color_diff.png")
        let metadata = try XCTUnwrap(ImageMetadataStore.read(other))
        try Data(contentsOf: fixture.first).write(to: other)
        try ImageMetadataStore.write(metadata, to: other)
        var settings = fixture.settings
        settings.validationPercent = 0
        do {
            _ = try await fixture.project.trainClassifier(settings: settings) { _ in }
            XCTFail("An identical source cannot teach two conflicting labels")
        } catch { XCTAssertTrue(error.localizedDescription.contains("conflicting categories"), error.localizedDescription) }
    }

    func testStopAndRetagDuringTrainingLeaveNoPartialCandidate() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let project = fixture.project
        var settings = fixture.settings
        settings.epochs = 500
        settings.seed = -1
        do {
            _ = try await project.trainClassifier(settings: settings) { event in
                if event.update == 1 { Task { await project.cancelTraining() } }
            }
            XCTFail("Stop failed to interrupt the run")
        } catch is CancellationError {}
        let root = project.projectFolder.appendingPathComponent("classifier-checkpoints")
        let files = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        let saved = try XCTUnwrap(files.first)
        let state = try NativeWeights.read(from: saved.appendingPathComponent("last.safetensors"))
        XCTAssertNotNil(state["stage0.weight"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: saved.appendingPathComponent("last.mlmodel").path))
        settings.epochs = 1
        let file = fixture.first
        do {
            _ = try await project.trainClassifier(settings: settings) { event in
                if event.type == "export", var tag = try? ImageMetadataStore.read(file) {
                    tag.category = "Changed"
                    try? ImageMetadataStore.write(tag, to: file)
                }
            }
            XCTFail("A changed source set must not publish a candidate")
        } catch { XCTAssertTrue(error.localizedDescription.contains("changed"), error.localizedDescription) }
        let current = try await project.snapshot()
        XCTAssertTrue(current.artifacts.isEmpty)
        XCTAssertFalse(try FileManager.default.contentsOfDirectory(atPath: project.projectFolder.path)
            .contains { $0.hasPrefix(".classifier-") })
    }

    private struct Fixture {
        let root: URL
        let project: LoomProject
        var first: URL { root.appendingPathComponent("Brick-0/color_diff.png") }
        var settings: ClassifierSettings {
            var value = ClassifierSettings()
            value.epochs = 2
            value.batchSize = 4
            value.width = 8
            value.imageSize = 1024
            value.validationPercent = 50
            value.views = 1
            return value
        }

        init() throws {
            root = FileManager.default.temporaryDirectory.appendingPathComponent("classifier-" + UUID().uuidString)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            project = try LoomProject(sourceFolder: root)
            for category in ["Brick", "Water"] {
                for index in 0..<2 {
                    let folder = "\(category)-\(index)"
                    _ = try add(folder: folder, category: category, red: category == "Brick")
                    if index == 0 { _ = try add(folder: folder, category: category, red: false, depth: true) }
                }
            }
        }

        func add(folder: String, category: String?, red: Bool, depth: Bool = false, pattern: Bool = false) throws -> URL {
            let file = root.appendingPathComponent(folder + (depth ? "/color_disp.png" : "/color_diff.png"))
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            let context = try XCTUnwrap(CGContext(data: nil, width: 1024, height: 1024, bitsPerComponent: 8, bytesPerRow: 4096,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.setFillColor(red: red ? 1 : 0, green: folder.hasSuffix("1") ? 0.2 : 0.1, blue: red ? 0 : 1, alpha: 1)
            if depth { context.setFillColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1) }
            context.fill(CGRect(x: 0, y: 0, width: 1024, height: 1024))
            if pattern {
                for i in 0..<64 {
                    context.setFillColor(red: CGFloat(i) / 64, green: CGFloat(63 - i) / 64, blue: 0.5, alpha: 1)
                    context.fill(CGRect(x: i, y: 0, width: 1, height: i + 1))
                }
            }
            let output = try XCTUnwrap(CGImageDestinationCreateWithURL(file as CFURL, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(output, try XCTUnwrap(context.makeImage()), nil)
            XCTAssertTrue(CGImageDestinationFinalize(output))
            try ImageMetadataStore.write(.init(pairingKey: folder, role: depth ? .depth : .diffuse, category: category), to: file)
            return file
        }

        func remove() { try? FileManager.default.removeItem(at: root) }
    }
}
