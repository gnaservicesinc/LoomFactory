import CoreML
import Foundation
import ImageIO
import LoomNative
import UniformTypeIdentifiers
import XCTest
@testable import LoomCore

@MainActor
final class ClassifierTrainingTests: XCTestCase {
    func testPlanUsesWholeMaterialsAndStratifiedRepeatableHoldout() throws {
        func image(_ folder: String, _ name: String, _ category: String?, _ side: Int = 512,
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

    func testPrefetchPreservesSeededCropPixelsOrderAndShortLastBatch() throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let file = try fixture.add(folder: "Pattern", category: "Brick", red: true, pattern: true)
        let sample = ClassifierSample(folder: file.deletingLastPathComponent(), file: file, imageID: "1",
                                      category: "Brick", categoryID: "brick", width: 64, height: 64)
        let examples = (0..<65).map { ClassifierExample(sample: sample, label: $0, view: $0 % 4) }
        let views = ClassifierViews(size: 64)
        var actual = FactoryRandom(seed: 42), reference = FactoryRandom(seed: 42)
        let full = try classifierTensor(file, width: 64, height: 64)
        let large = try classifierTensor(file, width: 128, height: 128)
        var orientations = Set<Int>(), seen = 0
        try views.forEachBatch(examples, batchSize: 3, transform: true, random: &actual,
                               cancellation: NativeCancellation()) { batch, inputs in
            XCTAssertEqual(batch.startIndex, seen)
            XCTAssertEqual(inputs.count, batch.count * 3 * 64 * 64)
            var expected = [Float]()
            expected.reserveCapacity(inputs.count)
            for example in batch {
                let crop = example.view > 0
                let side = crop ? 128 : 64
                let x = crop ? Int.random(in: 0...64, using: &reference) : 0
                let y = crop ? Int.random(in: 0...64, using: &reference) : 0
                let orientation = Int.random(in: 0..<8, using: &reference)
                orientations.insert(orientation)
                (crop ? large : full).withUnsafeBufferPointer(ofType: Float.self) { pixels in
                    for channel in 0..<3 {
                        for row in 0..<64 {
                            for column in 0..<64 {
                                let u = orientation & 1 == 0 ? column : 63 - column
                                let v = orientation & 2 == 0 ? row : 63 - row
                                let sx = x + (orientation & 4 == 0 ? u : v)
                                let sy = y + (orientation & 4 == 0 ? v : u)
                                expected.append(pixels[(channel * side + sy) * side + sx])
                            }
                        }
                    }
                }
            }
            XCTAssertTrue(inputs == expected)
            seen += batch.count
        }
        XCTAssertEqual(orientations.count, 8)
        XCTAssertEqual(seen, examples.count)
        XCTAssertEqual(actual.state, reference.state)
    }

    func testTrainTextureCNNRestoreChoiceCategorizeAndPackage() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let project = fixture.project
        let data = try Data(contentsOf: fixture.first)
        var settings = fixture.settings
        var preferences = ProjectSettings()
        preferences.classifier = settings
        try await project.updateSettings(preferences)
        let trained = try await project.trainClassifier(settings: settings) { _ in }
        let report = try XCTUnwrap(trained.classifierReport)
        XCTAssertEqual(trained.architecture, ClassifierNetwork.textureCNN.rawValue)
        XCTAssertNotNil(report.validationAccuracy)
        XCTAssertEqual(report.categories.map(\.validation), [1, 1])
        XCTAssertTrue((1...settings.epochs).contains(report.savedEpoch))
        let weights = try NativeWeights.read(from: trained.directory.appendingPathComponent("weights.safetensors"))
        XCTAssertEqual(weights["stage0.weight"]?.shape, [8, 3, 3, 3])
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
        let summary = try await reopened.categorize(using: trained.directory.appendingPathComponent("model.mlmodel")) { _, _ in }
        XCTAssertEqual(summary.predictionCount, 1)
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
        XCTAssertEqual(classifier["inputType"] as? String, "image")
        XCTAssertEqual(classifier["inputWidth"] as? Int, settings.imageSize)
        let packaged = destination.appendingPathComponent(try XCTUnwrap(classifier["weightsPath"] as? String))
        XCTAssertEqual(try NativeWeights.read(from: packaged), weights)
        if let folder = ProcessInfo.processInfo.environment["LOOM_FACTORY_CLASSIFIER_TEST_OUTPUT"] {
            let output = URL(fileURLWithPath: folder).appendingPathComponent(archive.lastPathComponent)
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

    func testStopAndRetagDuringTrainingLeaveNoPartialCandidate() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let project = fixture.project
        var settings = fixture.settings
        settings.epochs = 500
        do {
            _ = try await project.trainClassifier(settings: settings) { event in
                if event.update == 1 { Task { await project.cancelTraining() } }
            }
            XCTFail("Stop failed to interrupt the run")
        } catch is CancellationError {}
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
            value.imageSize = 64
            value.views = 2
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
            let context = try XCTUnwrap(CGContext(data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 256,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.setFillColor(red: red ? 1 : 0, green: 0.1, blue: red ? 0 : 1, alpha: 1)
            if depth { context.setFillColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1) }
            context.fill(CGRect(x: 0, y: 0, width: 64, height: 64))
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
