import AppKit
import CoreGraphics
import ImageIO
import LoomCore
import LoomNative
import SwiftUI
import Testing
import UniformTypeIdentifiers
@testable import LoomFactory

@Suite(.serialized)
struct TrainingCheckpointUITests {
    @Test @MainActor
    func quittingDuringSourcePreparationCancelsBeforeTrainingWithoutRequestingACheckpoint() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("source-preparation-cancel-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try createPair(root)
        let model = FactoryModel(rememberSourceFolder: false)
        model.openFolder(root)
        for _ in 0..<1_000 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(5))
        }
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.setTrainingStartMode(.fresh)
        model.settings.training = .init(imageSize: 32, epochs: 1000, modelWidth: 8, modelBlocks: 1, validationFraction: 0)
        model.trainMap()
        #expect(model.busy && model.isTraining && model.trainingProgress == nil)
        #expect(await model.saveTrainingAndPrepareForTermination())
        #expect(!model.busy && !model.isTraining && !model.checkpointRequestPending)
        #expect(model.lastCheckpointDirectory == nil && model.errorMessage == nil)
        #expect(model.snapshot?.modelVersions.isEmpty == true)
    }

    @Test @MainActor
    func saveControlsReportQueuedAndSavedStateAndSourceSwitchPreservesRun() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("checkpoint-ui-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try createPair(root)
        let model = FactoryModel(rememberSourceFolder: false)
        model.openFolder(root)
        for _ in 0..<1_000 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(model.errorMessage == nil)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.setTrainingStartMode(.fresh)
        model.settings.training = TrainingSettings(imageSize: 32, epochs: 1_000, shuffleEachEpoch: false,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0, checkpointEveryEpochs: 100)
        #expect(model.canTrain)
        model.trainMap()
        #expect(model.busy && model.isTraining)
        for _ in 0..<1_000 {
            if model.trainingProgress != nil { break }
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(model.trainingProgress != nil)
        try render(model, name: "checkpoint-controls-running.png")
        model.saveCheckpoint()
        #expect(model.checkpointRequestPending)
        #expect(model.checkpointStatus?.contains("Checkpoint queued") == true)
        try render(model, name: "checkpoint-controls-queued.png")
        for _ in 0..<1_000 {
            if !model.checkpointRequestPending { break }
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(model.busy && model.isTraining)
        #expect(model.checkpointStatus?.contains("Saved step") == true)
        #expect(model.lastCheckpointDirectory != nil)
        try render(model, name: "checkpoint-controls-saved.png")
        model.saveAndStopTraining()
        #expect(model.checkpointRequestPending)
        #expect(model.checkpointStatus?.contains("Save & Stop queued") == true)
        let originalSource = model.sourceFolder
        model.openFolder(root.appendingPathComponent("another-source"))
        #expect(model.sourceFolder == originalSource)
        #expect(model.isTraining && model.busy)
        #expect(model.errorMessage?.contains("Save & Stop") == true)
        try render(model, name: "checkpoint-controls-save-stop-queued.png")
        #expect(await model.saveTrainingAndPrepareForTermination())
        #expect(!model.isTraining && !model.busy)
        #expect(!model.checkpointRequestPending)
        #expect(model.activityTitle.contains("training stopped"))
        let directory = try #require(model.lastCheckpointDirectory)
        let data = try Data(contentsOf: directory.appendingPathComponent("checkpoint.json"))
        let descriptor = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect((descriptor["updates"] as? Int ?? 0) > 0)
        #expect(descriptor["optimizer_path"] as? String != nil)
        #expect(descriptor["resume_cursor"] != nil)
        #expect(descriptor["status"] as? String == "saved_stopped")
        try render(model, name: "checkpoint-controls-stopped.png")
    }

    @Test @MainActor
    func independentTabsAndLiveReviewAndTestingSurviveSaveStopAndCompletion() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("live-review-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let bricks = root.appendingPathComponent("brick"), wood = root.appendingPathComponent("wood")
        try createPair(bricks)
        try createPair(wood, category: "Wood")
        let wide = root.appendingPathComponent("wide")
        try createPair(wide, width: 3024, height: 51)
        let model = FactoryModel(rememberSourceFolder: false)
        model.openFolder(root)
        try await waitUntil { !model.busy }
        let brickID = ImageMetadataStore.categoryID("Bricks"), woodID = ImageMetadataStore.categoryID("Wood")
        model.selectedDatasetID = brickID
        model.setTrainingStartMode(.fresh)
        model.settings.training = .init(imageSize: 32, epochs: 1000, shuffleEachEpoch: false,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0, checkpointEveryEpochs: 100,
            modelArchitecture: NativeArchitecture.compactIdentifier)
        model.setModelTestDataset(woodID)
        model.setModelTestMap(.normal)
        model.materialDatasetID = woodID
        #expect(model.visibleImages.count == 2)
        #expect(model.visibleImages.allSatisfy { $0.category == "Wood" })
        #expect(model.selectedDatasetID == brickID && model.eligiblePairCount == 2)
        model.trainMap()
        try await waitUntil { model.hasSaveableTrainingCheckpoint || !model.isTraining }
        try #require(model.isTraining)
        defer { if model.isTraining { model.cancel() } }
        model.workspaceSection = .materials
        model.materialDatasetID = brickID
        #expect(model.testDatasetID == woodID && model.testMap == .normal)
        let image = try #require(model.visibleImages.first { $0.url.deletingLastPathComponent().path == bricks.path && $0.role == .diffuse })
        #expect(!model.reviewLocked)
        model.review(image: image, category: "Wood", role: .normal, normalConvention: "directx",
            verified: true, note: "Reviewed during training", ignored: true)
        try await waitUntil { !model.isSavingReview }
        let reviewed = try #require(model.snapshot?.images.first { $0.id == image.id })
        #expect(reviewed.verified && reviewed.note == "Reviewed during training")
        #expect(reviewed.category == "Bricks" && reviewed.role == .diffuse && !reviewed.ignored)
        #expect(model.eligiblePairCount == 2 && model.isTraining)
        model.setMaterialReviewed(imageIDs: [image.id], verified: false)
        try await waitUntil { !model.isSavingReview }
        #expect(model.snapshot?.images.first { $0.id == image.id }?.verified == false)
        #expect(model.snapshot?.images.first { $0.id == image.id }?.note == "Reviewed during training")
        model.saveCheckpoint()
        try await waitUntil { !model.checkpointRequestPending && model.lastCheckpointDirectory != nil }
        try await waitUntil { model.snapshot?.modelVersions.first?.checkpoint != nil }
        let running = try #require(model.snapshot?.modelVersions.first)
        model.updateModelVersionMetadata(running, name: "Current brick model", notes: "Live checkpoint")
        try await waitUntil { !model.isSavingReview }
        #expect(model.snapshot?.modelVersions.first?.notes == "Live checkpoint")
        model.showModelTesting(running)
        model.setModelTestInput(image.url)
        #expect(model.canTestModel && model.canTestAllCheckpoints)
        let step = try #require(model.trainingProgress?.completedSteps)
        model.testModel()
        #expect(model.isTesting && model.isTraining)
        model.cancelTest()
        try await waitUntil { !model.isTesting }
        #expect(model.isTraining && model.canTestModel && model.errorMessage == nil)
        model.testModel()
        try await waitUntil { !model.isTesting }
        #expect(model.modelTestResult?.runID == running.id)
        #expect(model.modelTestResult?.width == 64)
        #expect(model.isTraining && model.errorMessage == nil)
        try await waitUntil { (model.trainingProgress?.completedSteps ?? 0) > step }
        model.testAllCheckpoints()
        try await waitUntil { !model.isTesting }
        #expect(model.checkpointProgression?.results.isEmpty == false)
        #expect(model.isTraining && model.errorMessage == nil)
        model.materialDatasetID = woodID
        model.workspaceSection = .materials
        model.setModelTestDataset(woodID)
        model.setModelTestMap(.normal)
        model.saveAndStopTraining()
        await model.waitForTrainingToFinish()
        #expect(model.workspaceSection == .materials && model.materialDatasetID == woodID)
        #expect(model.testDatasetID == brickID && model.testMap == .depth)
        #expect(model.selectedTestVersionID == running.id)
        #expect(model.effectiveTestWeightSource == .checkpoint)
        #expect(model.selectedTestCheckpoint?.status == "saved_stopped")
        #expect(model.selectedTestCheckpoint?.revisionID == model.selectedTestVersion?.checkpoint?.revisionID)
        #expect(model.errorMessage == nil && !model.busy)

        model.setTrainingStartMode(.fresh)
        model.settings.training.epochs = 1
        model.trainMap()
        await model.waitForTrainingToFinish()
        #expect(model.selectedTestVersionID != running.id)
        #expect(model.effectiveTestWeightSource == .model)
        #expect(model.selectedTestVersion?.status == "completed")
        #expect(model.materialDatasetID == woodID && model.workspaceSection == .training)
        let source = try #require(model.testDiffuseImages.first { $0.url.deletingLastPathComponent().path == wide.path })
        let original = try Data(contentsOf: source.url)
        model.setModelTestInput(source.url)
        model.testModel()
        try await waitUntil { !model.isTesting }
        #expect(model.errorMessage == nil)
        #expect(model.modelTestResult?.width == 2048 && model.modelTestResult?.height == 48)
        #expect(try Data(contentsOf: source.url) == original)
    }

    @Test @MainActor
    func compactV21CopySelectsAndTestsNewModelWithoutChangingOriginal() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("compact-copy-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try createPair(root)
        let model = FactoryModel(rememberSourceFolder: false)
        model.openFolder(root)
        try await waitUntil { !model.busy }
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.selectedMap = .depth
        model.setTrainingStartMode(.fresh)
        model.settings.training = .init(imageSize: 64, epochs: 1, modelWidth: 8, modelBlocks: 1, validationFraction: 0,
                                        modelArchitecture: NativeArchitecture.compactV2Identifier)
        model.trainMap()
        await model.waitForTrainingToFinish()
        let parent = try #require(model.selectedTestVersion)
        model.showModelTesting(parent)
        model.testWeightSource = .model
        let input = try #require(model.testDiffuseImages.first?.url)
        model.setModelTestInput(input)
        let original = parent.directory.appendingPathComponent("model.safetensors")
        let before = try Data(contentsOf: original)
        model.createCompactV21Copy()
        try await waitUntil { !model.busy }
        #expect(model.errorMessage == nil)
        #expect(try Data(contentsOf: original) == before)
        let copy = try #require(model.selectedTestVersion)
        #expect(copy.id != parent.id && copy.settings?.modelArchitecture == NativeArchitecture.compactV2SharedIdentifier)
        #expect(copy.lineage?.parentRunID == parent.id && copy.lineage?.source == .model)
        #expect(model.effectiveTestWeightSource == .model && model.testInputURL == input)
        model.testModel()
        try await waitUntil { !model.isTesting }
        #expect(model.errorMessage == nil && model.modelTestResult?.runID == copy.id)
    }

    @MainActor private func waitUntil(_ ready: () -> Bool) async throws {
        for _ in 0..<6000 {
            if ready() { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(ready())
    }

    @MainActor private func render(_ model: FactoryModel, name: String) throws {
        let size = NSSize(width: 460, height: 920)
        let view = NSHostingView(rootView: RunPanel(model: model).frame(width: size.width).padding(14))
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.frame = NSRect(origin: .zero, size: size)
        view.layoutSubtreeIfNeeded()
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        let data = try #require(bitmap.representation(using: .png, properties: [:]))
        #expect(data.count > 1_000)
        let directory = URL(fileURLWithPath: ProcessInfo.processInfo.environment["LOOM_FACTORY_UI_RENDER_OUTPUT"] ?? "/tmp/loom-checkpoint-controls-ui")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try data.write(to: directory.appendingPathComponent(name))
        window.close()
    }

    private func createPair(_ root: URL, category: String = "Bricks", width: Int = 64, height: Int = 64) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for role in [MapRole.diffuse, .depth] {
            let pixels = Data(repeating: 127, count: width * height * 3)
            let provider = try #require(CGDataProvider(data: pixels as CFData))
            let image = try #require(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
            let file = root.appendingPathComponent("material_\(role.rawValue).png")
            let destination = try #require(CGImageDestinationCreateWithURL(file as CFURL, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(destination, image, nil)
            #expect(CGImageDestinationFinalize(destination))
            var metadata = ImageMetadata(pairingKey: root.lastPathComponent, role: role)
            metadata.category = category; metadata.roleWasManuallySelected = true; metadata.pairingWasManuallySelected = true
            try ImageMetadataStore.write(metadata, to: file)
        }
    }
}
