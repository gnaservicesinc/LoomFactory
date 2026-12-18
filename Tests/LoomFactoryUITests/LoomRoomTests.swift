import AppKit
import ImageIO
import LoomCore
import SwiftUI
import Testing
import UniformTypeIdentifiers
@testable import LoomFactory

@Suite(.serialized)
struct LoomRoomTests {
    @Test @MainActor
    func classifierTabTrainsAndPinsVersionWithoutReplacingMapTrainingSettings() async throws {
        let fixture = try Fixture(grouped: true, classifier: true)
        defer { fixture.remove() }
        let project = try LoomProject(sourceFolder: fixture.source)
        let current = try await project.snapshot()
        let image = try #require(current.images.first)
        try await project.updateImage(id: image.id, category: "Wood", verified: false, note: "")
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.workspaceSection = .classifier
        let mapSettings = model.settings.training
        model.settings.classifier.epochs = 1
        model.settings.classifier.views = 1
        model.settings.classifier.batchSize = 2
        model.trainClassifier()
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(!model.busy)
        #expect(model.errorMessage == nil)
        let saved = try #require(model.classifier)
        #expect(saved.classifierReport?.settings == model.settings.classifier)
        #expect(saved.classifierReport?.validationAccuracy != nil)
        model.chooseClassifier(saved.id)
        try await finishLoading(model)
        #expect(model.modelCoverage.first { $0.slot.product == .classifier }?.selectedRunID == saved.id)
        #expect(model.settings.training == mapSettings)
        #expect(model.workspaceSection == .classifier)
        try await render(model: model, size: NSSize(width: 1120, height: 760), name: "classifier-trained.png")
    }

    @Test @MainActor
    func diffuseGeneratorTrainsDrawsAndKeepsClassifierSelection() async throws {
        let fixture = try Fixture(grouped: true, classifier: true)
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        let selected = model.selectedDatasetID
        let settings = model.settings
        model.workspaceSection = .diffuseGenerator
        model.generatorCategory = try #require(model.snapshot?.datasets.map(\.id).sorted().first)
        model.generatorSettings.epochs = 1
        model.generatorSettings.sourceResolutionLevels = 1
        model.generatorSettings.cropsPerHighResImage = 1
        model.generatorSettings.width = 16
        model.generatorSettings.imageSize = 128
        model.trainGenerator()
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let run = try #require(model.generatorRuns.first)
        #expect(run.id == model.generatorRunID)
        #expect(run.materialCount == model.generatorPlan(for: model.generatorCategory).materialCount)
        model.generateDiffuse(run: run, seed: 42, size: 1024, steps: 3)
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let file = try #require(model.generatedDiffuse)
        #expect(FileManager.default.fileExists(atPath: file.path))
        #expect(model.settings.classifier == settings.classifier)
        #expect(model.settings.training == settings.training)
        #expect(model.selectedDatasetID == selected)
        try await render(model: model, size: NSSize(width: 1120, height: 760), name: "diffuse-generator.png")
    }

    @Test @MainActor
    func diffuseGeneratorArchitectureTargetsAndEXRControlsInUI() async throws {
        let fixture = try Fixture(grouped: true, classifier: false, quadruple: true)
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        let snapshot = try #require(model.snapshot)
        model.workspaceSection = .diffuseGenerator
        model.generatorCategory = try #require(snapshot.datasets.map(\.id).sorted().first)

        let app = NSApplication.shared
        let previousEnhancedUI = app.value(forKey: "accessibilityEnhancedUserInterface") ?? false
        app.setValue(true, forKey: "accessibilityEnhancedUserInterface")
        defer { app.setValue(previousEnhancedUI, forKey: "accessibilityEnhancedUserInterface") }

        let hostResult = try await host(DiffuseGeneratorWorkspace(model: model, snapshot: snapshot), size: NSSize(width: 1120, height: 1100))
        defer { hostResult.window.close() }
        #expect(findControl(in: hostResult.view, identifier: "diffuse.architectureMode") != nil)
        #expect(findControl(in: hostResult.view, identifier: "diffuse.flowVersion") != nil)
        #expect(findControl(in: hostResult.view, identifier: "diffuse.targetMode") != nil)
        #expect(model.effectiveGeneratorSettings.flowVersion == .v24)
        #expect(model.effectiveGeneratorSettings.architectureSummaryLabel == "Single-step Flow v2.4")

        let v24Params = model.effectiveGeneratorSettings.parameterCount()
        model.generatorSettings.flowVersion = .v23
        try await Task.sleep(for: .milliseconds(100))
        hostResult.view.layoutSubtreeIfNeeded()
        #expect(model.effectiveGeneratorSettings.flowVersion == .v23)
        #expect(model.effectiveGeneratorSettings.architectureSummaryLabel == "Single-step Flow v2.3")
        #expect(model.effectiveGeneratorSettings.parameterCount() != v24Params)
        model.generatorSettings.flowVersion = .v24

        model.generatorSettings.architectureMode = .legacyCompact
        try await Task.sleep(for: .milliseconds(100))
        hostResult.view.layoutSubtreeIfNeeded()
        #expect(findControl(in: hostResult.view, identifier: "diffuse.flowVersion") == nil)

        model.generatorSettings.architectureMode = .cascaded
        model.generatorSettings.targetMode = .jointPBR
        model.generatorSettings.imageSize = 128
        try await Task.sleep(for: .milliseconds(100))
        hostResult.view.layoutSubtreeIfNeeded()
        #expect(findControl(in: hostResult.view, identifier: "diffuse.flowVersion") != nil)
        #expect(findControl(in: hostResult.view, identifier: "diffuse.refinerWidth") != nil)
        let pbrPlan = model.generatorPlan(for: model.generatorCategory)
        #expect(!pbrPlan.samples.isEmpty)
        #expect(pbrPlan.samples.allSatisfy { $0.normalFile != nil && $0.roughnessFile != nil && $0.depthFile != nil })

        model.generatorSettings.architectureMode = .singleStep
        model.generatorSettings.sourceResolutionLevels = 1
        model.generatorSettings.cropsPerHighResImage = 1
        model.generatorSettings.width = 8
        model.generatorSettings.gradientAccumulationSteps = 1
        model.generatorSettings.epochs = 1
        model.trainGenerator()
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let run = try #require(model.generatorRuns.first)
        #expect(run.resolvedTargetMode == .jointPBR)
        #expect(run.product == "pbr-flow-v2")

        let postTrainHost = try await host(DiffuseGeneratorWorkspace(model: model, snapshot: snapshot), size: NSSize(width: 1120, height: 1100))
        defer { postTrainHost.window.close() }
        #expect(findControl(in: postTrainHost.view, identifier: "diffuse.exportLinearEXR") != nil)

        model.setGeneratorStartMode(.exportedModel)
        model.generatorSettings.architectureMode = .cascaded
        model.generatorSettings.flowVersion = .v23
        model.generatorSettings.targetMode = .diffuseOnly
        model.generatorSettings.width = 32
        #expect(model.effectiveGeneratorSettings.architectureMode == .singleStep)
        #expect(model.effectiveGeneratorSettings.flowVersion == .v24)
        #expect(model.effectiveGeneratorSettings.targetMode == .jointPBR)
        #expect(model.effectiveGeneratorSettings.width == 8)

        let contHost = try await host(DiffuseGeneratorWorkspace(model: model, snapshot: snapshot), size: NSSize(width: 1120, height: 1100))
        defer { contHost.window.close() }
        let lockedVersionPicker = try #require(findControl(in: contHost.view, identifier: "diffuse.flowVersion"))
        #expect(!lockedVersionPicker.isEnabled)

        model.generatorSettings.flowVersion = .v22
        model.setGeneratorStartMode(.fresh)
        #expect(model.effectiveGeneratorSettings.flowVersion == .v24)

        model.generateDiffuse(run: run, seed: 19, size: 1024, steps: 2, exportLinearEXR: true)
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let result = try #require(model.generatedMaterialResult)
        #expect(result.diffuseLinearEXR != nil)
        #expect(result.normalEXR != nil)
        #expect(result.roughnessEXR != nil)
        #expect(result.heightEXR != nil)
        try await render(model: model, size: NSSize(width: 1120, height: 1100), name: "diffuse-generator-joint-pbr.png")
    }

    @Test @MainActor
    func missingMapsTabTrainsAndReplacesWithoutChangingOtherTabs() async throws {
        let fixture = try Fixture(grouped: true, classifier: false, quadruple: true)
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        let selected = model.selectedDatasetID
        let settings = model.settings
        model.workspaceSection = .missingMaps
        model.missingMapsSettings.epochs = 1
        model.missingMapsSettings.cropsPerHighResImage = 1
        model.missingMapsSettings.width = 16
        model.missingMapsSettings.imageSize = 128
        #expect(model.missingMapsSettings.sourceResolutionLevels == 0)
        #expect(model.missingMapsPlan(for: "").materialCount == 3)
        #expect(model.missingMapsPlan(for: "").sourceSetCount == 6)
        #expect(model.missingMapsPlan(for: "").optimizerStepsPerEpoch == 6)
        model.missingMapsSettings.sourceResolutionLevels = 1
        #expect(model.missingMapsPlan(for: "").materialCount == 3)
        #expect(model.missingMapsPlan(for: "").sourceSetCount == 3)
        model.trainMissingMaps()
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let run = try #require(model.missingMapsRuns.first)
        #expect(run.id == model.missingMapsRunID)
        #expect(run.materialCount == 3)
        let normal = fixture.source.appendingPathComponent("bark_brown_01/bark_brown_01_nor_gl_1k.png")
        let rough = fixture.source.appendingPathComponent("bark_brown_01/bark_brown_01_rough_1k.png")
        let depth = fixture.source.appendingPathComponent("bark_brown_01/bark_brown_01_disp_1k.png")
        model.replaceMissingMaps(run: run, diffuse: nil, normal: normal, roughness: rough, depth: depth)
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let result = try #require(model.missingMapsResult)
        let generated = try #require(result.generatedFiles[.diffuse])
        #expect(FileManager.default.fileExists(atPath: generated.path))
        #expect(model.settings.classifier == settings.classifier)
        #expect(model.settings.training == settings.training)
        #expect(model.selectedDatasetID == selected)
        try await render(model: model, size: NSSize(width: 1120, height: 760), name: "missing-maps.png")
    }

    @Test @MainActor
    func diffuseGeneratorAndMissingMapsSupportSaveCheckpointAndSaveAndStopInUIModel() async throws {
        let fixture = try Fixture(grouped: true, classifier: false, quadruple: true)
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)

        // Diffuse Generator: live Save Checkpoint + Save & Stop -> generate from checkpoint -> resume
        model.workspaceSection = .diffuseGenerator
        model.generatorCategory = try #require(model.snapshot?.datasets.map(\.id).sorted().first)
        model.generatorSettings.epochs = 4
        model.generatorSettings.sourceResolutionLevels = 2
        model.generatorSettings.cropsPerHighResImage = 2
        model.generatorSettings.width = 16
        model.generatorSettings.imageSize = 128
        model.generatorSettings.seed = 42
        model.generatorSettings.checkpointEveryEpochs = 10
        model.generatorRunLabel = "UI Save & Stop Flow"
        model.trainGenerator()
        #expect(model.isTraining)

        for _ in 0..<1500 {
            if model.hasSaveableTrainingCheckpoint { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.hasSaveableTrainingCheckpoint)
        model.saveCheckpoint()
        for _ in 0..<1500 {
            if !model.checkpointRequestPending { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(model.isTraining)

        model.saveAndStopTraining()
        for _ in 0..<1500 {
            if !model.primaryBusy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(!model.isTraining)
        #expect(model.activityTitle == "Checkpoint saved · training stopped")
        let stoppedGen = try #require(model.generatorVersions.first { $0.id == model.generatorRunID })
        #expect(stoppedGen.status == "saved_stopped")
        #expect(stoppedGen.label == "UI Save & Stop Flow")
        #expect(model.generatorWeightSource == .checkpoint)
        model.generateDiffuse(
            version: stoppedGen, source: .checkpoint,
            checkpointID: stoppedGen.checkpoint?.revisionID,
            seed: 7, size: 1024, steps: 2
        )
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(model.generatedDiffuse != nil)

        // Missing Maps: live Save & Stop -> replace missing diffuse from stopped checkpoint
        model.workspaceSection = .missingMaps
        model.missingMapsSettings.epochs = 4
        model.missingMapsSettings.sourceResolutionLevels = 2
        model.missingMapsSettings.cropsPerHighResImage = 2
        model.missingMapsSettings.width = 16
        model.missingMapsSettings.imageSize = 128
        model.missingMapsSettings.seed = 42
        model.missingMapsSettings.checkpointEveryEpochs = 10
        model.missingMapsRunLabel = "UI Save & Stop Replacer"
        model.trainMissingMaps()
        #expect(model.isTraining)

        for _ in 0..<1500 {
            if model.hasSaveableTrainingCheckpoint { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.hasSaveableTrainingCheckpoint)
        model.saveAndStopTraining()
        for _ in 0..<1500 {
            if !model.primaryBusy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(!model.isTraining)
        #expect(model.activityTitle == "Checkpoint saved · training stopped")
        let stoppedMap = try #require(model.missingMapsVersions.first { $0.id == model.missingMapsRunID })
        #expect(stoppedMap.status == "saved_stopped")
        #expect(stoppedMap.label == "UI Save & Stop Replacer")
        #expect(model.missingMapsWeightSource == .checkpoint)

        let normal = fixture.source.appendingPathComponent("bark_brown_01/bark_brown_01_nor_gl_1k.png")
        let rough = fixture.source.appendingPathComponent("bark_brown_01/bark_brown_01_rough_1k.png")
        let depth = fixture.source.appendingPathComponent("bark_brown_01/bark_brown_01_disp_1k.png")
        model.replaceMissingMaps(
            version: stoppedMap, source: .checkpoint,
            checkpointID: stoppedMap.checkpoint?.revisionID,
            diffuse: nil, normal: normal, roughness: rough, depth: depth
        )
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(model.missingMapsResult?.generatedFiles[.diffuse] != nil)
    }

    @Test @MainActor
    func diffuseAndMissingMapsStopButtonsStayEnabledAndCancelDuringGeneration() async throws {
        let fixture = try Fixture(grouped: true, classifier: true, quadruple: true)
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)

        model.workspaceSection = .diffuseGenerator
        model.generatorCategory = try #require(model.snapshot?.datasets.map(\.id).sorted().first)
        model.generatorSettings.epochs = 1
        model.generatorSettings.sourceResolutionLevels = 1
        model.generatorSettings.cropsPerHighResImage = 1
        model.generatorSettings.width = 16
        model.generatorSettings.imageSize = 128
        model.trainGenerator()
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let diffuseRun = try #require(model.generatorRuns.first)

        model.workspaceSection = .missingMaps
        model.missingMapsSettings.epochs = 1
        model.missingMapsSettings.sourceResolutionLevels = 1
        model.missingMapsSettings.cropsPerHighResImage = 1
        model.missingMapsSettings.width = 16
        model.missingMapsSettings.imageSize = 128
        model.trainMissingMaps()
        for _ in 0..<1500 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(!model.missingMapsRuns.isEmpty)

        let snapshot = try #require(model.snapshot)
        model.workspaceSection = .diffuseGenerator
        model.generateDiffuse(run: diffuseRun, seed: 42, size: 1024, steps: 100)
        defer { model.cancelTest() }
        #expect(model.isTesting)
        #expect(model.testControlsLocked)
        #expect(!model.isStoppingTest)

        let app = NSApplication.shared
        let previousEnhancedUI = app.value(forKey: "accessibilityEnhancedUserInterface") ?? false
        app.setValue(true, forKey: "accessibilityEnhancedUserInterface")
        defer { app.setValue(previousEnhancedUI, forKey: "accessibilityEnhancedUserInterface") }

        let diffuseHost = try await host(DiffuseGeneratorWorkspace(model: model, snapshot: snapshot), size: NSSize(width: 1120, height: 1100))
        defer { diffuseHost.window.close() }
        let diffuseStop = try #require(findControl(in: diffuseHost.view, identifier: "diffuse.stop"))
        let diffuseGenerate = try #require(findControl(in: diffuseHost.view, identifier: "diffuse.generate"))
        #expect(diffuseStop.isEnabled)
        #expect(!diffuseGenerate.isEnabled)

        let missingHost = try await host(MissingMapsWorkspace(model: model, snapshot: snapshot), size: NSSize(width: 1120, height: 1100))
        defer { missingHost.window.close() }
        let missingStop = try #require(findControl(in: missingHost.view, identifier: "missingMaps.stop"))
        let missingGenerate = try #require(findControl(in: missingHost.view, identifier: "missingMaps.generate"))
        #expect(missingStop.isEnabled)
        #expect(!missingGenerate.isEnabled)

        #expect(model.isTesting && !model.isStoppingTest)
        #expect(diffuseStop.press())
        #expect(model.isStoppingTest)
        #expect(model.testStatus == "Stopping…")

        for _ in 0..<1500 {
            if !model.isTesting { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(!model.isTesting)
        #expect(!model.isStoppingTest)
        #expect(!model.testControlsLocked)
        #expect(model.errorMessage == nil)
        #expect(model.generatedDiffuse == nil)
    }

    @Test @MainActor
    func classifierWorkspaceKeepsMaterialTrainingIndependent() async throws {
        let fixture = try Fixture(grouped: true, classifier: true)
        defer { fixture.remove() }
        let project = try LoomProject(sourceFolder: fixture.source)
        let current = try await project.snapshot()
        let image = try #require(current.images.first)
        try await project.updateImage(id: image.id, category: "Wood", verified: false, note: "")
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        let dataset = model.selectedDatasetID
        let training = model.settings.training
        model.trainCoverageSlot(slot: ModelSlot(group: .project, product: .classifier))
        #expect(model.workspaceSection == .classifier)
        #expect(model.classifierPlan.validationCount == 1)
        #expect(model.classifierPlan.trainingCount == 2)
        model.settings.classifier.views = 2
        #expect(model.classifierPlan.examplesPerEpoch == 4)
        try await render(model: model, size: NSSize(width: 1120, height: 760), name: "classifier-1120.png")
        #expect(model.settings.classifier.network == .textureCNN)
        model.settings.classifier.validationPercent = 0
        #expect(model.classifierPlan.trainingCount == 3)
        #expect(model.classifierPlan.validationCount == 0)
        #expect(model.selectedDatasetID == dataset)
        #expect(model.settings.training == training)
        try await render(model: model, size: NSSize(width: 1380, height: 980), name: "classifier-1380.png")
    }

    @Test @MainActor
    func photoTrainingWorkspaceRendersAtSupportedSizesWithoutChangingMaterialTraining() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        let dataset = model.selectedDatasetID
        let settings = model.settings
        let images = model.snapshot?.images.map(\.id)
        model.workspaceSection = .photoTraining
        for size in [NSSize(width: 1120, height: 760), NSSize(width: 1380, height: 980)] {
            try await render(model: model, size: size, name: "loom-room-\(Int(size.width))x\(Int(size.height))-photo-training.png")
        }
        #expect(model.workspaceSection == .photoTraining)
        #expect(!model.busy)
        #expect(model.selectedDatasetID == dataset)
        #expect(model.settings == settings)
        #expect(model.snapshot?.images.map(\.id) == images)
        model.workspaceSection = .training
        #expect(model.selectedDatasetID == dataset)
    }

    @Test @MainActor
    func nativeRoomRendersGroupedMaterialsWithSeparateBumpAndDepthMaps() async throws {
        let fixture = try Fixture(grouped: true)
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        #expect(model.visibleMaterialFolders.count == 3)
        #expect(model.visibleImages.count == 18)
        #expect(model.visibleMaterialFolders.allSatisfy { $0.resolutions.count == 2 && $0.imageCount == 6 })
        #expect(model.selectedImage?.role == .diffuse)
        let bump = try #require(model.visibleImages.first { $0.role == .bump })
        model.selectedImageID = bump.id
        for size in [NSSize(width: 1200, height: 800), NSSize(width: 1380, height: 980)] {
            try await render(model: model, size: size, name: "loom-room-\(Int(size.width))x\(Int(size.height))-grouped-materials.png")
        }
    }

    @Test @MainActor
    func nativeRoomRendersAtMinimumAndDefaultSizesWithRealProjectState() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        #expect(model.snapshot?.images.count == 2)
        #expect(model.snapshot?.datasets.count == 1)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.settings.training.imageSize = 256
        #expect(model.canTrain)
        #expect(model.eligiblePairCount == 1)
        for size in [NSSize(width: 1200, height: 800), NSSize(width: 1380, height: 980)] {
            try await render(model: model, size: size, name: "loom-room-\(Int(size.width))x\(Int(size.height))-project.png")
        }
        let empty = FactoryModel(rememberSourceFolder: false)
        try await render(model: empty, size: NSSize(width: 1200, height: 800), name: "loom-room-1200x800-start.png")
    }

    @Test @MainActor
    func focusedTrainingWorkspaceRendersControlsBesidePersistentRunProgress() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.settings.training.imageSize = 256
        model.settings.training.batchSize = 1
        model.settings.training.gradientAccumulationSteps = 4
        model.settings.training.optimizer = .adamW
        model.workspaceSection = .training
        #expect(model.canTrain)
        #expect(model.effectiveTrainingSettings.parameterCount(map: .depth) > 0)
        #expect(model.settings.training.effectiveBatchSize == 4)
        for size in [NSSize(width: 1200, height: 800), NSSize(width: 1380, height: 980)] {
            try await render(model: model, size: size, name: "loom-room-\(Int(size.width))x\(Int(size.height))-training.png")
        }
        let datasetID = model.selectedDatasetID
        model.workspaceSection = .package
        #expect(model.selectedDatasetID == datasetID)
        #expect(model.sourceFolder == fixture.source)
        try await render(model: model, size: NSSize(width: 1380, height: 980), name: "loom-room-1380x980-package.png")
        model.workspaceSection = .materials
        #expect(model.eligiblePairCount == 1)
        #expect(model.selectedDatasetID == datasetID)
    }

    @Test @MainActor
    func changingSourceFolderClearsDatasetSelectionAndRestoresFolderSettings() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let second = fixture.root.appendingPathComponent("Second Source", isDirectory: true)
        try FileManager.default.createDirectory(at: second, withIntermediateDirectories: true)
        let firstProject = try LoomProject(sourceFolder: fixture.source)
        try await firstProject.updateSettings(ProjectSettings(modelName: "Bricks Loom", training: .init(imageSize: 256, shuffleEachEpoch: false)))
        let secondProject = try LoomProject(sourceFolder: second)
        try await secondProject.updateSettings(ProjectSettings(modelName: "Wood Loom", training: .init(imageSize: 1024, shuffleEachEpoch: true)))
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        #expect(model.settings.modelName == "Bricks Loom")
        #expect(model.settings.training.imageSize == 256)
        model.workspaceSection = .training
        model.openFolder(second)
        #expect(model.workspaceSection == .materials)
        #expect(model.snapshot == nil)
        #expect(model.selectedDatasetID.isEmpty)
        #expect(model.selectedImageID == nil)
        #expect(!model.canTrain)
        try await finishLoading(model)
        #expect(model.settings.modelName == "Wood Loom")
        #expect(model.settings.training.imageSize == 1024)
        #expect(model.snapshot?.images.isEmpty == true)
        try await load(model, fixture.source)
        #expect(model.settings.modelName == "Bricks Loom")
        #expect(model.settings.training.imageSize == 256)
        #expect(model.settings.training.shuffleEachEpoch == false)
    }

    @Test @MainActor
    func idleFolderPollRemovesDeletedImagesAndUpdatesCurrentTags() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.settings.training.imageSize = 256
        #expect(model.eligiblePairCount == 1)
        let image = try #require(model.snapshot?.images.first { $0.role == .depth })
        var tag = try #require(try ImageMetadataStore.read(image.url))
        tag.category = "Wood"
        try ImageMetadataStore.write(tag, to: image.url)
        await model.pollFolder()
        #expect(model.eligiblePairCount == 0)
        #expect(!model.canTrain)
        #expect(model.snapshot?.datasets.count == 2)
        try FileManager.default.removeItem(at: image.url)
        await model.pollFolder()
        #expect(model.snapshot?.images.count == 1)
        #expect(model.snapshot?.images.contains { $0.id == image.id } == false)
    }

    @Test @MainActor
    func unavailableFolderClearsTrainingMembershipAndRestoresItWhenTheFolderReturns() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.settings.training.imageSize = 256
        #expect(model.canTrain)
        let moved = fixture.root.appendingPathComponent("Temporarily Moved", isDirectory: true)
        try FileManager.default.moveItem(at: fixture.source, to: moved)
        await model.pollFolder()
        #expect(model.snapshot == nil)
        #expect(!model.canTrain)
        #expect(model.sourceIssue != nil)
        #expect(model.errorMessage == nil)
        await model.pollFolder()
        #expect(model.errorMessage == nil)
        try FileManager.default.moveItem(at: moved, to: fixture.source)
        await model.pollFolder()
        #expect(model.sourceIssue == nil)
        #expect(model.snapshot?.images.count == 2)
        #expect(model.canTrain)
    }

    @Test @MainActor
    func manualReviewSavesNormalConventionOnTheActualImage() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        let image = try #require(model.snapshot?.images.first { $0.role == .depth })
        model.review(image: image, category: "Bricks", role: .normal, normalConvention: "directx", verified: true, note: "Reviewed normal")
        try await finishLoading(model)
        let refreshed = try #require(model.snapshot?.images.first { $0.id == image.id })
        #expect(refreshed.role == .normal)
        #expect(refreshed.normalConvention == "directx")
        #expect(refreshed.note == "Reviewed normal")
        let tag = try #require(try ImageMetadataStore.read(image.url))
        #expect(tag.normalConvention == "directx")
        #expect(tag.verified)
    }

    @Test @MainActor
    func ignoringOneMapKeepsTheMaterialVisibleAndCanBeUndone() async throws {
        let fixture = try Fixture()
        defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        model.selectedDatasetID = try #require(model.snapshot?.datasets.first?.id)
        model.settings.training.imageSize = 256
        let depth = try #require(model.snapshot?.images.first { $0.role == .depth })
        model.review(image: depth, category: "Bricks", role: .depth, normalConvention: "opengl", verified: true, note: "", ignored: true)
        try await finishLoading(model)
        #expect(model.snapshot?.images.first { $0.id == depth.id }?.ignored == true)
        #expect(model.snapshot?.images.first { $0.role == .diffuse }?.ignored == false)
        #expect(model.visibleMaterialFolders.count == 1)
        #expect(model.visibleImages.count == 2)
        #expect(model.eligiblePairCount == 0)
        model.review(image: depth, category: "Bricks", role: .depth, normalConvention: "opengl", verified: true, note: "", ignored: false)
        try await finishLoading(model)
        #expect(model.eligiblePairCount == 1)
    }

    @Test @MainActor
    func fileFiltersKeepSelectionWithinCurrentFilesAndFindUnknownTypes() async throws {
        let fixture = try Fixture(); defer { fixture.remove() }
        let model = FactoryModel(rememberSourceFolder: false)
        try await load(model, fixture.source)
        let depth = try #require(model.snapshot?.images.first { $0.role == .depth })
        model.review(image: depth, category: "Bricks", role: .unknown, normalConvention: "opengl", verified: true, note: "")
        try await finishLoading(model)
        model.fileFilter = .needsReview; model.selectVisibleImageIfNeeded()
        #expect(model.visibleImages.map(\.id) == [depth.id])
        #expect(model.selectedImageID == depth.id)
        model.review(image: depth, category: "Bricks", role: .unknown, normalConvention: "opengl", verified: true, note: "", ignored: true)
        try await finishLoading(model)
        #expect(model.visibleImages.isEmpty); #expect(model.selectedImageID == nil)
        model.fileFilter = .ignored; model.selectVisibleImageIfNeeded()
        #expect(model.visibleImages.map(\.id) == [depth.id])
        #expect(model.selectedImageID == depth.id)
        model.fileFilter = .all; model.imageSearch = "no such file"; model.selectVisibleImageIfNeeded()
        #expect(model.selectedImageID == nil)
    }

    @MainActor private func load(_ model: FactoryModel, _ url: URL) async throws {
        model.openFolder(url)
        try await finishLoading(model)
    }

    @MainActor private func finishLoading(_ model: FactoryModel) async throws {
        for _ in 0..<100 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        _ = try #require(model.snapshot)
        #expect(!model.busy)
    }

    @MainActor private func render(model: FactoryModel, size: NSSize, name: String) async throws {
        _ = NSApplication.shared
        let view = NSHostingView(rootView: LoomRoomView(model: model))
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.frame = NSRect(origin: .zero, size: size)
        window.orderFrontRegardless()
        try await Task.sleep(for: .milliseconds(200))
        window.layoutIfNeeded()
        view.layoutSubtreeIfNeeded()
        #expect(view.frame.width == size.width)
        #expect(view.frame.height == size.height)
        guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
            Issue.record("The native Loom Room view could not render")
            window.close()
            return
        }
        view.cacheDisplay(in: view.bounds, to: bitmap)
        let png = try #require(bitmap.representation(using: .png, properties: [:]))
        #expect(png.count > 1000)
        if let destination = ProcessInfo.processInfo.environment["LOOM_FACTORY_UI_RENDER_OUTPUT"] {
            let directory = URL(fileURLWithPath: destination, isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try png.write(to: directory.appendingPathComponent(name))
        }
        window.close()
    }

    private struct HostedControl {
        let isEnabled: Bool
        let press: () -> Bool
    }

    @MainActor private func host<V: View>(_ rootView: V, size: NSSize) async throws -> (window: NSWindow, view: NSHostingView<V>) {
        _ = NSApplication.shared
        let view = NSHostingView(rootView: rootView)
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.frame = NSRect(origin: .zero, size: size)
        window.orderFrontRegardless()
        try await Task.sleep(for: .milliseconds(200))
        window.layoutIfNeeded()
        view.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
        if let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
            view.cacheDisplay(in: view.bounds, to: bitmap)
        }
        try await Task.sleep(for: .milliseconds(50))
        return (window, view)
    }

    @MainActor private func findControl(in root: NSView, identifier: String) -> HostedControl? {
        if let control = findNSControl(in: root, identifier: identifier) {
            return HostedControl(isEnabled: control.isEnabled, press: {
                control.performClick(nil)
                return true
            })
        }
        var visited = Set<ObjectIdentifier>()
        if let element = findAccessibilityElement(in: root, identifier: identifier, visited: &visited) {
            let enabled = accessibilityBool(element, #selector(NSAccessibilityProtocol.isAccessibilityEnabled)) ?? false
            return HostedControl(isEnabled: enabled, press: {
                accessibilityBool(element, #selector(NSAccessibilityProtocol.accessibilityPerformPress)) ?? false
            })
        }
        return nil
    }

    @MainActor private func accessibilityObject(_ node: AnyObject, _ selector: Selector) -> AnyObject? {
        guard let object = node as? NSObject, object.responds(to: selector) else { return nil }
        let imp = object.method(for: selector)
        typealias Getter = @convention(c) (AnyObject, Selector) -> Unmanaged<AnyObject>?
        return unsafeBitCast(imp, to: Getter.self)(object, selector)?.takeUnretainedValue()
    }

    @MainActor private func accessibilityBool(_ node: AnyObject, _ selector: Selector) -> Bool? {
        guard let object = node as? NSObject, object.responds(to: selector) else { return nil }
        let imp = object.method(for: selector)
        typealias Getter = @convention(c) (AnyObject, Selector) -> ObjCBool
        return unsafeBitCast(imp, to: Getter.self)(object, selector).boolValue
    }

    @MainActor private func findNSControl(in view: NSView, identifier: String) -> NSControl? {
        if view.accessibilityIdentifier() == identifier {
            if let control = view as? NSControl { return control }
            if let nested = firstNSControl(in: view) { return nested }
        }
        for subview in view.subviews {
            if let found = findNSControl(in: subview, identifier: identifier) { return found }
        }
        return nil
    }

    @MainActor private func firstNSControl(in view: NSView) -> NSControl? {
        if let control = view as? NSControl { return control }
        for subview in view.subviews {
            if let found = firstNSControl(in: subview) { return found }
        }
        return nil
    }

    @MainActor private func findAccessibilityElement(in node: AnyObject, identifier: String,
                                                   visited: inout Set<ObjectIdentifier>) -> AnyObject? {
        let id = ObjectIdentifier(node)
        guard visited.insert(id).inserted else { return nil }
        if let axID = accessibilityObject(node, #selector(NSAccessibilityProtocol.accessibilityIdentifier)) as? String,
           axID == identifier {
            return node
        }
        var children: [Any] = []
        if let listed = accessibilityObject(node, #selector(NSAccessibilityProtocol.accessibilityChildren)) as? [Any] {
            children.append(contentsOf: listed)
        }
        if let view = node as? NSView {
            children.append(contentsOf: view.subviews)
        }
        for child in children {
            let object = child as AnyObject
            if let found = findAccessibilityElement(in: object, identifier: identifier, visited: &visited) {
                return found
            }
        }
        return nil
    }
}

private struct Fixture {
    let root: URL
    let source: URL
    init(grouped: Bool = false, classifier: Bool = false, quadruple: Bool = false) throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("loom-factory-ui-\(UUID().uuidString)", isDirectory: true)
        source = root.appendingPathComponent("Source", isDirectory: true)
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        var maps: [(name: String, role: MapRole, size: Int, category: String, pairingKey: String)] = []
        if grouped {
            for folder in ["bark_brown_01", "bark_brown_02", "bark_willow"] {
                for (tier, size) in (classifier ? [("1k", 1024)] : [("1k", 256), ("2k", 512)]) {
                    var entries: [(String, MapRole)] = [("diff", .diffuse), ("disp", .depth), ("bump", .bump)]
                    if quadruple {
                        entries += [("nor_gl", .normal), ("rough", .roughness)]
                    }
                    for (name, role) in entries {
                        maps.append(("\(folder)/\(folder)_\(name)_\(tier).png", role, size, "Bark", "\(folder)/\(tier)"))
                    }
                }
            }
        } else {
            maps = [("brick_diff.png", .diffuse, 256, "Bricks", "brick"), ("brick_disp.png", .depth, 256, "Bricks", "brick")]
        }
        for (name, role, size, category, pairingKey) in maps {
            let url = source.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            var pixels = [UInt8](repeating: 255, count: size * size * 4)
            let tint = name.utf8.reduce(UInt8(0), &+)
            for y in 0..<size {
                for x in 0..<size {
                    let joint = y % 32 < 3 || (x + (y / 32 % 2) * 32) % 64 < 3
                    let offset = (y * size + x) * 4
                    if role == .diffuse {
                        pixels[offset] = joint ? 70 : UInt8(160 + x % 18)
                        pixels[offset + 1] = joint ? 75 : UInt8(85 + y % 10)
                        pixels[offset + 2] = classifier ? tint : (joint ? 80 : 64)
                    } else {
                        let level: UInt8 = joint ? 60 : 185
                        pixels[offset] = level; pixels[offset + 1] = level; pixels[offset + 2] = level
                    }
                }
            }
            let provider = try #require(CGDataProvider(data: Data(pixels) as CFData))
            let image = try #require(CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
            let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(destination, image, nil)
            #expect(CGImageDestinationFinalize(destination))
            try ImageMetadataStore.write(ImageMetadata(pairingKey: pairingKey, role: role, category: category, verified: true), to: url)
        }
    }
    func remove() { try? FileManager.default.removeItem(at: root) }
}
