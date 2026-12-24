import AppKit
import Foundation
import LoomCore
import LoomNative
import Observation
import UniformTypeIdentifiers

enum FactoryTrainingStartMode: String, CaseIterable, Identifiable {
    case fresh, exportedModel, checkpoint
    var id: String { rawValue }
    var displayName: String {
        switch self {
        case .fresh: "Start a fresh model"
        case .exportedModel: "Continue exported model weights"
        case .checkpoint: "Continue saved checkpoint"
        }
    }
}

@MainActor @Observable
final class FactoryModel {
    private(set) var snapshot: ProjectSnapshot?
    var settings = ProjectSettings()
    var generatorSettings: DiffuseGeneratorSettings {
        get { settings.diffuseGenerator }
        set { settings.diffuseGenerator = newValue }
    }
    var generatorCategory = "" {
        didSet {
            if generatorCategory != oldValue {
                selectedGeneratorContinueID = ""
                generatorWeightSource = nil
                generatorCheckpointID = nil
                restoreSelectedGeneratorSettings()
            }
        }
    }
    var generatorRunID = "" {
        didSet {
            if generatorRunID != oldValue {
                generatorWeightSource = nil
                generatorCheckpointID = nil
            }
        }
    }
    var generatorWeightSource: TrainingWeightSource? = nil {
        didSet {
            if generatorWeightSource != oldValue {
                generatorCheckpointID = nil
            }
        }
    }
    var generatorCheckpointID: String? = nil
    var generatorStartMode: FactoryTrainingStartMode = .fresh
    var selectedGeneratorContinueID = "" {
        didSet {
            if selectedGeneratorContinueID != oldValue { restoreSelectedGeneratorSettings() }
        }
    }
    var generatorRunLabel = ""
    private(set) var generatorVersions = [DiffuseGeneratorVersion]()
    private(set) var generatorRuns = [DiffuseGeneratorRun]()
    private(set) var generatedDiffuse: URL?
    private(set) var generatedMaterialResult: DiffuseGenerationResult?
    @ObservationIgnored private var cachedGeneratorPlan: (revision: Int, datasetID: String, settings: DiffuseGeneratorSettings, plan: DiffuseGeneratorPlan)?
    var missingMapsSettings: MissingMapsSettings {
        get { settings.missingMaps }
        set { settings.missingMaps = newValue }
    }
    var missingMapsCategory = "" {
        didSet {
            if missingMapsCategory != oldValue {
                selectedMissingMapsContinueID = ""
                missingMapsWeightSource = nil
                missingMapsCheckpointID = nil
                restoreSelectedMissingMapsSettings()
            }
        }
    }
    var missingMapsRunID = "" {
        didSet {
            if missingMapsRunID != oldValue {
                missingMapsWeightSource = nil
                missingMapsCheckpointID = nil
            }
        }
    }
    var missingMapsWeightSource: TrainingWeightSource? = nil {
        didSet {
            if missingMapsWeightSource != oldValue {
                missingMapsCheckpointID = nil
            }
        }
    }
    var missingMapsCheckpointID: String? = nil
    var missingMapsStartMode: FactoryTrainingStartMode = .fresh
    var selectedMissingMapsContinueID = "" {
        didSet {
            if selectedMissingMapsContinueID != oldValue { restoreSelectedMissingMapsSettings() }
        }
    }
    var missingMapsRunLabel = ""
    private(set) var missingMapsVersions = [MissingMapsVersion]()
    private(set) var missingMapsRuns = [MissingMapsRun]()
    private(set) var missingMapsResult: MissingMapsResult?
    @ObservationIgnored private var cachedMissingMapsPlan: (revision: Int, datasetID: String, settings: MissingMapsSettings, plan: MissingMapsPlan)?
    var materialDatasetID = ""
    var coverageEntryID: String?
    var coverageCandidateRunID: String?
    var selectedDatasetID = "" {
        didSet {
            if selectedDatasetID != oldValue {
                selectedTrainingVersionID = ""; invalidateComparisonSelection()
                restoreSelectedTrainingSettings()
            }
        }
    }
    var selectedImageID: String?
    var selectedMaterialBrowserRowID: String?
    var selectedMap: MapRole = .depth {
        didSet {
            if selectedMap != oldValue {
                selectedTrainingVersionID = ""; invalidateComparisonSelection()
                restoreSelectedTrainingSettings()
            }
        }
    }
    var trainingStartMode: FactoryTrainingStartMode = .checkpoint
    var trainingScalarLossOverride: NativeScalarLoss?
    var selectedTrainingVersionID = "" {
        didSet {
            if selectedTrainingVersionID != oldValue { restoreSelectedTrainingSettings() }
        }
    }
    var runLabel = ""
    var comparisonFirstVersionID = "" {
        didSet { if comparisonFirstVersionID != oldValue { invalidateComparisonSelection() } }
    }
    var comparisonSecondVersionID = "" {
        didSet { if comparisonSecondVersionID != oldValue { invalidateComparisonSelection() } }
    }
    var comparisonPairID = "" {
        didSet { if comparisonPairID != oldValue { comparisonResult = nil } }
    }
    private(set) var comparisonPairs: [ModelComparisonPair] = []
    private(set) var comparisonResult: ModelComparisonResult?
    private(set) var comparisonIssue: String?
    private(set) var loadingComparisonPairs = false
    private var comparisonContext: (datasetID: String, map: MapRole)?
    private var preferredComparisonInput: URL?
    var selectedTestVersionID = "" {
        didSet {
            if selectedTestVersionID != oldValue {
                modelTestResult = nil; previousTestResult = nil; checkpointProgression = nil; testWeightSource = nil; testCheckpointID = nil
                refreshTestOriginalMap()
            }
        }
    }
    var testWeightSource: TrainingWeightSource? {
        didSet { if testWeightSource != oldValue { preserveTestResultForComparison(); modelTestResult = nil; testCheckpointID = nil } }
    }
    var testBoundaryHandling: ModelTestBoundaryHandling = .context {
        didSet {
            if testBoundaryHandling != oldValue { preserveTestResultForComparison(); modelTestResult = nil }
        }
    }
    private var modelTestDatasetID: String?
    private var modelTestMap: MapRole?
    private(set) var testCheckpointID: String?
    private(set) var testInputURL: URL?
    private(set) var modelTestResult: ModelTestResult?
    private(set) var previousTestResult: ModelTestResult?
    private(set) var checkpointProgression: CheckpointProgression?
    private(set) var blenderTestMaps: [BlenderTestMap] = []
    private(set) var lastBlenderExportURL: URL?
    private(set) var lastSyntheticPhotoDirectory: URL?
    private(set) var lastPhotoEnhancerDirectory: URL?
    private(set) var photoDatasetSummary = "Choose or import a photo-pair dataset."
    private(set) var testOriginalMap = ModelTestOriginalMap.resolve(inputURL: nil, map: nil, images: [])
    var imageSearch = ""
    var fileFilter: MaterialBrowserFilter = .all
    var workspaceSection: LoomWorkspaceSection = .materials
    private(set) var primaryBusy = false
    var isTesting: Bool { testOperation != nil }
    var isSavingReview: Bool { reviewOperation != nil }
    var busy: Bool { primaryBusy || isTesting || isSavingReview }
    var testControlsLocked: Bool { isTesting || (primaryBusy && !isTraining) }
    var reviewLocked: Bool { isSavingReview || (primaryBusy && !isTraining) }
    private(set) var testStatus = ""
    private(set) var isStoppingTest = false
    private(set) var testProgress: Double?
    private(set) var activityTitle = ""
    private(set) var progress: Double?
    private(set) var events: [TrainingEvent] = []
    private(set) var latestTrainingMeasurements: TrainingEvent?
    var measurementEvents: [TrainingEvent] { latestTrainingMeasurements.map { [$0] } ?? [] }
    private(set) var trainingProgress: TrainingProgress?
    private(set) var isTraining = false
    private(set) var canAuditActiveRun = false
    private(set) var datasetAuditActive = false
    var datasetAuditArmedForNextRun = false
    private(set) var lastDatasetAuditDirectory: URL?
    private(set) var datasetAuditStatus: String?
    private(set) var checkpointRequestPending = false
    private(set) var checkpointStatus: String?
    private(set) var lastCheckpointDirectory: URL?
    private(set) var exportedPackage: URL?
    private(set) var publishedURL: URL?
    private(set) var publishedReviews: [PublishedCheckpointReview] = []
    private(set) var publishedReviewStatus: String?
    var hubRepository: String {
        let value = settings.huggingFaceRepository.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? NativeHubPublisher.officialRepository : value
    }
    private(set) var sourceIssue: String?
    var errorMessage: String?

    @ObservationIgnored private var project: LoomProject?
    @ObservationIgnored private var operation: Task<Void, Never>?
    @ObservationIgnored private var completedMapRunID: String?
    @ObservationIgnored private var testSerial: UInt64 = 0
    private var testOperation: Task<Void, Never>?
    private var reviewOperation: Task<Void, Never>?
    @ObservationIgnored private var saveOperation: Task<Void, Never>?
    @ObservationIgnored private var checkpointOperation: Task<Bool, Never>?
    @ObservationIgnored private var trainingRefreshOperation: Task<Void, Never>?
    @ObservationIgnored private var originalMapOperation: Task<Void, Never>?
    @ObservationIgnored private var checkpointWillStop = false
    @ObservationIgnored private var generation = UUID()
    @ObservationIgnored private var polling = false
    @ObservationIgnored private var trainingActionActive = false
    @ObservationIgnored private var trainingRefreshSerial: UInt64 = 0
    @ObservationIgnored private var loadedComparisonKey = ""
    @ObservationIgnored private var packageNeedsExport = false
    @ObservationIgnored private var comparisonImageRevisions: [String: String] = [:]
    private(set) var previewRevisions: [String: String] = [:]
    @ObservationIgnored private var browserIndex: FactoryBrowserIndex?
    @ObservationIgnored private var browserProjection: FactoryBrowserProjection?
    @ObservationIgnored private var cachedClassifierPlan: (revision: Int, settings: ClassifierSettings, plan: ClassifierDataPlan)?
    @ObservationIgnored private var cachedTrainingPlan: FactoryTrainingPlanCache?
    @ObservationIgnored private var presentationRevision = 0
    @ObservationIgnored private var progressDeliverySerial: UInt64 = 0
    @ObservationIgnored private var adoptionSerial: UInt64 = 0
    @ObservationIgnored private let rememberSourceFolder: Bool

    var sourceFolder: URL? { project?.sourceFolder }

    var selectedDataset: DatasetCategory? {
        snapshot?.datasets.first { $0.id == selectedDatasetID }
    }
    var selectedCategoryIsClosed: Bool {
        snapshot?.closedCategories.contains { $0.id == selectedDatasetID } == true
    }

    var matchingImages: [SourceImage] {
        currentBrowserProjection()?.matching ?? []
    }

    var visibleImages: [SourceImage] { currentBrowserProjection()?.visible ?? [] }

    var materialFolders: [SourceMaterialFolder] {
        guard snapshot != nil else { return [] }
        return browserIndex?.folders ?? []
    }
    var materialBrowserIndex: MaterialBrowserIndex {
        guard snapshot != nil else { return .init() }
        return browserIndex?.materialBrowserIndex ?? .init()
    }

    var visibleMaterialFolders: [SourceMaterialFolder] {
        currentBrowserProjection()?.folders ?? []
    }

    var selectedImage: SourceImage? {
        guard snapshot != nil else { return nil }
        return selectedImageID.flatMap { browserIndex?.imagesByID[$0] }
    }

    func imagePreviewRevision(_ image: SourceImage) -> String {
        image.previewRevision + "|" + (previewRevisions[image.id] ?? "")
    }

    private func currentBrowserProjection() -> FactoryBrowserProjection? {
        guard let snapshot, let browserIndex else { return nil }
        if let value = browserProjection, value.revision == presentationRevision,
           value.datasetID == materialDatasetID, value.search == imageSearch, value.filter == fileFilter { return value }
        let category = snapshot.datasets.first { $0.id == materialDatasetID }
        let matching = browserIndex.matching(datasetID: materialDatasetID, datasetName: category?.name, search: imageSearch)
        let visible = matching.filter(fileFilter.includes)
        let folders = materialDatasetID.isEmpty && imageSearch.isEmpty && fileFilter == .all ? browserIndex.folders :
            SourceMaterialFolder.group(images: visible, sourceFolder: snapshot.sourceURL)
        let value = FactoryBrowserProjection(revision: presentationRevision, datasetID: materialDatasetID,
            search: imageSearch, filter: fileFilter, matching: matching, visible: visible, folders: folders)
        browserProjection = value
        return value
    }

    var modelCoverage: [ModelCoverageEntry] { snapshot?.modelCoverage ?? [] }
    var classifier: ModelArtifact? {
        if let entry = modelCoverage.first(where: { $0.slot.product == .classifier }) {
            return entry.candidates.first { $0.id == entry.effectiveRunID && $0.isAvailable }?.artifact
        }
        return snapshot?.artifacts.first { $0.kind == "classifier" }
    }
    var requiredModelCount: Int { modelCoverage.filter(\.isRequired).count }
    var availableRequiredModelCount: Int { modelCoverage.filter { $0.isRequired && $0.availableCount > 0 }.count }
    var approvedAssignmentCount: Int { modelCoverage.filter { $0.isRequired && $0.status == .approved }.count }
    var hasIncompleteCoverage: Bool {
        modelCoverage.contains { entry in
            entry.isRequired && entry.candidates.first(where: { $0.id == entry.effectiveRunID })?.isAvailable != true
        }
    }
    var selectedArtifacts: [ModelArtifact] {
        snapshot?.artifacts.filter { $0.kind == "map" && $0.datasetID == selectedDatasetID } ?? []
    }
    var selectedModelVersions: [ModelVersion] {
        snapshot?.modelVersions.filter { $0.datasetID == selectedDatasetID && $0.map == selectedMap } ?? []
    }
    var hasTrainingRuns: Bool { snapshot?.modelVersions.isEmpty == false }
    var trainingRunCount: Int { snapshot?.modelVersions.count ?? 0 }
    var exportedModelVersions: [ModelVersion] {
        selectedModelVersions.filter { $0.artifact?.weightsPath != nil }
    }
    var activeMapVersions: [ModelVersion] { snapshot?.modelVersions.filter { $0.isActive && $0.artifact != nil } ?? [] }
    var diffusePackageSelections: [DiffusePackageSelection] { snapshot?.diffusePackageSelections ?? [] }
    func completedDiffuseVersions(datasetID: String) -> [DiffuseGeneratorVersion] {
        generatorVersions.filter { $0.datasetID == datasetID && $0.run != nil }
    }
    func diffusePackageSelection(datasetID: String, runID: String) -> DiffusePackageSelection? {
        diffusePackageSelections.first { $0.datasetID == datasetID && $0.runID == runID }
    }
    struct SelectedDiffuseGroup: Identifiable {
        let datasetID: String
        let name: String
        let selections: [DiffusePackageSelection]
        var id: String { datasetID }
    }
    var selectedDiffuseDatasetGroups: [SelectedDiffuseGroup] {
        let datasets = snapshot?.datasets ?? []
        let grouped = Dictionary(grouping: diffusePackageSelections, by: \.datasetID)
        return grouped.keys.compactMap { datasetID -> SelectedDiffuseGroup? in
            guard let items = grouped[datasetID], !items.isEmpty else { return nil }
            let name = datasets.first { $0.id == datasetID }?.name
                ?? generatorVersions.first { $0.datasetID == datasetID }?.category
                ?? datasetID
            return SelectedDiffuseGroup(
                datasetID: datasetID,
                name: name,
                selections: items.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
            )
        }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
    var continuableModelVersions: [ModelVersion] {
        effectiveStartMode == .exportedModel ? exportedModelVersions : selectedModelVersions.filter { $0.checkpoint != nil }
    }
    var effectiveStartMode: FactoryTrainingStartMode {
        settings.training.continueLatestWeights == true ? trainingStartMode : .fresh
    }
    var selectedTrainingVersion: ModelVersion? {
        let versions = continuableModelVersions
        if !selectedTrainingVersionID.isEmpty { return versions.first { $0.id == selectedTrainingVersionID } }
        if effectiveStartMode == .exportedModel, let active = versions.first(where: \.isActive) { return active }
        return versions.first
    }
    var continuingTraining: Bool { effectiveStartMode != .fresh }
    var trainingStart: TrainingStart? {
        guard continuingTraining else { return .fresh }
        guard let version = selectedTrainingVersion else {
            if effectiveStartMode == .checkpoint, selectedTrainingVersionID.isEmpty, let checkpoint = selectedCheckpoint {
                return .checkpoint(runID: checkpoint.directory.lastPathComponent)
            }
            return nil
        }
        return effectiveStartMode == .exportedModel ? .model(runID: version.id) : .checkpoint(runID: version.id)
    }
    var firstComparisonVersion: ModelVersion? {
        if !comparisonFirstVersionID.isEmpty { return comparisonVersions.first { $0.id == comparisonFirstVersionID } }
        return comparisonVersions.first(where: \.isActive) ?? comparisonVersions.first
    }
    var secondComparisonVersion: ModelVersion? {
        let remaining = comparisonVersions.filter { $0.id != firstComparisonVersion?.id }
        if !comparisonSecondVersionID.isEmpty { return remaining.first { $0.id == comparisonSecondVersionID } }
        return remaining.first
    }
    var comparisonDatasetID: String { comparisonContext?.datasetID ?? selectedDatasetID }
    var comparisonMap: MapRole { comparisonContext?.map ?? selectedMap }
    var comparisonVersions: [ModelVersion] {
        snapshot?.modelVersions.filter { $0.datasetID == comparisonDatasetID && $0.map == comparisonMap &&
            $0.artifact?.weightsPath != nil } ?? []
    }
    var comparisonSelectionKey: String {
        var membership = Hasher()
        let category = snapshot?.datasets.first { $0.id == comparisonDatasetID }?.name
        for image in snapshot?.images ?? [] where image.category == category {
            membership.combine(image.id); membership.combine(image.url); membership.combine(image.role)
            membership.combine(image.pairingKey); membership.combine(image.ignored)
            membership.combine(image.width); membership.combine(image.height)
            membership.combine(comparisonImageRevisions[image.id])
        }
        return [comparisonDatasetID, comparisonMap.rawValue, firstComparisonVersion?.id ?? "", secondComparisonVersion?.id ?? "",
                String(membership.finalize())].joined(separator: "|")
    }
    var selectedComparisonPair: ModelComparisonPair? {
        comparisonPairs.first { $0.id == comparisonPairID } ?? comparisonPairs.first
    }
    var canCompareModels: Bool {
        !testControlsLocked && !loadingComparisonPairs && loadedComparisonKey == comparisonSelectionKey &&
        firstComparisonVersion?.artifact != nil && secondComparisonVersion?.artifact != nil && selectedComparisonPair != nil
    }
    var testDatasetID: String { modelTestDatasetID ?? "" }
    var testMap: MapRole { modelTestMap ?? .depth }
    var testableModelVersions: [ModelVersion] {
        snapshot?.modelVersions.filter { $0.datasetID == testDatasetID && $0.map == testMap &&
            ($0.artifact != nil || !$0.checkpointVersions.isEmpty) } ?? []
    }
    var selectedTestVersion: ModelVersion? {
        if !selectedTestVersionID.isEmpty { return testableModelVersions.first { $0.id == selectedTestVersionID } }
        return testableModelVersions.first(where: \.isActive) ?? testableModelVersions.first
    }
    var testCheckpointVersions: [TrainingCheckpoint] { selectedTestVersion?.checkpointVersions ?? [] }
    var selectedTestCheckpoint: TrainingCheckpoint? {
        if let testCheckpointID { return testCheckpointVersions.first { $0.revisionID == testCheckpointID } }
        return selectedTestVersion?.checkpoint ?? testCheckpointVersions.first
    }
    var availableTestWeightSources: [TrainingWeightSource] {
        guard let version = selectedTestVersion else { return [] }
        return (version.artifact == nil ? [] : [.model]) + (version.checkpointVersions.isEmpty ? [] : [.checkpoint])
    }
    var effectiveTestWeightSource: TrainingWeightSource? {
        testWeightSource ?? availableTestWeightSources.first
    }
    var testDiffuseImages: [SourceImage] {
        guard let category = snapshot?.datasets.first(where: { $0.id == testDatasetID })?.name else { return [] }
        return snapshot?.images.filter { $0.role == .diffuse && $0.category == category && !$0.ignored } ?? []
    }
    var modelTestIssue: String? {
        if !selectedTestVersionID.isEmpty, selectedTestVersion == nil {
            return "The selected run is no longer available. Choose another saved run."
        }
        guard selectedTestVersion != nil else { return "Train a model or open a source folder with a saved model or checkpoint." }
        if let source = effectiveTestWeightSource, !availableTestWeightSources.contains(source) {
            return "These saved weights are no longer available. Choose exported model weights or a checkpoint from this run."
        }
        if effectiveTestWeightSource == .checkpoint, selectedTestCheckpoint == nil {
            return "The selected checkpoint is no longer available. Choose another saved checkpoint."
        }
        guard testInputURL != nil else { return "Choose a diffuse image to see the model's output." }
        return nil
    }
    var canTestModel: Bool { project != nil && !testControlsLocked && modelTestIssue == nil && effectiveTestWeightSource != nil }
    var canTestAllCheckpoints: Bool { project != nil && !testControlsLocked && testInputURL != nil && !testCheckpointVersions.isEmpty }
    var eligiblePairCount: Int {
        trainingPlan?.totalPairCount ?? 0
    }
    var selectedDatasetSourceCounts: (folders: Int, images: Int) {
        guard let dataset = selectedDataset else { return (0, 0) }
        let images = snapshot?.images.filter { $0.category == dataset.name && !$0.excludedTrainers.contains(.pbr) } ?? []
        return (Set(images.map { $0.url.deletingLastPathComponent().standardizedFileURL }).count, images.count)
    }
    var selectedCheckpoint: TrainingCheckpoint? {
        guard effectiveStartMode != .exportedModel else { return nil }
        if !selectedTrainingVersionID.isEmpty { return selectedTrainingVersion?.checkpoint }
        if let checkpoint = selectedTrainingVersion?.checkpoint { return checkpoint }
        return snapshot?.checkpoints.first { $0.datasetID == selectedDatasetID && $0.map == selectedMap }
    }
    var effectiveTrainingSettings: TrainingSettings {
        var value = settings.training
        value.cropRefresh = .perEpoch
        value.rotateCrops = false
        if continuingTraining {
            if effectiveStartMode == .exportedModel, let saved = selectedTrainingVersion?.settings {
                value.modelArchitecture = saved.modelArchitecture
                value.modelWidth = saved.modelWidth; value.modelBlocks = saved.modelBlocks
                value.scalarLoss = saved.scalarLoss
            } else if effectiveStartMode == .checkpoint, let checkpoint = selectedCheckpoint {
                value.modelArchitecture = checkpoint.modelArchitecture
                value.modelWidth = checkpoint.modelWidth; value.modelBlocks = checkpoint.modelBlocks
                value.scalarLoss = checkpoint.scalarLoss
            }
        }
        let defaultObjective = (TrainingNetwork(rawValue: value.modelArchitecture) ?? .residual).defaultObjective(for: selectedMap)
        if value.isCompactArchitecture {
            if let trainingScalarLossOverride, trainingScalarLossOverride.isCompactObjective {
                value.scalarLoss = trainingScalarLossOverride
            } else if !value.scalarLoss.isCompactObjective {
                value.scalarLoss = defaultObjective
            }
        } else if selectedMap != .normal, let trainingScalarLossOverride {
            value.scalarLoss = trainingScalarLossOverride
        } else if value.scalarLoss.isCompactObjective {
            value.scalarLoss = defaultObjective
        }
        return value
    }
    var trainingOptionsIssue: String? {
        if continuingTraining && !selectedTrainingVersionID.isEmpty && selectedTrainingVersion == nil {
            return "The selected saved version is no longer available. Choose another version or replace with a fresh model."
        }
        if effectiveStartMode == .exportedModel, let version = selectedTrainingVersion, version.settings == nil {
            return "This saved model has no readable architecture and training settings. Choose another version or replace with a fresh model."
        }
        if continuingTraining && !canContinueMap { return "Choose saved weights for this dataset and map, or replace with a fresh model." }
        if let issue = effectiveTrainingSettings.validationIssue { return issue }
        if let plan = trainingPlan,
           effectiveTrainingSettings.earlyStoppingPatience > 0, plan.validationPairCount == 0 {
            return "Early stopping needs held-out pairs from another material folder. Disable early stopping or add another tagged material folder."
        }
        if let plan = trainingPlan, plan.eligiblePairCount > 0, plan.epochTrainingVisits == 0 {
            return "At least one training resolution must have 1 or more visits per epoch."
        }
        if let issue = currentTrainingPlan().issue { return issue }
        return nil
    }
    var trainingPlan: TrainingDataPlan? {
        currentTrainingPlan().plan
    }
    private func currentTrainingPlan() -> FactoryTrainingPlanCache {
        let configured = effectiveTrainingSettings
        if let value = cachedTrainingPlan, value.revision == presentationRevision,
           value.datasetID == selectedDatasetID, value.map == selectedMap, value.settings == configured { return value }
        let plan: TrainingDataPlan?, issue: String?
        do { plan = try snapshot?.trainingPlan(datasetID: selectedDatasetID, map: selectedMap, settings: configured); issue = nil }
        catch { plan = nil; issue = error.localizedDescription }
        let value = FactoryTrainingPlanCache(revision: presentationRevision, datasetID: selectedDatasetID,
            map: selectedMap, settings: configured, plan: plan, issue: issue)
        cachedTrainingPlan = value
        return value
    }
    var canContinueMap: Bool {
        if effectiveStartMode == .exportedModel { return selectedTrainingVersion?.artifact?.weightsPath != nil && selectedTrainingVersion?.settings != nil }
        return selectedCheckpoint != nil
    }
    var canTrain: Bool {
        project != nil && selectedDataset != nil && !selectedCategoryIsClosed && trainingOptionsIssue == nil && (trainingPlan?.trainingPairCount ?? 0) > 0 && (trainingPlan?.epochTrainingVisits ?? 0) > 0 && !busy &&
        (!continuingTraining || canContinueMap)
    }

    init(rememberSourceFolder: Bool = true) {
        self.rememberSourceFolder = rememberSourceFolder
    }

    func restoreLastFolder() {
        guard snapshot == nil, !busy else { return }
        let arguments = ProcessInfo.processInfo.arguments
        if let index = arguments.firstIndex(of: "--source-folder"), arguments.indices.contains(index + 1) {
            openFolder(URL(fileURLWithPath: arguments[index + 1], isDirectory: true))
            return
        }
        guard rememberSourceFolder,
              let path = UserDefaults.standard.string(forKey: "recentSourceFolder"),
              FileManager.default.fileExists(atPath: path) else { return }
        openFolder(URL(fileURLWithPath: path, isDirectory: true))
    }

    func chooseSourceFolder() {
        guard !busy else {
            errorMessage = isTraining ? "Save & Stop this training run before opening another source folder." : "Wait for the current action to finish before opening another source folder."
            return
        }
        let panel = NSOpenPanel()
        panel.title = "Choose your source folder"
        panel.prompt = "Open Source Folder"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = sourceFolder
        guard panel.runModal() == .OK, let url = panel.url else { return }
        openFolder(url)
    }

    func openFolder(_ url: URL) {
        guard !busy else {
            errorMessage = isTraining ? "Save & Stop this training run before opening another source folder." : "Wait for the current action to finish before opening another source folder."
            return
        }
        operation?.cancel()
        trainingRefreshOperation?.cancel()
        trainingRefreshOperation = nil
        trainingRefreshSerial &+= 1
        trainingActionActive = false
        originalMapOperation?.cancel()
        saveOperation?.cancel()
        let oldProject = project
        generation = UUID()
        let current = generation
        project = nil
        snapshot = nil
        selectedImageID = nil
        selectedMaterialBrowserRowID = nil
        browserIndex = nil; browserProjection = nil; cachedTrainingPlan = nil; cachedClassifierPlan = nil
        previewRevisions = [:]
        materialDatasetID = ""
        coverageEntryID = nil
        coverageCandidateRunID = nil
        completedMapRunID = nil
        generatorCategory = ""
        generatorRunID = ""
        generatorWeightSource = nil
        generatorCheckpointID = nil
        generatorStartMode = .fresh
        selectedGeneratorContinueID = ""
        generatorRunLabel = ""
        generatorVersions = []
        generatorRuns = []
        generatedDiffuse = nil
        generatedMaterialResult = nil
        cachedGeneratorPlan = nil
        missingMapsCategory = ""
        missingMapsRunID = ""
        missingMapsWeightSource = nil
        missingMapsCheckpointID = nil
        missingMapsStartMode = .fresh
        selectedMissingMapsContinueID = ""
        missingMapsRunLabel = ""
        missingMapsVersions = []
        missingMapsRuns = []
        missingMapsResult = nil
        cachedMissingMapsPlan = nil
        selectedDatasetID = ""
        selectedMap = .depth
        trainingStartMode = .checkpoint
        selectedTrainingVersionID = ""
        runLabel = ""
        comparisonContext = nil
        preferredComparisonInput = nil
        comparisonFirstVersionID = ""
        comparisonSecondVersionID = ""
        comparisonPairID = ""
        comparisonPairs = []
        comparisonResult = nil
        comparisonIssue = nil
        loadingComparisonPairs = false
        loadedComparisonKey = ""
        packageNeedsExport = false
        comparisonImageRevisions = [:]
        resetModelTestSelection()
        testInputURL = nil
        imageSearch = ""
        fileFilter = .all
        workspaceSection = .materials
        settings = ProjectSettings()
        exportedPackage = nil
        publishedURL = nil
        publishedReviews = []
        publishedReviewStatus = nil
        lastSyntheticPhotoDirectory = nil
        lastPhotoEnhancerDirectory = nil
        photoDatasetSummary = "Choose or import a photo-pair dataset."
        events = []
        latestTrainingMeasurements = nil
        trainingProgress = nil
        isTraining = false; canAuditActiveRun = false; datasetAuditActive = false; datasetAuditArmedForNextRun = false; lastDatasetAuditDirectory = nil; datasetAuditStatus = nil; checkpointRequestPending = false; checkpointStatus = nil; lastCheckpointDirectory = nil
        errorMessage = nil
        sourceIssue = nil
        primaryBusy = true
        activityTitle = "Opening source folder"
        progress = nil
        operation = Task {
            if let oldProject { await oldProject.cancelTraining() }
            do {
                let opened = try await Task.detached(priority: .userInitiated) { try LoomProject(sourceFolder: url) }.value
                let value = try await opened.snapshot()
                guard current == generation, !Task.isCancelled else { return }
                project = opened
                await adopt(value, restoreSettings: true)
                if rememberSourceFolder { UserDefaults.standard.set(url.path, forKey: "recentSourceFolder") }
                activityTitle = "Source folder opened"
                primaryBusy = false
            } catch {
                guard current == generation else { return }
                fail(error)
            }
        }
    }

    func refresh() {
        if isTraining { refreshTrainingSnapshot(); return }
        perform("Refreshing images") { project in _ = try await project.snapshot() }
    }

    private func refreshTrainingSnapshot() {
        guard let project, trainingActionActive, !polling else { return }
        let serial = progressDeliverySerial
        let refreshSerial = trainingRefreshSerial
        polling = true
        trainingRefreshOperation = Task {
            defer {
                polling = false
                if refreshSerial == trainingRefreshSerial { trainingRefreshOperation = nil }
            }
            do {
                let value = try await project.snapshot()
                guard !Task.isCancelled, trainingActionActive,
                      serial == progressDeliverySerial, refreshSerial == trainingRefreshSerial else { return }
                await adopt(value, restoreSettings: false)
            } catch {
                guard !Task.isCancelled, trainingActionActive,
                      serial == progressDeliverySerial, refreshSerial == trainingRefreshSerial else { return }
                events.append(.init(type: "warning", message: "Could not refresh the source folder. \(error.localizedDescription)"))
            }
        }
    }

    func pollFolder() async {
        guard let project, !busy, !polling else { return }
        polling = true
        defer { polling = false }
        let current = generation
        do {
            let value = try await project.snapshot()
            guard current == generation, !busy else { return }
            await adopt(value, restoreSettings: false)
        } catch {
            guard current == generation, !busy else { return }
            invalidateSnapshot(error)
        }
    }

    func importImages() {
        guard snapshot != nil, !busy else { return }
        let panel = NSOpenPanel()
        panel.title = "Add images to your source folder"
        panel.prompt = "Import"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image, .folder]
        guard panel.runModal() == .OK else { return }
        let urls = panel.urls
        perform("Importing images") { project in try await project.importImages(urls) }
    }

    func review(image: SourceImage, category: String, role: MapRole, normalConvention: String, verified: Bool, note: String, ignored: Bool = false) {
        let image = browserIndex?.imagesByID[image.id] ?? image
        let normalized = category.trimmingCharacters(in: .whitespacesAndNewlines)
        let formatChanged = role == .normal && normalConvention != (image.normalConvention ?? "opengl")
        if busy || (normalized == (image.category ?? "") && role == image.role && ignored == image.ignored && !formatChanged) {
            setMaterialReviewed(imageIDs: [image.id], verified: verified, note: note)
            return
        }
        perform("Saving image metadata") { project in
            if role != image.role { try await project.setRole(id: image.id, role: role) }
            if ignored != image.ignored { try await project.setIgnored(id: image.id, ignored: ignored) }
            if formatChanged { try await project.setNormalConvention(id: image.id, convention: normalConvention) }
            try await project.updateImage(id: image.id, category: normalized.isEmpty ? nil : normalized, verified: verified, note: note)
        }
    }

    func setMaterialReviewed(imageIDs: [String], verified: Bool, note: String? = nil) {
        saveReview { project in
            try await project.setMaterialReviewed(imageIDs: imageIDs, verified: verified, note: note)
        }
    }

    func setMaterialExcludedTrainers(imageIDs: [String], modelType: TrainingModelType, excluded: Bool) {
        guard let project, !busy else { return }
        reviewOperation = Task {
            defer { reviewOperation = nil }
            do {
                try await project.setMaterialExcludedTrainers(imageIDs: imageIDs, modelType: modelType, excluded: excluded)
                await adopt(try await project.snapshot(), restoreSettings: false)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    func setCategoryExcludedTrainers(datasetID: String, modelType: TrainingModelType, excluded: Bool) {
        guard let project, !busy else { return }
        reviewOperation = Task {
            defer { reviewOperation = nil }
            do {
                try await project.setCategoryExcludedTrainers(datasetID: datasetID, modelType: modelType, excluded: excluded)
                await adopt(try await project.snapshot(), restoreSettings: false)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func saveReview(_ action: @escaping @MainActor (LoomProject) async throws -> Void) {
        guard let project, !reviewLocked else { return }
        reviewOperation = Task {
            defer { reviewOperation = nil }
            do {
                try await action(project)
                await adopt(try await project.snapshot(), restoreSettings: false)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    func selectVisibleImageIfNeeded() {
        let folders = visibleMaterialFolders
        let members = folders.flatMap { $0.resolutions.flatMap(\.images) }
        guard !members.contains(where: { $0.id == selectedImageID }) else { return }
        if let row = MaterialBrowserSelection.row(id: selectedMaterialBrowserRowID, in: folders),
           let replacement = MaterialBrowserSelection.representative(in: row.images) {
            selectedImageID = replacement.id
            return
        }
        selectedImageID = members.first(where: { $0.role == .diffuse && !$0.ignored })?.id ?? members.first?.id
        selectedMaterialBrowserRowID = folders.first(where: { folder in
            folder.resolutions.contains { $0.images.contains { $0.id == selectedImageID } }
        }).map { "material:" + $0.id }
    }

    func pairImages(ids: [String]) {
        perform("Pairing images") { project in try await project.pairImages(ids: ids) }
    }

    func scheduleSettingsSave() {
        guard let project, snapshot != nil, !busy else { return }
        saveOperation?.cancel()
        guard !settings.modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        let value = settings
        let current = generation
        saveOperation = Task {
            do {
                try await Task.sleep(for: .milliseconds(350))
                try Task.checkCancellation()
                try await project.updateSettings(value)
            } catch is CancellationError {} catch {
                guard current == generation else { return }
                errorMessage = error.localizedDescription
            }
        }
    }

    func prepareForTermination() async -> Bool {
        guard !busy else { return false }
        saveOperation?.cancel()
        guard let project, snapshot != nil,
              !settings.modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return true }
        let current = generation
        do {
            try await project.updateSettings(settings)
            return current == generation && !busy
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    func trainMap() {
        guard let dataset = selectedDataset, canTrain else { return }
        workspaceSection = .training
        let value = settings
        let map = selectedMap
        var training = effectiveTrainingSettings
        training.exaggerateFeatures = map == .depth && training.exaggerateFeatures
        let configuredTraining = training
        let start = trainingStart
        let objective = selectedMap == .normal && !training.isCompactArchitecture ? nil : trainingScalarLossOverride
        let label = runLabel
        let armAudit = datasetAuditArmedForNextRun
        datasetAuditArmedForNextRun = false
        let onProgress = progressHandler()
        let current = generation
        perform("Training \(dataset.name) · \(map.displayName)", clearEvents: true, training: true, canAudit: true,
                onSavedStop: { [weak self] runID in self?.completedMapRunID = runID }) { [weak self] project in
            self?.datasetAuditActive = armAudit
            try await project.updateSettings(value)
            let artifact = try await project.trainMap(datasetID: dataset.id, map: map, settings: configuredTraining,
                start: start, runLabel: label, scalarLossOverride: objective, auditOnStart: armAudit, progress: onProgress)
            guard let self, self.generation == current else { return }
            self.completedMapRunID = artifact.directory.lastPathComponent
            self.invalidateExportedPackage()
        }
    }

    func prepareTrainingSources() {
        guard let dataset = selectedDataset else { return }
        let training = effectiveTrainingSettings, map = selectedMap
        let value = settings
        let onProgress = progressHandler()
        perform("Preparing source resolutions", clearEvents: true) { project in
            try await project.updateSettings(value)
            _ = try await project.prepareTrainingSources(datasetID: dataset.id, map: map, settings: training, progress: onProgress)
        }
    }

    func setTrainingStartMode(_ mode: FactoryTrainingStartMode) {
        trainingScalarLossOverride = nil
        if mode == .fresh {
            settings.training.useFullResolutionForFreshRun(map: selectedMap)
            settings.training.seed = -1
        }
        trainingStartMode = mode == .fresh ? .checkpoint : mode
        settings.training.continueLatestWeights = mode != .fresh
        selectedTrainingVersionID = ""
        if mode != .fresh { restoreSelectedTrainingSettings() }
    }

    func continueModelVersion(_ version: ModelVersion, source: FactoryTrainingStartMode) {
        selectedDatasetID = version.datasetID
        selectedMap = version.map
        setTrainingStartMode(source)
        selectedTrainingVersionID = version.id
        restoreSelectedTrainingSettings()
        runLabel = version.label
    }

    func restoreSelectedTrainingSettings() {
        trainingScalarLossOverride = nil
        guard continuingTraining, let saved = selectedTrainingVersion?.savedSettings else { return }
        var restored = saved
        // Auto-fill the resolved seed from the first run so continued training resumes with it unless overridden.
        restored.continueLatestWeights = true
        settings.training = restored
    }

    func updateModelVersionMetadata(_ version: ModelVersion, name: String, notes: String) {
        saveReview { project in
            try await project.updateModelVersionMetadata(runID: version.id, name: name, notes: notes)
        }
    }

    func useModelVersionForExport(_ version: ModelVersion) {
        guard version.artifact != nil else { return }
        let current = generation
        perform("Selecting model for export") { [weak self] project in
            try await project.selectModelVersion(runID: version.id, datasetID: version.datasetID, map: version.map)
            guard let self, self.generation == current else { return }
            self.invalidateExportedPackage()
        }
    }

    func createCompactV21Copy() {
        guard let version = selectedTestVersion,
              version.settings?.modelArchitecture == TrainingNetwork.compactNAFV2.rawValue,
              let source = effectiveTestWeightSource else { return }
        let checkpoint = source == .checkpoint ? testCheckpointID : nil
        let current = generation
        perform("Creating Compact NAF v2.1 copy") { [weak self] project in
            let artifact = try await project.createCompactV21Copy(runID: version.id, datasetID: version.datasetID,
                map: version.map, source: source, checkpointID: checkpoint)
            guard let self, self.generation == current else { return }
            self.completedMapRunID = artifact.id
        }
    }

    func useCheckpointAsModel(_ version: ModelVersion, checkpointID: String? = nil) {
        guard !version.checkpointVersions.isEmpty else { return }
        let current = generation
        perform("Exporting selected checkpoint") { [weak self] project in
            _ = try await project.selectCheckpointModelVersion(runID: version.id, datasetID: version.datasetID, map: version.map,
                checkpointID: checkpointID)
            guard let self, self.generation == current else { return }
            self.invalidateExportedPackage()
        }
    }

    func useCoverageModel(artifact: ModelArtifact) {
        let current = generation
        perform("Choosing model to use") { [weak self] project in
            let runID = artifact.directory.lastPathComponent
            if artifact.kind == "classifier" {
                try await project.selectClassifierVersion(runID: runID)
            } else if let datasetID = artifact.datasetID, let map = artifact.map {
                try await project.selectModelVersion(runID: runID, datasetID: datasetID, map: map)
            } else { throw LoomError("Choose a model belonging to this group and product.") }
            guard let self, self.generation == current else { return }
            self.invalidateExportedPackage()
        }
    }

    func setModelApproval(runID: String, approved: Bool) {
        let current = generation
        perform(approved ? "Approving model" : "Removing model approval") { [weak self] project in
            let cleanup = try await project.setModelApproval(runID: runID, approved: approved)
            guard let self, self.generation == current else { return }
            if cleanup.fileCount > 0 { self.events.append(.init(type: "summary", message: cleanup.message)) }
            self.invalidateExportedPackage()
        }
    }

    func approveAndUseCoverageModel(artifact: ModelArtifact) {
        let current = generation
        perform("Approving model for use") { [weak self] project in
            let runID = artifact.directory.lastPathComponent
            if artifact.kind == "classifier" {
                try await project.selectClassifierVersion(runID: runID)
            } else if let datasetID = artifact.datasetID, let map = artifact.map {
                try await project.selectModelVersion(runID: runID, datasetID: datasetID, map: map)
            } else { throw LoomError("Choose a model belonging to this group and product.") }
            let cleanup = try await project.setModelApproval(runID: runID, approved: true)
            guard let self, self.generation == current else { return }
            if cleanup.fileCount > 0 { self.events.append(.init(type: "summary", message: cleanup.message)) }
            self.invalidateExportedPackage()
        }
    }

    func setModelRequirement(slot: ModelSlot, required: Bool) {
        let current = generation
        perform("Updating model requirements") { [weak self] project in
            try await project.setModelRequirement(slot: slot, required: required)
            guard let self, self.generation == current else { return }
            self.invalidateExportedPackage()
        }
    }

    func cleanupApprovedCheckpoints() {
        let current = generation
        perform("Cleaning approved checkpoints") { [weak self] project in
            let cleanup = try await project.cleanupApprovedCheckpoints()
            guard let self, self.generation == current else { return }
            self.events.append(.init(type: "summary", message: cleanup.message))
        }
    }

    func approvedCheckpointCleanupPreview() async throws -> CheckpointCleanupSummary {
        guard let project, !busy else { throw LoomError("Wait for the current operation before cleaning checkpoints.") }
        let current = generation
        let preview = try await project.approvedCheckpointCleanupPreview()
        guard current == generation else { throw LoomError("The source folder changed. Open cleanup again.") }
        return preview
    }

    func previewCategoryClose(datasetID: String, completion: @escaping @MainActor (CategoryClosePreview) -> Void) {
        let current = generation
        let onProgress = progressHandler()
        perform("Checking category sources", clearEvents: true) { [weak self] project in
            let preview = try await project.previewCategoryClose(datasetID: datasetID, progress: onProgress)
            guard let self, self.generation == current else { return }
            completion(preview)
        }
    }

    func closeCategory(_ preview: CategoryClosePreview) {
        perform("Closing \(preview.name)", clearEvents: true) { [weak self] project in
            try await project.closeCategory(preview)
            self?.events.append(.init(type: "summary", message: "Closed \(preview.name): removed \(preview.fileCount) verified downloadable files (\(preview.formattedSize)). Kept \(preview.preservedFileCount) other source files and all models."))
        }
    }

    func reopenCategory(_ category: ClosedCategory) {
        let onProgress = progressHandler()
        perform("Reopening \(category.name)", clearEvents: true) { project in
            try await project.reopenCategory(datasetID: category.id, progress: onProgress)
        }
    }

    func trainCoverageSlot(slot: ModelSlot) {
        guard !busy else { return }
        if let datasetID = slot.datasetID, let map = slot.product.map {
            selectedDatasetID = datasetID; selectedMap = map
            if !selectedModelVersions.contains(where: { $0.checkpoint != nil }) { setTrainingStartMode(.fresh) }
            workspaceSection = .training
        } else { workspaceSection = .classifier }
    }

    func testCoverageModel(artifact: ModelArtifact) {
        guard let version = snapshot?.modelVersions.first(where: { $0.directory == artifact.directory }) else { return }
        showModelTesting(version)
    }

    func confirmDeleteTrainingRun(_ version: ModelVersion) {
        guard !busy else { return }
        let alert = NSAlert()
        alert.messageText = "Delete this training run?"
        alert.informativeText = "\(ModelVersionPresentation.title(version)) will move to Trash, including its saved model, checkpoint and history. Original images and exported packages remain available."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move to Trash")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        deleteTrainingRuns([version.id])
    }

    func confirmDeleteAllTrainingRuns() {
        guard !busy, hasTrainingRuns else { return }
        let alert = NSAlert()
        alert.messageText = "Delete all \(trainingRunCount.formatted()) training runs?"
        alert.informativeText = "Every training run in this source folder will move to Trash, across all datasets and map types. This includes saved models, checkpoints and histories. Original images, the classifier and exported packages remain available."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move All to Trash")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        deleteTrainingRuns(snapshot?.modelVersions.map(\.id) ?? [])
    }

    func deleteTrainingRuns(_ runIDs: [String]) {
        guard !busy, !runIDs.isEmpty else { return }
        let current = generation
        perform("Deleting training runs", clearEvents: true) { [weak self] project in
            let result = try await project.deleteTrainingRuns(runIDs: runIDs)
            guard let self, self.generation == current else { return }
            if result.runIDs.contains(self.selectedTrainingVersionID) { self.selectedTrainingVersionID = "" }
            if result.runIDs.contains(self.comparisonFirstVersionID) { self.comparisonFirstVersionID = "" }
            if result.runIDs.contains(self.comparisonSecondVersionID) { self.comparisonSecondVersionID = "" }
            self.invalidateComparisonSelection()
            if result.runIDs.contains(self.selectedTestVersionID) { self.resetModelTestSelection() }
            self.invalidateExportedPackage()
            if self.snapshot?.modelVersions.contains(where: { !result.runIDs.contains($0.id) &&
                $0.datasetID == self.selectedDatasetID && $0.map == self.selectedMap }) != true {
                self.setTrainingStartMode(.fresh)
                try await project.updateSettings(self.settings)
            }
            self.events.append(TrainingEvent(type: "summary", message:
                "Moved \(result.count.formatted()) training \(result.count == 1 ? "run" : "runs") to Trash."))
        }
    }

    /// Testing can compare runs without changing the training category, map or settings.
    func prepareModelComparison(from version: ModelVersion? = nil, inputURL: URL? = nil) {
        comparisonContext = version.map { ($0.datasetID, $0.map) }
        preferredComparisonInput = inputURL
        comparisonFirstVersionID = version?.id ?? ""
        comparisonSecondVersionID = ""
        comparisonPairID = ""
        invalidateComparisonSelection()
    }

    func loadComparisonPairs() async {
        let key = comparisonSelectionKey
        guard key != loadedComparisonKey else { return }
        comparisonResult = nil
        comparisonIssue = nil
        comparisonPairs = []
        guard let project, let first = firstComparisonVersion?.artifact, let second = secondComparisonVersion?.artifact else {
            loadedComparisonKey = key
            loadingComparisonPairs = false
            return
        }
        let current = generation
        loadingComparisonPairs = true
        do {
            let pairs = try await project.comparePairOptions(datasetID: comparisonDatasetID, map: comparisonMap,
                                                             artifactIDs: [first.id, second.id])
            guard !Task.isCancelled, current == generation, key == comparisonSelectionKey else { return }
            comparisonPairs = pairs
            if !pairs.contains(where: { $0.id == comparisonPairID }) {
                comparisonPairID = pairs.first { $0.inputURL == preferredComparisonInput }?.id ?? pairs.first?.id ?? ""
            }
            if pairs.isEmpty { comparisonIssue = "No current paired material can supply a common crop for these versions." }
            loadedComparisonKey = key
            loadingComparisonPairs = false
        } catch {
            guard !Task.isCancelled, current == generation, key == comparisonSelectionKey else { return }
            comparisonIssue = error.localizedDescription
            loadedComparisonKey = key
            loadingComparisonPairs = false
        }
    }

    /// A test must never replace training's task, progress, or cancellation target.
    private func performTest(_ title: String, usesTrainingWorker: Bool = true,
                             action: @escaping @MainActor (LoomProject, @escaping @Sendable (TrainingEvent) -> Void) async throws -> Void) {
        guard let project, !testControlsLocked else { return }
        testSerial &+= 1
        let serial = testSerial
        let buffer = FactoryProgressBuffer()
        isStoppingTest = false
        testStatus = isTraining && usesTrainingWorker ? "Waiting for the next training update…" : title
        testProgress = nil
        errorMessage = nil
        testOperation = Task { [self] in
            defer {
                testOperation = nil
                isStoppingTest = false
                selectCompletedMapRunIfAvailable()
            }
            do {
                try Task.checkCancellation()
                try await action(project) { [weak self] event in
                    buffer.append(event) { [weak self] batch, measurements in
                        guard let self, self.testSerial == serial, self.isTesting, !self.isStoppingTest else { return }
                        self.testStatus = batch.last?.message ?? title
                        self.testProgress = measurements?.progress
                    }
                }
            } catch is CancellationError {
                // Cancelling a test leaves training running.
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    func cancelTest() {
        guard let testOperation else { return }
        isStoppingTest = true
        testStatus = "Stopping…"
        testOperation.cancel()
    }

    func compareModels() {
        guard canCompareModels, let first = firstComparisonVersion?.artifact, let second = secondComparisonVersion?.artifact,
              let pair = selectedComparisonPair else { return }
        let current = generation
        comparisonResult = nil
        performTest("Comparing saved models") { [weak self] project, onProgress in
            let result = try await project.compareModels(firstArtifactID: first.id, secondArtifactID: second.id,
                                                        pairID: pair.id, progress: onProgress)
            guard let self, self.generation == current else { return }
            self.comparisonResult = result
        }
    }

    private func invalidateComparisonSelection() {
        comparisonResult = nil
        comparisonPairs = []
        comparisonIssue = nil
        loadedComparisonKey = ""
    }

    func showModelTesting(_ version: ModelVersion? = nil) {
        if !isTesting { selectTestRun(version ?? selectedTestVersion) }
        workspaceSection = .testing
    }

    private func selectTestRun(_ version: ModelVersion?) {
        if let version {
            setModelTestDataset(version.datasetID)
            setModelTestMap(version.map)
            selectedTestVersionID = version.id
        }
        if testInputURL == nil {
            let image = selectedImage.flatMap { image in testDiffuseImages.first { $0.id == image.id } } ?? testDiffuseImages.first
            if let image { setModelTestInput(image.url) }
        }
    }

    func chooseModelTestInput() {
        let panel = NSOpenPanel()
        panel.title = "Choose a diffuse image to test"
        panel.message = "Run the saved model on any diffuse image, including a material outside this source folder."
        panel.prompt = "Use Image"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.image]
        panel.directoryURL = testInputURL?.deletingLastPathComponent() ?? sourceFolder
        guard panel.runModal() == .OK, let url = panel.url else { return }
        setModelTestInput(url)
    }

    func setModelTestInput(_ url: URL) {
        blenderTestMaps = []; lastBlenderExportURL = nil
        testInputURL = url
        modelTestResult = nil; previousTestResult = nil; checkpointProgression = nil
        refreshTestOriginalMap()
    }

    func setModelTestDataset(_ id: String) {
        guard testDatasetID != id else { return }
        modelTestDatasetID = id
        blenderTestMaps = []; lastBlenderExportURL = nil
        clearModelTestRunSelection()
        if let input = testInputURL, snapshot?.images.contains(where: { $0.url == input }) == true {
            testInputURL = testDiffuseImages.first?.url
        }
        refreshTestOriginalMap()
    }

    func setModelTestMap(_ map: MapRole) {
        guard MapRole.targets.contains(map), testMap != map else { return }
        modelTestMap = map
        clearModelTestRunSelection()
        refreshTestOriginalMap()
    }

    func setModelTestCheckpoint(_ id: String?) {
        guard testCheckpointID != id || effectiveTestWeightSource != .checkpoint else { return }
        preserveTestResultForComparison()
        testWeightSource = .checkpoint
        testCheckpointID = id; modelTestResult = nil
    }

    private func preserveTestResultForComparison() {
        if let result = modelTestResult { previousTestResult = result }
    }

    private func refreshTestOriginalMap() {
        originalMapOperation?.cancel()
        let input = testInputURL, map = selectedTestVersion?.map
        let runID = selectedTestVersion?.id, project = self.project
        let images = snapshot?.images ?? []
        let current = generation
        testOriginalMap = ModelTestOriginalMap.resolve(inputURL: nil, map: nil, images: [])
        guard input != nil, map != nil else { return }
        originalMapOperation = Task {
            let value = await Task.detached(priority: .userInitiated) {
                ModelTestOriginalMap.resolve(inputURL: input, map: map, images: images)
            }.value
            guard !Task.isCancelled, generation == current, testInputURL == input, selectedTestVersion?.map == map else { return }
            testOriginalMap = value
            if checkpointProgression == nil, let project, let input, let runID {
                let saved = try? await project.latestCheckpointProgression(runID: runID, inputURL: input)
                guard !Task.isCancelled, generation == current, testInputURL == input,
                      selectedTestVersion?.id == runID, checkpointProgression == nil else { return }
                checkpointProgression = saved
            }
        }
    }

    func testModel() {
        guard canTestModel, let version = selectedTestVersion, let inputURL = testInputURL,
              let source = effectiveTestWeightSource else { return }
        let checkpointID = source == .checkpoint ? testCheckpointID : nil
        let boundaryHandling = testBoundaryHandling
        selectedTestVersionID = version.id
        testWeightSource = source
        testCheckpointID = checkpointID
        let current = generation
        preserveTestResultForComparison()
        modelTestResult = nil
        performTest("Testing \(version.datasetName) · \(version.map.displayName)") { [weak self] project, onProgress in
            let result = try await project.testModel(datasetID: version.datasetID, map: version.map, runID: version.id,
                                                     source: source, inputURL: inputURL, checkpointID: checkpointID,
                                                     boundaryHandling: boundaryHandling, progress: onProgress)
            guard let self, self.generation == current, self.selectedTestVersion?.id == version.id,
                  self.testInputURL == inputURL, self.effectiveTestWeightSource == source,
                  (source != .checkpoint || self.testCheckpointID == checkpointID),
                  self.testBoundaryHandling == boundaryHandling else { return }
            self.recordModelTestResult(result)
        }
    }

    func recordModelTestResult(_ result: ModelTestResult) {
        if let previous = previousTestResult,
           previous.runID != result.runID || previous.inputURL != result.inputURL || previous.inputSHA256 != result.inputSHA256 || previous.map != result.map ||
           (previous.source == result.source && previous.checkpointID == result.checkpointID && previous.boundaryHandling == result.boundaryHandling) {
            previousTestResult = nil
        }
        modelTestResult = result
        let version = snapshot?.modelVersions.first { $0.id == result.runID }
        let name = version.flatMap { $0.label.isEmpty ? nil : $0.label } ?? version?.datasetName ?? "Model"
        let weights = result.source == .model ? "model" : "checkpoint \(result.checkpointID?.prefix(8) ?? "latest")"
        let label = "\(name) · \(result.map.displayName) · \(result.runID.prefix(8)) · \(weights)"
        blenderTestMaps.removeAll { $0.result.map == result.map || $0.result.inputURL != result.inputURL || $0.result.inputSHA256 != result.inputSHA256 }
        blenderTestMaps.append(.init(result: result, modelName: label))
    }

    func testAllCheckpoints() {
        guard canTestAllCheckpoints, let version = selectedTestVersion, let input = testInputURL else { return }
        selectedTestVersionID = version.id
        checkpointProgression = nil
        let current = generation, boundary = testBoundaryHandling
        let update: @Sendable (CheckpointProgression) -> Void = { [weak self] value in
            Task { @MainActor in
                guard let self, self.generation == current, self.selectedTestVersion?.id == version.id,
                      self.testInputURL == input else { return }
                self.checkpointProgression = value
            }
        }
        performTest("Testing all checkpoints · \(version.datasetName)") { [weak self] project, onProgress in
            let value = try await project.testAllCheckpoints(datasetID: version.datasetID, map: version.map,
                runID: version.id, inputURL: input, boundaryHandling: boundary, progress: onProgress, didSave: update)
            guard let self, self.generation == current, self.selectedTestVersion?.id == version.id,
                  self.testInputURL == input else { return }
            self.checkpointProgression = value
        }
    }

    func viewCheckpointOutput(_ result: ModelTestResult) {
        guard !testControlsLocked else { return }
        preserveTestResultForComparison()
        testWeightSource = .checkpoint
        testCheckpointID = result.checkpointID
        recordModelTestResult(result)
    }

    func exportModelTestsToBlender(_ maps: [BlenderTestMap], includeSource: Bool) {
        guard !testControlsLocked, !maps.isEmpty else { return }
        let blender: URL
        if let installed = BlenderExportProcess.installedBlender { blender = installed }
        else {
            let chooser = NSOpenPanel()
            chooser.title = "Locate Blender"
            chooser.message = "Choose Blender.app. Its built-in scripting engine creates the project without rendering."
            chooser.allowedContentTypes = [.application]
            chooser.directoryURL = URL(fileURLWithPath: "/Applications")
            guard chooser.runModal() == .OK, let app = chooser.url else { return }
            blender = app.appendingPathComponent("Contents/MacOS/Blender")
        }
        let panel = NSOpenPanel()
        panel.title = "Export to Blender"
        panel.message = "A new folder will contain a packed .blend project, exact native maps and model identities."
        panel.prompt = "Export Here"
        panel.canChooseFiles = false; panel.canChooseDirectories = true; panel.canCreateDirectories = true
        panel.directoryURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        guard panel.runModal() == .OK, let parent = panel.url else { return }
        if let sourceFolder {
            let root = sourceFolder.standardizedFileURL.resolvingSymlinksInPath().path
            let target = parent.standardizedFileURL.resolvingSymlinksInPath().path
            guard target != root, !target.hasPrefix(root + "/") else {
                errorMessage = "Choose an export folder outside the source materials so exported copies cannot enter the training dataset."
                return
            }
        }
        let directory = parent.appendingPathComponent("Loom Blender " + UUID().uuidString.prefix(8), isDirectory: true)
        let images = snapshot?.images ?? []
        let current = generation
        performTest("Exporting tested maps to Blender", usesTrainingWorker: false) { [weak self] _, _ in
            let process = BlenderExportProcess()
            let output = try await withTaskCancellationHandler {
                try await Task.detached(priority: .utility) {
                    let manifest = try BlenderMaterialExport.prepare(maps, sourceImages: images,
                        includeSource: includeSource, directory: directory)
                    return try process.run(blender: blender, manifest: manifest)
                }.value
            } onCancel: { process.cancel() }
            try Task.checkCancellation()
            guard let self, self.generation == current else { return }
            self.lastBlenderExportURL = output
        }
    }

    func saveModelTestOutput(format: ModelTestExportFormat = .float32EXR) {
        guard let result = modelTestResult, !testControlsLocked else { return }
        let panel = NSSavePanel()
        panel.title = "Save \(format.displayName) output"
        panel.prompt = format == .float32EXR ? "Save EXR" : "Export PNG"
        panel.allowedContentTypes = [format.contentType]
        panel.nameFieldStringValue = "\(result.inputURL.deletingPathExtension().lastPathComponent)_\(result.map.rawValue).\(format.fileExtension)"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let sourceURLs = snapshot?.images.map(\.url) ?? []
        performTest("Saving model test output", usesTrainingWorker: false) { _, _ in
            try await Task.detached(priority: .userInitiated) {
                try ModelTestOutputExport.save(result, to: url, sourceImageURLs: sourceURLs, format: format)
            }.value
        }
    }

    private func selectCompletedMapRunIfAvailable() {
        guard let runID = completedMapRunID, !isTesting,
              let version = snapshot?.modelVersions.first(where: { $0.id == runID }),
              version.artifact != nil || version.checkpoint?.status == "saved_stopped" else { return }
        completedMapRunID = nil
        clearModelTestRunSelection()
        selectTestRun(version)
        testWeightSource = version.artifact == nil ? .checkpoint : .model
    }

    private func resetModelTestSelection() {
        blenderTestMaps = []; lastBlenderExportURL = nil
        modelTestDatasetID = nil; modelTestMap = nil
        clearModelTestRunSelection()
    }

    private func clearModelTestRunSelection() {
        selectedTestVersionID = ""
        testWeightSource = nil
        testCheckpointID = nil
        modelTestResult = nil; previousTestResult = nil; checkpointProgression = nil
        refreshTestOriginalMap()
    }

    private func invalidateExportedPackage() {
        exportedPackage = nil
        publishedURL = nil
        publishedReviews = []
        publishedReviewStatus = nil
        packageNeedsExport = true
    }

    var classifierPlan: ClassifierDataPlan {
        let images = snapshot?.images ?? []
        let configured = settings.classifier
        if let cachedClassifierPlan, cachedClassifierPlan.revision == presentationRevision,
           cachedClassifierPlan.settings == configured { return cachedClassifierPlan.plan }
        let plan = ClassifierDataPlan(images: images, settings: configured)
        cachedClassifierPlan = (presentationRevision, configured, plan)
        return plan
    }

    var generatorCategoryIsClosed: Bool {
        !generatorCategory.isEmpty && snapshot?.closedCategories.contains { $0.id == generatorCategory } == true
    }

    var missingMapsCategoryIsClosed: Bool {
        !missingMapsCategory.isEmpty && snapshot?.closedCategories.contains { $0.id == missingMapsCategory } == true
    }

    func generatorPlan(for datasetID: String) -> DiffuseGeneratorPlan {
        let images = snapshot?.images ?? []
        let config = effectiveGeneratorSettings
        if let cached = cachedGeneratorPlan,
           cached.revision == presentationRevision,
           cached.datasetID == datasetID,
           cached.settings == config {
            return cached.plan
        }
        let plan = DiffuseGeneratorPlan.plan(images: images, datasetID: datasetID, settings: config)
        cachedGeneratorPlan = (presentationRevision, datasetID, config, plan)
        return plan
    }

    func missingMapsPlan(for datasetID: String) -> MissingMapsPlan {
        let images = snapshot?.images ?? []
        let config = missingMapsSettings
        if let cached = cachedMissingMapsPlan,
           cached.revision == presentationRevision,
           cached.datasetID == datasetID,
           cached.settings == config {
            return cached.plan
        }
        let plan = MissingMapsPlan.plan(images: images, datasetID: datasetID,
                                        settings: config, sourceFolder: snapshot?.sourceURL)
        cachedMissingMapsPlan = (presentationRevision, datasetID, config, plan)
        return plan
    }

    var hasGeneratorRuns: Bool { !generatorVersions.isEmpty }
    var generatorRunCount: Int { generatorVersions.count }
    var scopedGeneratorVersions: [DiffuseGeneratorVersion] {
        generatorVersions.filter { $0.datasetID == generatorCategory }
    }
    var continuableGeneratorVersions: [DiffuseGeneratorVersion] {
        switch generatorStartMode {
        case .fresh: []
        case .exportedModel: scopedGeneratorVersions.filter(\.canContinueModel)
        case .checkpoint: scopedGeneratorVersions.filter(\.canContinueCheckpoint)
        }
    }
    var selectedGeneratorContinueVersion: DiffuseGeneratorVersion? {
        let versions = continuableGeneratorVersions
        if !selectedGeneratorContinueID.isEmpty,
           let matched = versions.first(where: { $0.id == selectedGeneratorContinueID }) {
            return matched
        }
        return versions.first
    }
    var continuingGenerator: Bool { generatorStartMode != .fresh }
    var effectiveGeneratorSettings: DiffuseGeneratorSettings {
        var resolved = generatorSettings
        if continuingGenerator, let saved = selectedGeneratorContinueVersion?.settings {
            resolved.architectureMode = saved.architectureMode
            resolved.flowVersion = saved.flowVersion
            resolved.targetMode = saved.targetMode
            resolved.width = saved.width
            resolved.refinerWidth = saved.refinerWidth
            resolved.blocks = saved.blocks
        }
        return resolved
    }
    var generatorStart: TrainingStart? {
        guard continuingGenerator else { return .fresh }
        guard let version = selectedGeneratorContinueVersion else { return nil }
        return generatorStartMode == .exportedModel ? .model(runID: version.id) : .checkpoint(runID: version.id)
    }
    var generatorOptionsIssue: String? {
        if continuingGenerator && !selectedGeneratorContinueID.isEmpty && selectedGeneratorContinueVersion == nil {
            return "The selected saved diffuse generator version is no longer available. Choose another version or start a fresh model."
        }
        if continuingGenerator && generatorStart == nil {
            return generatorStartMode == .exportedModel
                ? "Choose a saved exported diffuse generator for this category, or start a fresh model."
                : "Choose a saved checkpoint for this category, or start a fresh model."
        }
        if let issue = effectiveGeneratorSettings.validationIssue { return issue }
        if !generatorCategory.isEmpty {
            let plan = generatorPlan(for: generatorCategory)
            if plan.eligibleCount > 0 && plan.epochTrainingVisits == 0 {
                return "At least one training resolution must have 1 or more visits per epoch."
            }
        }
        return nil
    }
    var canTrainGenerator: Bool {
        guard project != nil && !busy && !generatorCategoryIsClosed && generatorOptionsIssue == nil
            && (!continuingGenerator || generatorStart != nil)
            && !generatorCategory.isEmpty else { return false }
        let plan = generatorPlan(for: generatorCategory)
        return plan.trainingCount > 0 && plan.epochTrainingVisits > 0
    }

    var hasMissingMapsRuns: Bool { !missingMapsVersions.isEmpty }
    var missingMapsRunCount: Int { missingMapsVersions.count }
    var scopedMissingMapsVersions: [MissingMapsVersion] {
        missingMapsVersions.filter { $0.datasetID == missingMapsCategory }
    }
    var continuableMissingMapsVersions: [MissingMapsVersion] {
        switch missingMapsStartMode {
        case .fresh: []
        case .exportedModel: scopedMissingMapsVersions.filter(\.canContinueModel)
        case .checkpoint: scopedMissingMapsVersions.filter(\.canContinueCheckpoint)
        }
    }
    var selectedMissingMapsContinueVersion: MissingMapsVersion? {
        let versions = continuableMissingMapsVersions
        if !selectedMissingMapsContinueID.isEmpty,
           let matched = versions.first(where: { $0.id == selectedMissingMapsContinueID }) {
            return matched
        }
        return versions.first
    }
    var continuingMissingMaps: Bool { missingMapsStartMode != .fresh }
    var effectiveMissingMapsSettings: MissingMapsSettings {
        var resolved = missingMapsSettings
        if continuingMissingMaps, let saved = selectedMissingMapsContinueVersion?.settings {
            resolved.width = saved.width
        }
        return resolved
    }
    var missingMapsStart: TrainingStart? {
        guard continuingMissingMaps else { return .fresh }
        guard let version = selectedMissingMapsContinueVersion else { return nil }
        return missingMapsStartMode == .exportedModel ? .model(runID: version.id) : .checkpoint(runID: version.id)
    }
    func missingMapsOptionsIssue(plan: MissingMapsPlan) -> String? {
        if continuingMissingMaps && !selectedMissingMapsContinueID.isEmpty && selectedMissingMapsContinueVersion == nil {
            return "The selected saved missing-maps version is no longer available. Choose another version or start a fresh model."
        }
        if continuingMissingMaps && missingMapsStart == nil {
            return missingMapsStartMode == .exportedModel
                ? "Choose a saved exported missing-maps model for this category, or start a fresh model."
                : "Choose a saved checkpoint for this category, or start a fresh model."
        }
        let configured = effectiveMissingMapsSettings
        if let issue = configured.validationIssue { return issue }
        if configured.earlyStoppingPatience > 0 && plan.validationCount == 0 {
            return "Early stopping needs held-out sets from another material folder. Disable early stopping or add another aligned material folder."
        }
        if plan.trainingCount > 0 && plan.epochTrainingVisits == 0 {
            return "At least one training resolution must have 1 or more visits per epoch."
        }
        return nil
    }
    func canTrainMissingMaps(plan: MissingMapsPlan) -> Bool {
        project != nil && !busy && !missingMapsCategoryIsClosed
            && missingMapsOptionsIssue(plan: plan) == nil && plan.trainingCount > 0 && plan.epochTrainingVisits > 0
            && (!continuingMissingMaps || missingMapsStart != nil)
    }

    func setGeneratorStartMode(_ mode: FactoryTrainingStartMode) {
        generatorStartMode = mode
        selectedGeneratorContinueID = ""
        if mode != .fresh {
            restoreSelectedGeneratorSettings()
        } else {
            generatorSettings.seed = -1
            if !DiffuseGeneratorFlowVersion.selectableCases.contains(generatorSettings.flowVersion) {
                generatorSettings.flowVersion = .latest
            }
        }
    }

    func continueGeneratorVersion(_ version: DiffuseGeneratorVersion, source: FactoryTrainingStartMode) {
        generatorCategory = version.datasetID
        generatorStartMode = source
        selectedGeneratorContinueID = version.id
        restoreSelectedGeneratorSettings()
        generatorRunLabel = version.label
    }

    func restoreSelectedGeneratorSettings() {
        guard continuingGenerator, let version = selectedGeneratorContinueVersion else { return }
        // Auto-fill the resolved seed from the first run so continued training resumes with it unless overridden.
        generatorSettings = version.settings
    }

    func updateGeneratorVersionMetadata(_ version: DiffuseGeneratorVersion, name: String, notes: String) {
        saveReview { project in
            try await project.updateDiffuseGeneratorMetadata(runID: version.id, name: name, notes: notes)
        }
    }

    func setDiffusePackageModelSelected(datasetID: String, runID: String, selected: Bool,
                                        name: String? = nil, description: String? = nil) {
        saveReview { [weak self] project in
            try await project.setDiffuseModelSelection(
                datasetID: datasetID, runID: runID, selected: selected,
                name: name, description: description
            )
            self?.invalidateExportedPackage()
        }
    }

    func updateDiffusePackageModelMetadata(datasetID: String, runID: String, name: String, description: String) {
        saveReview { [weak self] project in
            try await project.updateDiffuseModelSelection(
                datasetID: datasetID, runID: runID, name: name, description: description
            )
            self?.invalidateExportedPackage()
        }
    }

    func useGeneratorCheckpointAsModel(_ version: DiffuseGeneratorVersion, checkpointID: String? = nil) {
        guard !version.checkpointVersions.isEmpty else { return }
        let current = generation
        let onProgress = progressHandler()
        perform("Exporting diffuse generator checkpoint", clearEvents: true) { [weak self] project in
            let run = try await project.exportDiffuseGeneratorCheckpoint(
                runID: version.id, checkpointID: checkpointID, progress: onProgress
            )
            guard let self, current == self.generation else { return }
            self.generatorCategory = run.datasetID
            self.generatorRunID = run.id
            self.generatorWeightSource = .model
            self.generatorCheckpointID = nil
        }
    }

    func confirmDeleteGeneratorRun(_ version: DiffuseGeneratorVersion) {
        guard !busy else { return }
        let alert = NSAlert()
        alert.messageText = "Delete this diffuse generator run?"
        let title = version.label.isEmpty ? "Run \(version.id.prefix(8))" : version.label
        alert.informativeText = "\(title) (\(version.category)) will move to Trash, including its saved model, checkpoints and history. Original images remain available."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move to Trash")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        deleteGeneratorRuns([version.id])
    }

    func confirmDeleteAllGeneratorRuns() {
        guard !busy, hasGeneratorRuns else { return }
        let alert = NSAlert()
        alert.messageText = "Delete all \(generatorRunCount.formatted()) diffuse generator runs?"
        alert.informativeText = "Every diffuse generator run in this source folder will move to Trash, including saved models, checkpoints, samples and histories. Original images and map training runs remain untouched."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move All to Trash")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        deleteGeneratorRuns(generatorVersions.map(\.id))
    }

    func deleteGeneratorRuns(_ runIDs: [String]) {
        guard !busy, !runIDs.isEmpty else { return }
        let current = generation
        perform("Deleting diffuse generator runs", clearEvents: true) { [weak self] project in
            let result = try await project.deleteDiffuseGeneratorRuns(runIDs: runIDs)
            guard let self, current == self.generation else { return }
            if result.runIDs.contains(self.selectedGeneratorContinueID) { self.selectedGeneratorContinueID = "" }
            if result.runIDs.contains(self.generatorRunID) {
                self.generatorRunID = ""
                self.generatorWeightSource = nil
                self.generatorCheckpointID = nil
            }
            if !self.scopedGeneratorVersions.contains(where: { !result.runIDs.contains($0.id) }) {
                self.generatorStartMode = .fresh
            }
            self.events.append(.init(type: "summary",
                message: "Moved \(result.count.formatted()) diffuse generator \(result.count == 1 ? "run" : "runs") to Trash."))
        }
    }

    func prepareGeneratorSources() {
        guard !generatorCategory.isEmpty, !generatorCategoryIsClosed else { return }
        let dataset = generatorCategory, configured = effectiveGeneratorSettings, value = settings
        let onProgress = progressHandler()
        let title = configured.targetMode == .jointPBR ? "Preparing PBR sources" : "Preparing diffuse sources"
        perform(title, clearEvents: true) { project in
            try await project.updateSettings(value)
            _ = try await project.prepareDiffuseGeneratorSources(datasetID: dataset, settings: configured, progress: onProgress)
        }
    }

    func setMissingMapsStartMode(_ mode: FactoryTrainingStartMode) {
        missingMapsStartMode = mode
        selectedMissingMapsContinueID = ""
        if mode != .fresh {
            restoreSelectedMissingMapsSettings()
        } else {
            missingMapsSettings.seed = -1
        }
    }

    func continueMissingMapsVersion(_ version: MissingMapsVersion, source: FactoryTrainingStartMode) {
        missingMapsCategory = version.datasetID
        missingMapsStartMode = source
        selectedMissingMapsContinueID = version.id
        restoreSelectedMissingMapsSettings()
        missingMapsRunLabel = version.label
    }

    func restoreSelectedMissingMapsSettings() {
        guard continuingMissingMaps, let version = selectedMissingMapsContinueVersion else { return }
        // Auto-fill the resolved seed from the first run so continued training resumes with it unless overridden.
        missingMapsSettings = version.settings
    }

    func updateMissingMapsVersionMetadata(_ version: MissingMapsVersion, name: String, notes: String) {
        saveReview { project in
            try await project.updateMissingMapsMetadata(runID: version.id, name: name, notes: notes)
        }
    }

    func useMissingMapsCheckpointAsModel(_ version: MissingMapsVersion, checkpointID: String? = nil,
                                         preferBestValidation: Bool = false) {
        guard !version.checkpointVersions.isEmpty else { return }
        let current = generation
        let onProgress = progressHandler()
        perform("Exporting missing-maps checkpoint", clearEvents: true) { [weak self] project in
            let run = try await project.exportMissingMapsCheckpoint(
                runID: version.id, checkpointID: checkpointID,
                preferBestValidation: preferBestValidation, progress: onProgress
            )
            guard let self, current == self.generation else { return }
            self.missingMapsCategory = run.datasetID
            self.missingMapsRunID = run.id
            self.missingMapsWeightSource = .model
            self.missingMapsCheckpointID = nil
        }
    }

    func confirmDeleteMissingMapsRun(_ version: MissingMapsVersion) {
        guard !busy else { return }
        let alert = NSAlert()
        alert.messageText = "Delete this missing-maps run?"
        let title = version.label.isEmpty ? "Run \(version.id.prefix(8))" : version.label
        alert.informativeText = "\(title) (\(version.category)) will move to Trash, including its saved model, checkpoints and history. Original images remain available."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move to Trash")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        deleteMissingMapsRuns([version.id])
    }

    func confirmDeleteAllMissingMapsRuns() {
        guard !busy, hasMissingMapsRuns else { return }
        let alert = NSAlert()
        alert.messageText = "Delete all \(missingMapsRunCount.formatted()) missing-maps runs?"
        alert.informativeText = "Every missing-maps run in this source folder will move to Trash, including saved models, checkpoints, outputs and histories. Original images and map training runs remain untouched."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move All to Trash")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        deleteMissingMapsRuns(missingMapsVersions.map(\.id))
    }

    func deleteMissingMapsRuns(_ runIDs: [String]) {
        guard !busy, !runIDs.isEmpty else { return }
        let current = generation
        perform("Deleting missing-maps runs", clearEvents: true) { [weak self] project in
            let result = try await project.deleteMissingMapsRuns(runIDs: runIDs)
            guard let self, current == self.generation else { return }
            if result.runIDs.contains(self.selectedMissingMapsContinueID) { self.selectedMissingMapsContinueID = "" }
            if result.runIDs.contains(self.missingMapsRunID) {
                self.missingMapsRunID = ""
                self.missingMapsWeightSource = nil
                self.missingMapsCheckpointID = nil
            }
            if !self.scopedMissingMapsVersions.contains(where: { !result.runIDs.contains($0.id) }) {
                self.missingMapsStartMode = .fresh
            }
            self.events.append(.init(type: "summary",
                message: "Moved \(result.count.formatted()) missing-maps \(result.count == 1 ? "run" : "runs") to Trash."))
        }
    }

    func prepareMissingMapsSources() {
        guard !missingMapsCategory.isEmpty, !missingMapsCategoryIsClosed else { return }
        let dataset = missingMapsCategory, configured = effectiveMissingMapsSettings, value = settings
        let onProgress = progressHandler()
        perform("Preparing missing-maps sources", clearEvents: true) { project in
            try await project.updateSettings(value)
            _ = try await project.prepareMissingMapsSources(datasetID: dataset, settings: configured, progress: onProgress)
        }
    }

    func trainMissingMaps() {
        let dataset = missingMapsCategory, options = effectiveMissingMapsSettings, value = settings, handler = progressHandler()
        let start = missingMapsStart ?? .fresh
        let label = missingMapsRunLabel
        let armAudit = datasetAuditArmedForNextRun
        datasetAuditArmedForNextRun = false
        let current = generation
        perform("Training missing-maps model", clearEvents: true, training: true, canAudit: true,
                onSavedStop: { [weak self] runID in
                    guard let self else { return }
                    self.missingMapsRunID = runID
                    self.missingMapsWeightSource = .checkpoint
                    self.missingMapsCheckpointID = nil
                }) { [weak self] project in
            self?.datasetAuditActive = armAudit
            try await project.updateSettings(value)
            let run = try await project.trainMissingMapsReplacer(
                datasetID: dataset, settings: options, start: start, runLabel: label,
                auditOnStart: armAudit, progress: handler
            )
            guard let self, current == self.generation else { return }
            self.missingMapsRunID = run.id
            self.missingMapsWeightSource = .model
            self.missingMapsCheckpointID = nil
        }
    }

    func replaceMissingMaps(run: MissingMapsRun, diffuse: URL?, normal: URL?, roughness: URL?, depth: URL?) {
        let current = generation
        performTest("Generating missing maps", usesTrainingWorker: true) { [weak self] project, onProgress in
            let result = try await project.replaceMissingMaps(runID: run.id, source: .model,
                                                              diffuse: diffuse, normal: normal,
                                                              roughness: roughness, depth: depth, progress: onProgress)
            guard let self, current == self.generation else { return }
            self.missingMapsResult = result
        }
    }

    func replaceMissingMaps(version: MissingMapsVersion, source: TrainingWeightSource, checkpointID: String?,
                            diffuse: URL?, normal: URL?, roughness: URL?, depth: URL?) {
        let current = generation
        let resolvedCheckpointID = source == .checkpoint ? checkpointID : nil
        performTest("Generating missing maps", usesTrainingWorker: true) { [weak self] project, onProgress in
            let result = try await project.replaceMissingMaps(
                runID: version.id, source: source, checkpointID: resolvedCheckpointID,
                diffuse: diffuse, normal: normal, roughness: roughness, depth: depth, progress: onProgress
            )
            guard let self, current == self.generation else { return }
            self.missingMapsResult = result
        }
    }

    func applyRecommendedGeneratorSettings() {
        guard !busy else { return }
        let configured = effectiveGeneratorSettings
        let plan = generatorPlan(for: generatorCategory)
        let currentVisits = plan.visitsPerEpoch > 0 ? plan.visitsPerEpoch : plan.trainingCount
        generatorSettings = DiffuseGeneratorSettings.recommendedFlowPreset(
            architectureMode: configured.architectureMode,
            targetMode: configured.targetMode,
            visitsPerEpoch: currentVisits,
            base: generatorSettings
        )
    }

    func trainGenerator() {
        let dataset = generatorCategory, options = effectiveGeneratorSettings, value = settings, handler = progressHandler()
        let start = generatorStart ?? .fresh
        let label = generatorRunLabel
        let armAudit = datasetAuditArmedForNextRun
        datasetAuditArmedForNextRun = false
        let current = generation
        perform("Training diffuse generator", clearEvents: true, training: true, canAudit: true,
                onSavedStop: { [weak self] runID in
                    guard let self else { return }
                    self.generatorRunID = runID
                    self.generatorWeightSource = .checkpoint
                    self.generatorCheckpointID = nil
                }) { [weak self] project in
            self?.datasetAuditActive = armAudit
            try await project.updateSettings(value)
            let run = try await project.trainDiffuseGenerator(
                datasetID: dataset, settings: options, start: start, runLabel: label,
                auditOnStart: armAudit, progress: handler
            )
            guard let self, current == self.generation else { return }
            self.generatorRunID = run.id
            self.generatorWeightSource = .model
            self.generatorCheckpointID = nil
        }
    }

    func generateDiffuse(run: DiffuseGeneratorRun, seed: Int, size: Int, steps: Int, exportLinearEXR: Bool? = nil) {
        let current = generation
        let exportEXR = exportLinearEXR ?? generatorSettings.exportLinearEXR
        performTest("Generating material", usesTrainingWorker: true) { [weak self] project, onProgress in
            let result = try await project.generateMaterial(
                runID: run.id, source: .model,
                seed: seed, size: size, steps: steps, exportLinearEXR: exportEXR, progress: onProgress
            )
            guard let self, current == self.generation else { return }
            self.generatedMaterialResult = result
            self.generatedDiffuse = result.diffusePNG
        }
    }

    func generateDiffuse(version: DiffuseGeneratorVersion, source: TrainingWeightSource,
                         checkpointID: String?, seed: Int, size: Int, steps: Int, exportLinearEXR: Bool? = nil) {
        let current = generation
        let resolvedCheckpointID = source == .checkpoint ? checkpointID : nil
        let exportEXR = exportLinearEXR ?? generatorSettings.exportLinearEXR
        let title = version.settings.targetMode == .jointPBR ? "Generating PBR maps" : "Generating diffuse"
        performTest(title, usesTrainingWorker: true) { [weak self] project, onProgress in
            let result = try await project.generateMaterial(
                runID: version.id, source: source, checkpointID: resolvedCheckpointID,
                seed: seed, size: size, steps: steps, exportLinearEXR: exportEXR, progress: onProgress
            )
            guard let self, current == self.generation else { return }
            self.generatedMaterialResult = result
            self.generatedDiffuse = result.diffusePNG
        }
    }

    func trainClassifier() {
        guard !busy, settings.classifier.validationIssue == nil, classifierPlan.categories.count >= 2 else { return }
        let value = settings
        let armAudit = datasetAuditArmedForNextRun
        datasetAuditArmedForNextRun = false
        let handler = progressHandler()
        perform("Training classifier", clearEvents: true, canAudit: true) { [weak self] project in
            self?.datasetAuditActive = armAudit
            try await project.updateSettings(value)
            _ = try await project.trainClassifier(settings: value.classifier, auditOnStart: armAudit, progress: handler)
        }
    }

    func chooseClassifier(_ runID: String?) {
        perform("Choosing classifier") { project in
            try await project.selectClassifierVersion(runID: runID)
        }
    }

    func exportClassifierData() {
        guard snapshot != nil, !busy else { return }
        let panel = NSOpenPanel()
        panel.title = "Export Classifier Dataset"
        let minimum = settings.classifier.imageSize
        panel.message = "Link the original diffuse maps used by the material classifier, at least \(minimum) pixels on both sides."
        panel.prompt = "Export Data"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = sourceFolder?.appendingPathComponent(".loom-factory/exports", isDirectory: true)
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        let current = generation
        perform("Exporting classifier dataset", clearEvents: true) { [weak self] project in
            let summary = try await project.exportClassifierData(to: destination, minimumSize: minimum)
            guard let self, self.generation == current else { return }
            self.events.append(TrainingEvent(type: "summary", message:
                "Exported \(summary.imageCount.formatted()) materials in \(summary.folderCount.formatted()) category folders."))
            if !summary.skippedFolders.isEmpty {
                let names = summary.skippedFolders.map { ImageMetadataStore.friendlyName($0.lastPathComponent) }.joined(separator: ", ")
                self.events.append(TrainingEvent(type: "review", message:
                    "Skipped folders: \(names). Check each category and native diffuse dimensions."))
            }
            NSWorkspace.shared.activateFileViewerSelecting([summary.directory])
        }
    }

    func testPhotoCheckpoint(checkpoint: URL, input: URL, best: Bool) {
        performTest("Testing photo checkpoint on CPU", usesTrainingWorker: false) { [weak self] project, _ in
            let output = project.projectFolder.appendingPathComponent("photo-tests/" + UUID().uuidString.lowercased())
            let cancellation = NativeCancellation()
            let result = try await withTaskCancellationHandler {
                try await Task.detached(priority: .utility) {
                    let export = try PhotoEnhancerTesting.exportCheckpoint(checkpoint, best: best, destination: output.appendingPathComponent("model"))
                    return try PhotoEnhancerTesting.test(export: export, input: input,
                        destination: output.appendingPathComponent("review"), cancellation: cancellation)
                }.value
            } onCancel: { cancellation.cancel() }
            self?.lastPhotoEnhancerDirectory = output
            NSWorkspace.shared.open(result.appendingPathComponent("Review.html"))
        }
    }

    func testPhotoEnhancer(export: URL, input: URL) {
        performTest("Testing photo enhancer on CPU", usesTrainingWorker: false) { [weak self] project, _ in
            let output = project.projectFolder.appendingPathComponent("photo-tests/" + UUID().uuidString.lowercased())
            let cancellation = NativeCancellation()
            let result = try await withTaskCancellationHandler {
                try await Task.detached(priority: .utility) { try PhotoEnhancerTesting.test(export: export, input: input, destination: output, cancellation: cancellation) }.value
            } onCancel: { cancellation.cancel() }
            self?.lastPhotoEnhancerDirectory = result
            NSWorkspace.shared.open(result.appendingPathComponent("Review.html"))
        }
    }

    func importPhotoPairs(manifest: URL, kind: PhotoEnhancerKind, completion: @escaping @MainActor (URL) -> Void) {
        perform("Importing photo pairs", clearEvents: true) { [weak self] project in
            let folder = project.projectFolder.appendingPathComponent("photo-datasets/" + UUID().uuidString.lowercased())
            let cancellation = NativeCancellation()
            let value = try await withTaskCancellationHandler {
                try await Task.detached(priority: .utility) {
                    try PhotoEnhancerData.importDataset(manifest: manifest, kind: kind, destination: folder, cancellation: cancellation)
                }.value
            } onCancel: { cancellation.cancel() }
            self?.photoDatasetSummary = value.summary
            completion(folder)
        }
    }

    func trainPhotoEnhancer(dataset: URL, settings: PhotoEnhancerSettings, resume: URL?) {
        let armAudit = datasetAuditArmedForNextRun
        datasetAuditArmedForNextRun = false
        let handler = progressHandler()
        perform("Training photo enhancer", clearEvents: true, training: true, canAudit: true) { [weak self] project in
            self?.datasetAuditActive = armAudit
            let folder = try await project.trainPhotoEnhancer(dataset: dataset, settings: settings, resume: resume,
                                                              auditOnStart: armAudit, progress: handler)
            self?.lastPhotoEnhancerDirectory = folder
        }
    }

    func toggleDatasetAudit() {
        if primaryBusy && canAuditActiveRun, let project {
            let current = generation
            if datasetAuditActive {
                Task { @MainActor [weak self] in
                    await project.stopDatasetAudit()
                    guard let self, self.generation == current else { return }
                    self.datasetAuditActive = false
                    if let dir = self.lastDatasetAuditDirectory {
                        self.datasetAuditStatus = "Audit paused · saved EXRs in \(dir.lastPathComponent)"
                    } else {
                        self.datasetAuditStatus = "Dataset audit stopped."
                    }
                }
            } else {
                Task { @MainActor [weak self] in
                    do {
                        let dir = try await project.startDatasetAudit()
                        guard let self, self.generation == current else { return }
                        self.datasetAuditActive = true
                        self.lastDatasetAuditDirectory = dir
                        self.datasetAuditStatus = "Recording EXRs to \(dir.lastPathComponent) (once per epoch)"
                    } catch {
                        guard let self, self.generation == current else { return }
                        self.errorMessage = error.localizedDescription
                    }
                }
            }
        } else if !busy {
            datasetAuditArmedForNextRun.toggle()
            datasetAuditStatus = datasetAuditArmedForNextRun
                ? "Armed: will record EXRs to a new audit folder once per epoch when training starts."
                : nil
        }
    }

    func savedSyntheticPhotoRecipe() -> SyntheticPhotoRecipe {
        guard let sourceFolder else { return .init() }
        let file = sourceFolder.appendingPathComponent(".loom-factory/synthetic-photo-data/last-recipe.json")
        return (try? JSONDecoder().decode(SyntheticPhotoRecipe.self, from: Data(contentsOf: file))) ?? .init()
    }

    func generateSyntheticPhotoData(_ recipe: SyntheticPhotoRecipe, parent: URL? = nil) {
        guard !busy, snapshot != nil else { return }
        let current = generation
        let handler = progressHandler()
        perform("Generating synthetic photo data", clearEvents: true) { [weak self] project in
            let fresh = try await project.snapshot()
            try recipe.validate()
            let defaultParent = project.projectFolder.appendingPathComponent("synthetic-photo-data", isDirectory: true)
            let chosenParent = (parent ?? defaultParent).resolvingSymlinksInPath().standardizedFileURL
            let sourcePath = project.sourceFolder.path + "/"
            guard !chosenParent.path.hasPrefix(sourcePath) || chosenParent.path.hasPrefix(project.projectFolder.path + "/"),
                  chosenParent != project.sourceFolder else {
                throw LoomError("Export outside the visible source materials, or use the project's .loom-factory data folder.")
            }
            try FileManager.default.createDirectory(at: defaultParent, withIntermediateDirectories: true)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(recipe).write(to: defaultParent.appendingPathComponent("last-recipe.json"), options: .atomic)
            let output = chosenParent.appendingPathComponent("Synthetic Photos-" + UUID().uuidString.lowercased(), isDirectory: true)
            guard let self, self.generation == current else { return }
            self.lastSyntheticPhotoDirectory = output
            let cancellation = NativeCancellation()
            let result = try await withTaskCancellationHandler {
                try await Task.detached(priority: .utility) {
                    try SyntheticPhotoData.generate(images: fresh.images, recipe: recipe, destination: output,
                        sourceRoot: fresh.sourceURL,
                        cancellation: cancellation, progress: { value, message in
                            handler(.init(type: "status", message: message, progress: value))
                        })
                }.value
            } onCancel: { cancellation.cancel() }
            guard self.generation == current else { return }
            self.events.append(.init(type: "summary", message:
                "Generated \(result.pairCount) synthetic pairs from \(result.materialCount) materials. Originals and tags are unchanged. Saved recipe and dataset: \(result.directory.path)"))
        }
    }

    func importClassifier() {
        guard snapshot != nil, !busy else { return }
        let panel = NSOpenPanel()
        panel.title = "Import Classifier"
        panel.message = "Choose an existing Core ML classifier that covers this project’s categories."
        panel.prompt = "Import Classifier"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.treatsFilePackagesAsDirectories = false
        panel.allowedContentTypes = ["mlmodel", "mlpackage", "mlmodelc"].compactMap { UTType(filenameExtension: $0) } + [.folder]
        guard panel.runModal() == .OK, let modelURL = panel.url else { return }
        let current = generation
        perform("Importing Core ML classifier", clearEvents: true) { [weak self] project in
            _ = try await project.importClassifier(from: modelURL)
            guard let self, self.generation == current else { return }
            self.events.append(TrainingEvent(type: "summary", message: "Imported the Core ML classifier into this source project."))
        }
    }

    func categorize() {
        guard !busy, snapshot != nil else { return }
        let current = generation
        let onProgress: @Sendable (Double, String) -> Void = { [weak self] fraction, message in
            Task { @MainActor [weak self] in
                guard let self, self.generation == current else { return }
                self.progress = fraction
                self.activityTitle = message
            }
        }
        perform("Categorizing material folders", clearEvents: true) { [weak self] project in
            // A classifier can tag an uncategorized source folder before that
            // folder has every category required by a deployment package.
            let chosen = try await project.selectedClassifierArtifact()
            let modelURL: URL?
            if let chosen, let path = chosen.coreMLPath {
                modelURL = URL(fileURLWithPath: path, relativeTo: chosen.directory)
            } else {
                modelURL = Bundle.main.url(forResource: "DTTC3", withExtension: "mlmodelc") ??
                    Bundle.main.url(forResource: "DTTC3", withExtension: "mlmodel")
            }
            guard let modelURL else { throw LoomError("The dataset classifier is unavailable. Train or import one in Classifier.") }
            let summary = try await project.categorize(using: modelURL, progress: onProgress)
            guard let self, self.generation == current else { return }
            self.events.append(TrainingEvent(type: "summary", message:
                "Categorized \(summary.folderCount.formatted()) folders with \(summary.predictionCount.formatted()) classifier predictions; reused \(summary.reusedFolderCount.formatted()) existing folder categories."))
            if !summary.unsupportedSizeFolders.isEmpty {
                let names = summary.unsupportedSizeFolders.map(\.lastPathComponent).joined(separator: ", ")
                self.events.append(TrainingEvent(type: "review", message:
                    "No diffuse at a supported native size in \(names). Choose a category manually or supply a qualifying diffuse."))
            }
            if !summary.conflictingFolders.isEmpty {
                let names = summary.conflictingFolders.map { ImageMetadataStore.friendlyName($0.lastPathComponent) }.joined(separator: ", ")
                self.events.append(TrainingEvent(type: "review", message:
                    "Review folders with different existing categories: \(names). Existing tags were preserved."))
            }
        }
    }

    func exportPackage() {
        guard !busy, project != nil else { return }
        let value = settings
        let current = generation
        perform("Exporting Texture Loom", clearEvents: true) { [weak self] project in
            try await project.updateSettings(value)
            let url = try await project.exportPackage(name: value.modelName, version: value.modelVersion)
            guard let self, self.generation == current else { return }
            self.exportedPackage = url
            self.packageNeedsExport = false
            NSWorkspace.shared.activateFileViewerSelecting([url])
        }
    }

    func publishPackage() {
        guard let package = exportedPackage, !busy else { return }
        let repository = settings.huggingFaceRepository.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !repository.isEmpty else { return }
        let current = generation
        let onProgress = progressHandler()
        perform("Publishing Texture Loom", clearEvents: true) { [weak self] project in
            let url = try await project.publishPackage(package: package, repository: repository, progress: onProgress)
            guard let self, self.generation == current else { return }
            self.publishedURL = url
        }
    }

    func publishApprovedModels() {
        guard !busy, project != nil else { return }
        let repository = hubRepository
        let value = settings
        publishedURL = nil
        publishedReviews = []
        publishedReviewStatus = nil
        let current = generation
        let onProgress = progressHandler()
        perform("Publishing Approved Models to HF", clearEvents: true) { [weak self] project in
            // perform cancels the debounced save, including a toggle changed
            // immediately before pressing Push.
            if !value.modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                try await project.updateSettings(value)
            }
            let result = try await project.publishApprovedModels(repository: repository,
                cleanup: value.automaticallyCleanPublishedCheckpoints, progress: onProgress)
            guard let self, self.generation == current else { return }
            self.publishedURL = result.url
            self.publishedReviewStatus = result.cleanupMessage
            guard !value.automaticallyCleanPublishedCheckpoints, !self.diffusePackageSelections.isEmpty else { return }
            do {
                try await self.loadPublishedReviews(project: project, repository: repository)
            } catch {
                guard self.generation == current else { return }
                self.publishedReviewStatus = "Published. Disk review could not finish. \(error.localizedDescription)"
            }
        }
    }

    private func loadPublishedReviews(project: LoomProject, repository: String) async throws {
        let current = generation
        let reviews = try await project.reviewPublishedCheckpoints(repository: repository, progress: progressHandler())
        guard current == generation, repository == hubRepository else { return }
        publishedReviews = reviews
        publishedReviewStatus = reviews.isEmpty ? "No older checkpoints eligible for removal were verified." : nil
    }

    func reviewPublishedCheckpoints() {
        let repository = hubRepository
        publishedReviews = []
        publishedReviewStatus = nil
        perform("Verifying published diffuse models") { [weak self] project in
            try await self?.loadPublishedReviews(project: project, repository: repository)
        }
    }

    func cleanupPublishedCheckpoints(_ review: PublishedCheckpointReview) {
        guard review.repository == hubRepository, publishedReviews.contains(review) else { return }
        let current = generation
        perform("Removing older checkpoints for \(review.name)") { [weak self] project in
            let summary = try await project.cleanupPublishedCheckpoints(review)
            guard let self, self.generation == current else { return }
            self.publishedReviews.removeAll { $0.id == review.id }
            self.publishedReviewStatus = "Removed \(summary.checkpointCount) older checkpoints from \(review.name) (\(summary.formattedSize))."
        }
    }

    var hasSaveableTrainingCheckpoint: Bool {
        isTraining && (lastCheckpointDirectory != nil
            || ((trainingProgress.map { $0.completedSteps > ($0.priorSteps ?? 0) } ?? false)))
    }

    func cancel() {
        if !primaryBusy { cancelTest(); return }
        guard let project else { return }
        if hasSaveableTrainingCheckpoint { saveAndStopTraining(); return }
        operation?.cancel()
        Task { await project.cancelTraining() }
        activityTitle = "Stopping safely…"
    }

    func saveCheckpoint() { requestCheckpoint(stop: false) }

    func saveAndStopTraining() { requestCheckpoint(stop: true) }

    private func requestCheckpoint(stop: Bool) {
        guard let project, busy, isTraining, !checkpointRequestPending else { return }
        checkpointRequestPending = true
        checkpointWillStop = stop
        checkpointStatus = stop ? "Save & Stop queued; finishing the current optimizer update…" : "Checkpoint queued; finishing the current optimizer update…"
        errorMessage = nil
        let current = generation
        let refreshSerial = trainingRefreshSerial
        checkpointOperation = Task { [weak self] in
            do {
                let receipt = try await project.saveTrainingCheckpoint(stopAfterSaving: stop)
                guard let self, self.generation == current else { return false }
                self.lastCheckpointDirectory = receipt.runDirectory
                let result = stop ? (self.isTraining ? "; stopping…" : "; training stopped") : "; training continues"
                self.checkpointStatus = "Saved step \(receipt.completedUpdates.formatted()) at \(Date().formatted(date: .omitted, time: .shortened))\(result)"
                self.checkpointRequestPending = false
                if !stop, let value = try? await project.snapshot(),
                   self.generation == current, self.trainingActionActive, refreshSerial == self.trainingRefreshSerial {
                    await self.adopt(value, restoreSettings: false)
                }
                return true
            } catch {
                guard let self, self.generation == current else { return false }
                self.checkpointRequestPending = false
                self.checkpointStatus = self.isTraining ? "Checkpoint was not saved; training continues." : "The requested checkpoint could not be saved. Check the latest saved version."
                self.errorMessage = error.localizedDescription
                return false
            }
        }
    }

    func waitForTrainingToFinish() async {
        await operation?.value
    }

    /// Quit waits for the save receipt before waiting for the training task.
    /// A failed checkpoint returns promptly and keeps the app and run alive.
    func saveTrainingAndPrepareForTermination() async -> Bool {
        cancelTest()
        await testOperation?.value
        await reviewOperation?.value
        if !isTraining { return await prepareForTermination() }
        if let checkpointOperation, checkpointRequestPending {
            let alreadyStopping = checkpointWillStop
            guard await checkpointOperation.value else { return false }
            if isTraining && !alreadyStopping {
                if !hasSaveableTrainingCheckpoint {
                    cancel()
                    await waitForTrainingToFinish()
                    return !busy && !isTraining
                }
                saveAndStopTraining()
                guard let nextOp = self.checkpointOperation, await nextOp.value else { return false }
            }
            await waitForTrainingToFinish()
            guard !busy, !isTraining else { return false }
            return await prepareForTermination()
        }
        if !hasSaveableTrainingCheckpoint {
            // Stop before update 1 through task cancellation without queuing a save.
            cancel()
            await waitForTrainingToFinish()
            return !busy && !isTraining
        }
        saveAndStopTraining()
        guard let checkpointOperation, await checkpointOperation.value else { return false }
        await waitForTrainingToFinish()
        guard !busy, !isTraining else { return false }
        return await prepareForTermination()
    }

    func revealSource() {
        if let url = snapshot?.sourceURL { NSWorkspace.shared.open(url) }
    }

    func reveal(_ url: URL) { NSWorkspace.shared.activateFileViewerSelecting([url]) }

    private func perform(_ title: String, clearEvents: Bool = false, training: Bool = false,
                         canAudit: Bool = false,
                         onSavedStop: (@MainActor (String) -> Void)? = nil,
                         action: @escaping @MainActor (LoomProject) async throws -> Void) {
        guard let project, !busy else { return }
        saveOperation?.cancel()
        let current = generation
        progressDeliverySerial &+= 1
        adoptionSerial &+= 1
        primaryBusy = true
        isTraining = training
        canAuditActiveRun = canAudit
        datasetAuditActive = false
        trainingRefreshSerial &+= 1
        trainingRefreshOperation?.cancel()
        trainingRefreshOperation = nil
        trainingActionActive = training
        checkpointRequestPending = false; checkpointStatus = nil; lastCheckpointDirectory = nil
        activityTitle = title
        progress = nil
        errorMessage = nil
        if clearEvents {
            events = []; latestTrainingMeasurements = nil
            if !canAudit { datasetAuditStatus = nil }
        }
        trainingProgress = nil
        operation = Task {
            do {
                try Task.checkCancellation()
                try await action(project)
                guard generation == current else { return }
                trainingActionActive = false
                trainingRefreshSerial &+= 1
                trainingRefreshOperation?.cancel()
                trainingRefreshOperation = nil
                do {
                    let value = try await project.snapshot()
                    guard generation == current else { return }
                    await adopt(value, restoreSettings: false)
                } catch {
                    guard generation == current else { return }
                    sourceIssue = "The action completed, but the source folder could not be refreshed: \(error.localizedDescription)"
                    events.append(.init(type: "warning", message: sourceIssue!))
                }
                primaryBusy = false
                isTraining = false
                canAuditActiveRun = false
                if datasetAuditActive, let dir = lastDatasetAuditDirectory {
                    datasetAuditStatus = "Saved EXR audit in \(dir.lastPathComponent)"
                }
                datasetAuditActive = false
                activityTitle = Task.isCancelled ? "Stopped" : "\(title) complete"
                progress = Task.isCancelled ? nil : 1
            } catch {
                guard generation == current else { return }
                trainingActionActive = false
                trainingRefreshSerial &+= 1
                trainingRefreshOperation?.cancel()
                trainingRefreshOperation = nil
                if Task.isCancelled || error is CancellationError || error is TrainingSavedStop {
                    if let stop = error as? TrainingSavedStop { onSavedStop?(stop.runID) }
                    let value = try? await project.snapshot()
                    guard generation == current else { return }
                    if let value { await adopt(value, restoreSettings: false) }
                    guard generation == current else { return }
                    primaryBusy = false
                    isTraining = false
                    canAuditActiveRun = false
                    if datasetAuditActive, let dir = lastDatasetAuditDirectory {
                        datasetAuditStatus = "Saved EXR audit in \(dir.lastPathComponent)"
                    }
                    datasetAuditActive = false
                    activityTitle = error is TrainingSavedStop ? "Checkpoint saved · training stopped" : "Stopped"
                    if error is TrainingSavedStop, let status = checkpointStatus {
                        checkpointStatus = status.replacingOccurrences(of: "; stopping…", with: "; training stopped")
                    }
                    progress = nil
                } else {
                    let failure = error
                    do {
                        let value = try await project.snapshot()
                        guard generation == current else { return }
                        await adopt(value, restoreSettings: false)
                    } catch {
                        guard generation == current else { return }
                        invalidateSnapshot(error)
                    }
                    guard generation == current else { return }
                    fail(failure)
                }
            }
        }
    }

    private func progressHandler() -> @Sendable (TrainingEvent) -> Void {
        let current = generation
        let expectedSerial = progressDeliverySerial &+ 1
        let buffer = FactoryProgressBuffer()
        return { [weak self] event in
            buffer.append(event) { [weak self] batch, measurements in
                guard let self, self.generation == current, self.progressDeliverySerial == expectedSerial else { return }
                self.events.append(contentsOf: batch)
                self.latestTrainingMeasurements = measurements
                if let value = measurements?.trainingProgress { self.trainingProgress = value }
                if self.events.count > 300 { self.events.removeFirst(self.events.count - 300) }
                if self.primaryBusy, self.operation?.isCancelled != true, let latest = batch.last { self.activityTitle = latest.message }
                if self.primaryBusy, let progress = measurements?.progress { self.progress = progress }
                if let auditEvent = batch.last(where: { $0.type == "dataset_audit" }), let project = self.project {
                    self.datasetAuditStatus = auditEvent.message
                    Task { @MainActor [weak self] in
                        if let dir = await project.activeDatasetAuditDirectory(), self?.generation == current {
                            self?.lastDatasetAuditDirectory = dir
                        }
                    }
                }
                if self.trainingActionActive, batch.contains(where: { $0.type == "source_prepared" || $0.type == "checkpoint" }) {
                    self.refreshTrainingSnapshot()
                }
            }
        }
    }

    private func adopt(_ value: ProjectSnapshot, restoreSettings: Bool) async {
        let current = generation
        adoptionSerial &+= 1
        let expectedAdoption = adoptionSerial
        let imagesChanged = snapshot?.images != value.images || snapshot?.sourceURL != value.sourceURL
        let oldIndex = browserIndex
        let existingExport = exportedPackage
        let activeRunID = await project?.activeTrainingRunID
        let prepared = await Task.detached(priority: .userInitiated) {
            (imagesChanged ? FactoryBrowserIndex(snapshot: value) : oldIndex,
             FactorySnapshotFiles(snapshot: value, existingExport: existingExport),
             DiffuseGeneratorVersion.saved(in: value, activeRunID: activeRunID),
             MissingMapsVersion.saved(in: value, activeRunID: activeRunID))
        }.value
        guard generation == current, adoptionSerial == expectedAdoption else { return }
        let previousModels = Set(snapshot?.modelVersions.filter { $0.isActive }.map(\.id) ?? [])
        let currentModels = Set(value.modelVersions.filter { $0.isActive }.map(\.id))
        if snapshot != nil, previousModels != currentModels || snapshot?.modelCoverage != value.modelCoverage ||
            snapshot?.diffusePackageSelections != value.diffusePackageSelections { invalidateExportedPackage() }
        if generatorVersions != prepared.2 {
            generatorVersions = prepared.2
            generatorRuns = prepared.2.compactMap(\.run)
        }
        if missingMapsVersions != prepared.3 {
            missingMapsVersions = prepared.3
            missingMapsRuns = prepared.3.compactMap(\.run)
        }
        comparisonImageRevisions = prepared.1.imageRevisions
        if previewRevisions != prepared.1.imageRevisions { previewRevisions = prepared.1.imageRevisions }
        if imagesChanged {
            browserIndex = prepared.0
            presentationRevision += 1
            browserProjection = nil
            cachedTrainingPlan = nil
            cachedGeneratorPlan = nil
            cachedMissingMapsPlan = nil
        }
        // An unchanged poll must not rebuild the mounted browser and previews.
        if snapshot?.sourceURL != value.sourceURL || snapshot?.settings != value.settings ||
           imagesChanged || snapshot?.datasets != value.datasets || snapshot?.artifacts != value.artifacts ||
           snapshot?.checkpoints != value.checkpoints || snapshot?.modelVersions != value.modelVersions ||
           snapshot?.modelCoverage != value.modelCoverage || snapshot?.closedCategories != value.closedCategories ||
           snapshot?.diffusePackageSelections != value.diffusePackageSelections {
            snapshot = value
            refreshTestOriginalMap()
        }
        sourceIssue = nil
        if restoreSettings { settings = value.settings }
        if !selectedDatasetID.isEmpty, selectedDatasetID != "unassigned",
           !value.datasets.contains(where: { $0.id == selectedDatasetID }) { selectedDatasetID = "" }
        if !materialDatasetID.isEmpty, materialDatasetID != "unassigned",
           !value.datasets.contains(where: { $0.id == materialDatasetID }) { materialDatasetID = "" }
        if modelTestDatasetID == nil || (!value.datasets.contains { $0.id == testDatasetID } &&
            !value.modelVersions.contains { $0.datasetID == testDatasetID }) {
            let version = value.modelVersions.first { $0.map == .depth } ?? value.modelVersions.first
            setModelTestDataset(version?.datasetID ?? value.datasets.first?.id ?? "")
            setModelTestMap(version?.map ?? .depth)
        }
        selectCompletedMapRunIfAvailable()
        selectVisibleImageIfNeeded()
        if exportedPackage == existingExport, !prepared.1.existingExportIsPresent { exportedPackage = nil }
        let chosenFilesNeedAttention = value.modelCoverage.contains { entry in
            entry.status == .unavailable || entry.status == .stale ||
                entry.candidates.first(where: { $0.id == entry.effectiveRunID })?.approvalIsStale == true
        }
        if exportedPackage == nil && !packageNeedsExport && !chosenFilesNeedAttention {
            exportedPackage = prepared.1.exportedPackage
        }
    }

    private func fail(_ error: Error) {
        primaryBusy = false
        isTraining = false
        canAuditActiveRun = false
        datasetAuditActive = false
        progress = nil
        activityTitle = "Action could not finish"
        errorMessage = error.localizedDescription
    }

    private func invalidateSnapshot(_ error: Error) {
        snapshot = nil
        selectedImageID = nil
        selectedMaterialBrowserRowID = nil
        browserIndex = nil; browserProjection = nil; cachedTrainingPlan = nil; cachedClassifierPlan = nil
        sourceIssue = error.localizedDescription
    }

}
