import Foundation

public enum MapRole: String, Codable, CaseIterable, Sendable, Identifiable {
    case diffuse, depth, bump, roughness, normal, unknown
    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .diffuse: "Diffuse"
        case .depth: "Depth"
        case .bump: "Bump"
        case .roughness: "Roughness"
        case .normal: "Normal"
        case .unknown: "Choose map type"
        }
    }
    public static var targets: [MapRole] { [.depth, .roughness, .normal] }
}

public enum TrainingModelType: String, Codable, CaseIterable, Sendable, Identifiable, Hashable {
    case pbr = "pbr"
    case diffuseGenerator = "diffuse_generator"
    case missingMaps = "missing_maps"
    case classifier = "classifier"

    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .pbr: "PBR"
        case .diffuseGenerator: "Diffuse Gen"
        case .missingMaps: "Missing Maps"
        case .classifier: "Classifier"
        }
    }
}

public struct ProjectSettings: Codable, Sendable, Equatable {
    public var modelName: String
    public var modelVersion: String
    public var huggingFaceRepository: String
    private var cleanupAfterPublish: Bool?
    public var automaticallyCleanPublishedCheckpoints: Bool {
        get { cleanupAfterPublish ?? true }
        set { cleanupAfterPublish = newValue }
    }
    public var training: TrainingSettings
    // Optional storage keeps projects from before each tab readable.
    private var classifierSettings: ClassifierSettings?
    public var classifier: ClassifierSettings {
        get { classifierSettings?.forTraining ?? .init() }
        set { classifierSettings = newValue.forTraining }
    }
    private var diffuseGeneratorSettings: DiffuseGeneratorSettings?
    public var diffuseGenerator: DiffuseGeneratorSettings {
        get { diffuseGeneratorSettings ?? .seeded(from: training) }
        set { diffuseGeneratorSettings = newValue }
    }
    private var missingMapsSettings: MissingMapsSettings?
    public var missingMaps: MissingMapsSettings {
        get { missingMapsSettings ?? .seeded(from: training) }
        set { missingMapsSettings = newValue }
    }
    public init(modelName: String = "Texture Loom", modelVersion: String = "1.0.0",
                huggingFaceRepository: String = NativeHubPublisher.officialRepository, training: TrainingSettings = .init()) {
        self.modelName = modelName; self.modelVersion = modelVersion
        self.huggingFaceRepository = huggingFaceRepository; self.training = training
    }
}

public struct SourceImage: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public let url: URL
    public let displayName: String
    public var role: MapRole
    public var category: String?
    public var verified: Bool
    public var note: String
    public var ignored: Bool
    public let pairingKey: String
    public let width: Int
    public let height: Int
    public let normalConvention: String?
    public var mapTypeInference: MapTypeInference?
    public var excludedTrainers: Set<TrainingModelType>
    public var dimensions: String { "\(width) × \(height)" }
    public init(id: String, url: URL, displayName: String, role: MapRole, category: String?,
                verified: Bool, note: String, pairingKey: String, width: Int, height: Int, normalConvention: String? = nil,
                ignored: Bool = false, mapTypeInference: MapTypeInference? = nil,
                excludedTrainers: Set<TrainingModelType> = []) {
        self.id = id; self.url = url; self.displayName = displayName; self.role = role
        self.category = category; self.verified = verified; self.note = note
        self.pairingKey = pairingKey; self.width = width; self.height = height
        self.normalConvention = normalConvention
        self.ignored = ignored
        self.mapTypeInference = mapTypeInference
        self.excludedTrainers = excludedTrainers
    }
}

public struct DatasetCategory: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let imageCount: Int
    public let verifiedCount: Int
    public let pairCounts: [String: Int]
    public init(id: String, name: String, imageCount: Int, verifiedCount: Int, pairCounts: [String: Int]) {
        self.id = id; self.name = name; self.imageCount = imageCount
        self.verifiedCount = verifiedCount; self.pairCounts = pairCounts
    }
}

public struct ModelArtifact: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public let kind: String
    public let datasetID: String?
    public let datasetName: String?
    public let map: MapRole?
    public let directory: URL
    public let createdAt: Date
    public let epochs: Int
    public let loss: Double?
    public let coreMLPath: String?
    public let weightsPath: String?
    public let architecture: String
    public let classifierReport: ClassifierReport?
    public init(id: String, kind: String, datasetID: String?, datasetName: String?, map: MapRole?,
                directory: URL, createdAt: Date = .now, epochs: Int, loss: Double?,
                coreMLPath: String?, weightsPath: String?, architecture: String, classifierReport: ClassifierReport? = nil) {
        self.id = id; self.kind = kind; self.datasetID = datasetID; self.datasetName = datasetName
        self.map = map; self.directory = directory; self.createdAt = createdAt
        self.epochs = epochs; self.loss = loss; self.coreMLPath = coreMLPath
        self.weightsPath = weightsPath; self.architecture = architecture
        self.classifierReport = classifierReport
    }
}

public struct ProjectSnapshot: Sendable {
    public let sourceURL: URL
    public let projectID: String
    public let settings: ProjectSettings
    public let images: [SourceImage]
    public let datasets: [DatasetCategory]
    public let artifacts: [ModelArtifact]
    public let checkpoints: [TrainingCheckpoint]
    public let modelVersions: [ModelVersion]
    public let modelCoverage: [ModelCoverageEntry]
    public let closedCategories: [ClosedCategory]
    public let diffusePackageSelections: [DiffusePackageSelection]
    public init(sourceURL: URL, projectID: String, settings: ProjectSettings,
                images: [SourceImage], datasets: [DatasetCategory], artifacts: [ModelArtifact], checkpoints: [TrainingCheckpoint] = [],
                modelVersions: [ModelVersion] = [], modelCoverage: [ModelCoverageEntry] = [], closedCategories: [ClosedCategory] = [],
                diffusePackageSelections: [DiffusePackageSelection] = []) {
        self.sourceURL = sourceURL; self.projectID = projectID; self.settings = settings
        self.images = images; self.datasets = datasets; self.artifacts = artifacts
        self.checkpoints = checkpoints
        self.modelVersions = modelVersions
        self.modelCoverage = modelCoverage
        self.closedCategories = closedCategories
        self.diffusePackageSelections = diffusePackageSelections
    }
    public func eligiblePairCount(datasetID: String, map: MapRole, imageSize: Int) -> Int {
        guard let dataset = datasets.first(where: { $0.id == datasetID }) else { return 0 }
        return (try? TrainingPairSelector.select(images: images, dataset: dataset.name, map: map, size: imageSize).count) ?? 0
    }
}

public struct TrainingEvent: Sendable {
    public let type: String
    public let message: String
    public let progress: Double?
    public let epoch: Int?
    public let loss: Double?
    public let validationLoss: Double?
    public let learningRate: Double?
    public let stepLoss: Double?
    public let rollingLoss: Double?
    public let update: Int?
    public let totalUpdates: Int?
    public let parameterCount: Int?
    public let effectiveBatchSize: Int?
    public let gradientNorm: Double?
    public let gradientClipThreshold: Double?
    public let trainingProgress: TrainingProgress?
    public let cycleTiming: TrainingCycleTiming?
    public init(type: String, message: String, progress: Double? = nil, epoch: Int? = nil, loss: Double? = nil,
                validationLoss: Double? = nil, learningRate: Double? = nil,
                stepLoss: Double? = nil, rollingLoss: Double? = nil,
                update: Int? = nil, totalUpdates: Int? = nil,
                parameterCount: Int? = nil, effectiveBatchSize: Int? = nil,
                gradientNorm: Double? = nil, gradientClipThreshold: Double? = nil,
                trainingProgress: TrainingProgress? = nil, cycleTiming: TrainingCycleTiming? = nil) {
        self.type = type; self.message = message; self.progress = progress; self.epoch = epoch; self.loss = loss
        self.validationLoss = validationLoss; self.learningRate = learningRate
        self.stepLoss = stepLoss; self.rollingLoss = rollingLoss
        self.update = update
        self.totalUpdates = totalUpdates; self.parameterCount = parameterCount; self.effectiveBatchSize = effectiveBatchSize
        self.gradientNorm = gradientNorm; self.gradientClipThreshold = gradientClipThreshold
        self.trainingProgress = trainingProgress; self.cycleTiming = cycleTiming
    }

    func reporting(_ progress: TrainingProgress) -> TrainingEvent {
        TrainingEvent(type: type, message: message, progress: self.progress, epoch: epoch, loss: loss,
            validationLoss: validationLoss, learningRate: learningRate,
            stepLoss: stepLoss, rollingLoss: rollingLoss,
            update: update, totalUpdates: totalUpdates,
            parameterCount: parameterCount, effectiveBatchSize: effectiveBatchSize,
            gradientNorm: gradientNorm, gradientClipThreshold: gradientClipThreshold,
            trainingProgress: progress, cycleTiming: cycleTiming)
    }
}

public struct LoomError: Error, LocalizedError, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}
