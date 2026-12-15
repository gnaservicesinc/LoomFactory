import Foundation
import LoomNative

public struct ClassifierSettings: Codable, Sendable, Equatable {
    // Keep the recorded architecture on old reports, but migrate editable
    // preferences and any copied settings before starting a new run.
    public private(set) var network: ClassifierNetwork = .textureCNN
    var forTraining: Self {
        var copy = self
        copy.network = .textureCNN
        return copy
    }

    public var epochs = 50
    public var batchSize = 16
    public var learningRate = 0.002
    public var weightDecay = 0.01
    public var imageSize = 128
    public var width = 16
    public var views = 4
    public var transform = true
    public var balance = true
    public var validationPercent = 20
    public var patience = 12
    public var seed = 42

    public init() {}

    public var validationIssue: String? {
        guard (1...10000).contains(epochs), (1...128).contains(batchSize) else {
            return "Use 1–10,000 epochs and 1–128 images per batch."
        }
        guard (0.0000001...1).contains(learningRate), (0...1).contains(weightDecay) else {
            return "Use a learning rate from 0.0000001 to 1 and weight decay from 0 to 1."
        }
        guard [64, 128, 192, 256].contains(imageSize), [8, 16, 32].contains(width) else {
            return "Choose a supported image size and network width."
        }
        guard (1...32).contains(views), (0...50).contains(validationPercent),
              (0...10000).contains(patience), seed >= 0 else {
            return "Use 1–32 views, 0–50% validation, patience from 0 to 10,000 and a nonnegative seed."
        }
        return nil
    }
}

struct ClassifierSample: Sendable, Equatable {
    let folder: URL
    let file: URL
    let imageID: String
    let category: String
    let categoryID: String
    let width: Int
    let height: Int
}

typealias ClassifierExample = (sample: ClassifierSample, label: Int, view: Int)

struct ClassifierSources {
    var samples = [ClassifierSample]()
    var skipped = [URL]()

    init(images: [SourceImage], require1K: Bool) {
        let groups = Dictionary(grouping: images.filter { !$0.ignored }) {
            $0.url.deletingLastPathComponent().standardizedFileURL
        }
        for folder in groups.keys.sorted(by: { $0.path < $1.path }) {
            let members = groups[folder]!
            let tags = Dictionary(grouping: members.compactMap(\.category), by: ImageMetadataStore.categoryID)
            guard tags.count == 1, let id = tags.keys.first, let category = tags[id]?.sorted().first,
                  !category.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                skipped.append(folder)
                continue
            }
            // Keep the existing native 1K export contract. Training can also
            // use another tagged diffuse resolution when no 1K file exists.
            let candidates = members.filter {
                $0.role == .diffuse && $0.category.map(ImageMetadataStore.categoryID) == id &&
                $0.width > 0 && $0.height > 0 && (!require1K || ($0.width == 1024 && $0.height == 1024))
            }
            guard let image = candidates.min(by: {
                let left = abs($0.width - 1024) + abs($0.height - 1024)
                let right = abs($1.width - 1024) + abs($1.height - 1024)
                return left == right ? $0.url.path < $1.url.path : left < right
            }) else { skipped.append(folder); continue }
            samples.append(ClassifierSample(folder: folder, file: image.url, imageID: image.id,
                category: category, categoryID: id, width: image.width, height: image.height))
        }
    }
}

public struct ClassifierCategory: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let training: Int
    public let validation: Int
}

public struct ClassifierDataPlan: Sendable {
    public let categories: [ClassifierCategory]
    public let skippedFolders: [URL]
    public let exportCount: Int
    public let examplesPerEpoch: Int
    public var trainingCount: Int { training.count }
    public var validationCount: Int { validation.count }
    let training: [ClassifierSample]
    let validation: [ClassifierSample]
    let examplesByCategory: [Int]

    public init(images: [SourceImage], settings: ClassifierSettings) {
        let source = ClassifierSources(images: images, require1K: false)
        skippedFolders = source.skipped
        exportCount = source.samples.count { $0.width == 1024 && $0.height == 1024 }
        let groups = Dictionary(grouping: source.samples, by: \.categoryID)
        var categories = [ClassifierCategory]()
        var train = [ClassifierSample](), heldOut = [ClassifierSample]()
        var random = FactoryRandom(seed: UInt64(clamping: settings.seed))
        let fraction = Double(min(50, max(0, settings.validationPercent))) / 100
        for id in groups.keys.sorted() {
            let samples = groups[id]!.shuffled(using: &random)
            let count = fraction == 0 ? 0 : min(samples.count - 1, max(1, Int((fraction * Double(samples.count)).rounded())))
            categories.append(.init(id: id, name: samples[0].category, training: samples.count - count, validation: count))
            train += samples.dropFirst(count)
            heldOut += samples.prefix(count)
        }
        self.categories = categories
        training = train
        validation = heldOut
        // Oversample rare categories, capping repeats in severely skewed corpora.
        let largest = categories.map(\.training).max() ?? 0
        let views = min(32, max(1, settings.views))
        examplesByCategory = categories.map { (settings.balance ? min(largest, $0.training * 8) : $0.training) * views }
        examplesPerEpoch = examplesByCategory.reduce(0, +)
    }

    func epoch(using random: inout FactoryRandom, views: Int) -> [ClassifierExample] {
        var examples = [ClassifierExample]()
        var start = 0
        for (label, category) in categories.enumerated() {
            let materials = training[start..<(start + category.training)].shuffled(using: &random)
            for i in 0..<examplesByCategory[label] {
                examples.append((materials[i % materials.count], label, (i / materials.count) % views))
            }
            start += category.training
        }
        examples.shuffle(using: &random)
        return examples
    }
}

public struct ClassifierReport: Codable, Sendable, Equatable {
    public let settings: ClassifierSettings
    public let categories: [ClassifierCategory]
    public let completedEpochs: Int
    public let savedEpoch: Int
    public let trainingAccuracy: Double
    public let validationLoss: Double?
    public let correctByCategory: [String: Int]
    public var validationAccuracy: Double? {
        let total = categories.reduce(0) { $0 + $1.validation }
        return total == 0 ? nil : Double(correctByCategory.values.reduce(0, +)) / Double(total)
    }
}
