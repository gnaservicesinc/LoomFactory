import CryptoKit
import Foundation

public struct TrainingResolutionPlan: Identifiable, Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let sourceImageCount: Int
    public let sourceMaterialCount: Int
    public let eligiblePairCount: Int
    public let trainingPairCount: Int
    public let validationPairCount: Int
    public let visitsPerEpoch: Int
    public var id: String { "\(width)x\(height)" }
    public var displayName: String { "\(width.formatted()) × \(height.formatted())" }
    public var totalPairCount: Int { trainingPairCount + validationPairCount }
    public var excludedPairCount: Int { eligiblePairCount - totalPairCount }
}

enum TrainingSelectionMath {
    static func selectSourceResolutions<T>(items: [T], levels: Int,
                                           folder: (T) -> URL,
                                           dimensions: (T) -> (width: Int, height: Int)) -> [T] {
        guard levels > 0 else { return items }
        let groups = Dictionary(grouping: items) { folder($0).standardizedFileURL }
        let factor = 1 << (min(levels, 5) - 1)
        let maximumDimensions = groups.mapValues { group in
            let base = group.map {
                let d = dimensions($0)
                return min(d.width, d.height)
            }.min() ?? 0
            let (maximum, overflow) = base.multipliedReportingOverflow(by: factor)
            return overflow ? Int.max : maximum
        }
        // Only choose originals already present in the current scan.
        // Trainers take exact native crops from those originals at imageSize.
        return items.filter { item in
            let key = folder(item).standardizedFileURL
            let d = dimensions(item)
            return min(d.width, d.height) <= (maximumDimensions[key] ?? 0)
        }
    }

    static func splitByMaterialFolder<T>(items: [T], sourceFolder: URL?,
                                         validationFraction: Double, validationSeed: Int,
                                         folder: (T) -> URL) -> (training: [T], validation: [T], trainingMaterials: Int, validationMaterials: Int) {
        let groups = Dictionary(grouping: items) { folder($0).standardizedFileURL }
        let root = sourceFolder?.standardizedFileURL.path
        let ordered = groups.keys.sorted { left, right in
            func key(_ folderURL: URL) -> String {
                let relative: String
                if let root, folderURL.path.hasPrefix(root + "/") {
                    relative = String(folderURL.path.dropFirst(root.count + 1))
                } else {
                    relative = folderURL.lastPathComponent
                }
                return SHA256.hash(data: Data("\(validationSeed)|\(relative)".utf8)).map { String(format: "%02x", $0) }.joined()
            }
            let a = key(left), b = key(right)
            return a == b ? left.path < right.path : a < b
        }
        let heldOutCount = validationFraction > 0 && ordered.count > 1
            ? min(ordered.count - 1, max(1, Int((Double(ordered.count) * validationFraction).rounded()))) : 0
        let heldOut = Set(ordered.prefix(heldOutCount))
        let validation = items.filter { heldOut.contains(folder($0).standardizedFileURL) }
        let training = items.filter { !heldOut.contains(folder($0).standardizedFileURL) }
        return (training, validation, groups.count - heldOut.count, heldOut.count)
    }

    static func visitsPerEpoch(width: Int, height: Int, imageSize: Int, highResMultiplier: Int,
                               visitsPerResolution: [String: Int] = [:]) -> Int {
        let key = "\(width)x\(height)"
        if let explicit = visitsPerResolution[key] {
            return max(0, explicit)
        }
        guard highResMultiplier > 1,
              width > imageSize || height > imageSize else { return 1 }
        return highResMultiplier
    }

    static func resolutionBreakdown<T>(sourceImages: [SourceImage], eligible: [T], training: [T], validation: [T],
                                       imageSize: Int = 0, highResMultiplier: Int = 1,
                                       visitsPerResolution: [String: Int] = [:],
                                       dimensions: (T) -> (width: Int, height: Int)) -> [TrainingResolutionPlan] {
        func sourceKey(_ image: SourceImage) -> String { "\(image.width)x\(image.height)" }
        func itemKey(_ item: T) -> String {
            let d = dimensions(item)
            return "\(d.width)x\(d.height)"
        }
        let uniqueSources = Dictionary(grouping: sourceImages) { $0.url.standardizedFileURL }.values.compactMap(\.first)
        let sourceGrids = Dictionary(grouping: uniqueSources, by: sourceKey)
        let eligibleGrids = Dictionary(grouping: eligible, by: itemKey)
        let trainingGrids = Dictionary(grouping: training, by: itemKey)
        let validationGrids = Dictionary(grouping: validation, by: itemKey)
        return sourceGrids.map { key, images in
            let first = images[0]
            let trainCount = trainingGrids[key]?.count ?? 0
            let perItem = imageSize > 0
                ? visitsPerEpoch(width: first.width, height: first.height, imageSize: imageSize,
                                 highResMultiplier: highResMultiplier, visitsPerResolution: visitsPerResolution)
                : 1
            return TrainingResolutionPlan(width: first.width, height: first.height,
                sourceImageCount: images.count,
                sourceMaterialCount: Set(images.map { $0.url.deletingLastPathComponent().standardizedFileURL }).count,
                eligiblePairCount: eligibleGrids[key]?.count ?? 0,
                trainingPairCount: trainCount,
                validationPairCount: validationGrids[key]?.count ?? 0,
                visitsPerEpoch: trainCount * perItem)
        }.sorted {
            let left = min($0.width, $0.height), right = min($1.width, $1.height)
            if left != right { return left < right }
            return $0.width == $1.width ? $0.height < $1.height : $0.width < $1.width
        }
    }

    static func plannedVisits(_ count: Int, epochs: Int) -> Int {
        guard count > 0, epochs > 0 else { return 0 }
        let (total, overflow) = count.multipliedReportingOverflow(by: epochs)
        return overflow ? Int.max : total
    }
}

public struct TrainingDataPlan: Sendable {
    /// All current files tagged into this category, including ignored and
    /// unpaired files. These counts come from the current source scan.
    public let sourceImageCount: Int
    public let sourceMaterialCount: Int
    public let ignoredSourceImageCount: Int
    public let eligiblePairCount: Int
    public let eligibleMaterialCount: Int
    public let trainingPairCount: Int
    public let validationPairCount: Int
    public let trainingMaterialCount: Int
    public let validationMaterialCount: Int
    public var totalPairCount: Int { trainingPairCount + validationPairCount }
    public var excludedPairCount: Int { eligiblePairCount - totalPairCount }
    public var unavailableMaterialCount: Int { sourceMaterialCount - trainingMaterialCount - validationMaterialCount }
    public let batchesPerEpoch: Int
    public let totalBatches: Int
    public let epochTrainingVisits: Int
    public let epochValidationVisits: Int
    public let trainingSampleVisits: Int
    public let validationSampleVisits: Int
    public let optimizerStepsPerEpoch: Int
    public let totalOptimizerUpdates: Int
    public let resolutions: [TrainingResolutionPlan]
    let training: [TrainingPair]
    let validation: [TrainingPair]
    /// Actual whole-material holdouts selected by this plan. Review tools use
    /// these paths rather than independently reconstructing the split.
    public var validationInputs: [URL] { validation.map { $0.input.url } }

    static func visitsPerEpoch(for pair: TrainingPair, imageSize: Int, highResMultiplier: Int,
                               visitsPerResolution: [String: Int] = [:]) -> Int {
        TrainingSelectionMath.visitsPerEpoch(width: pair.input.width, height: pair.input.height,
            imageSize: imageSize, highResMultiplier: highResMultiplier, visitsPerResolution: visitsPerResolution)
    }

    init(pairs: [TrainingPair], settings: TrainingSettings, sourceFolder: URL,
         sourceImages: [SourceImage]? = nil, eligiblePairs: [TrainingPair]? = nil) {
        let eligible = eligiblePairs ?? pairs
        let sources = sourceImages ?? eligible.flatMap { [$0.input, $0.target] }
        let uniqueSources = Dictionary(grouping: sources) { $0.url.standardizedFileURL }.values.compactMap(\.first)
        sourceImageCount = uniqueSources.count
        sourceMaterialCount = Set(uniqueSources.map { $0.url.deletingLastPathComponent().standardizedFileURL }).count
        ignoredSourceImageCount = uniqueSources.filter(\.ignored).count
        eligiblePairCount = eligible.count
        eligibleMaterialCount = Set(eligible.map { $0.input.url.deletingLastPathComponent().standardizedFileURL }).count
        // Apply exposure exclusions after the resolution ceiling (so skipping the
        // lowest tier cannot move it), but before choosing held-out folders.
        let active = pairs.filter {
            Self.visitsPerEpoch(for: $0, imageSize: settings.imageSize,
                highResMultiplier: settings.cropsPerHighResImage, visitsPerResolution: settings.visitsPerResolution) > 0
        }
        let split = TrainingSelectionMath.splitByMaterialFolder(items: active, sourceFolder: sourceFolder,
            validationFraction: settings.validationFraction, validationSeed: settings.validationSeed,
            folder: { $0.input.url.deletingLastPathComponent() })
        validation = split.validation
        training = split.training
        trainingPairCount = training.count; validationPairCount = validation.count
        validationMaterialCount = split.validationMaterials; trainingMaterialCount = split.trainingMaterials
        let trainVisits = training.reduce(0) {
            $0 + Self.visitsPerEpoch(for: $1, imageSize: settings.imageSize,
                highResMultiplier: settings.cropsPerHighResImage, visitsPerResolution: settings.visitsPerResolution)
        }
        let valVisits = validation.reduce(0) {
            $0 + factoryValidationCrops(width: $1.input.width, height: $1.input.height,
                size: settings.imageSize, count: settings.validationCropsPerImage, spreadSingleAxis: true).count
        }
        epochTrainingVisits = trainVisits
        epochValidationVisits = valVisits
        batchesPerEpoch = settings.batchesPerEpoch(pairCount: trainVisits)
        optimizerStepsPerEpoch = settings.optimizerStepsPerEpoch(pairCount: trainVisits)
        totalBatches = TrainingSelectionMath.plannedVisits(batchesPerEpoch, epochs: settings.epochs)
        totalOptimizerUpdates = TrainingSelectionMath.plannedVisits(optimizerStepsPerEpoch, epochs: settings.epochs)
        trainingSampleVisits = TrainingSelectionMath.plannedVisits(trainVisits, epochs: settings.epochs)
        validationSampleVisits = TrainingSelectionMath.plannedVisits(valVisits, epochs: settings.epochs)

        resolutions = TrainingSelectionMath.resolutionBreakdown(sourceImages: uniqueSources,
            eligible: eligible, training: training, validation: validation,
            imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage,
            visitsPerResolution: settings.visitsPerResolution,
            dimensions: { ($0.input.width, $0.input.height) })
    }
}

extension ProjectSnapshot {
    public func trainingPlan(datasetID: String, map: MapRole, settings: TrainingSettings) throws -> TrainingDataPlan? {
        guard let dataset = datasets.first(where: { $0.id == datasetID }) else { return nil }
        if let issue = settings.validationIssue { throw LoomError(issue) }
        let eligible = try TrainingPairSelector.select(images: images, dataset: dataset.name, map: map, size: settings.imageSize)
        let selected = TrainingPairSelector.selectSourceResolutions(pairs: eligible, levels: settings.sourceResolutionLevels)
        return TrainingDataPlan(pairs: selected, settings: settings, sourceFolder: sourceURL,
                                sourceImages: images.filter { $0.category == dataset.name && !$0.excludedTrainers.contains(.pbr) },
                                eligiblePairs: eligible)
    }
}
