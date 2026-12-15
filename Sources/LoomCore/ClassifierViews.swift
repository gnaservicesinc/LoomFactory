import CoreML
import CoreVideo
import Foundation
import LoomNative

struct ClassifierTransform {
    let side: Int
    let x: Int
    let y: Int
    let turns: Int
    let mirror: Bool

    init(size: Int, transform: Bool, random: inout FactoryRandom) {
        side = Int.random(in: size...size * 2, using: &random)
        x = Int.random(in: 0...(side - size), using: &random)
        y = Int.random(in: 0...(side - size), using: &random)
        turns = transform ? Int.random(in: 0..<4, using: &random) : 0
        mirror = transform && Bool.random(using: &random)
    }
}

/// Cache disposable RGB thumbnails or Vision features. The full frame uses the same
/// ImageIO, orientation and sRGB drawing path as Factory categorization.
final class ClassifierViews {
    let size: Int
    private let cache = NSCache<NSString, MLMultiArray>()

    init(size: Int) {
        self.size = size
        cache.totalCostLimit = 512 * 1024 * 1024
    }

    private var features = [URL: [[Float]]]()

    // Extract once per distinct view in this run. The encoder is frozen, so
    // every optimization step can reuse its feature vectors in memory.
    func prepareFeatures(model: NativeClassifier, plan: ClassifierDataPlan, settings: ClassifierSettings,
                         stage: URL, cancellation: NativeCancellation,
                         progress: @Sendable (TrainingEvent) -> Void) throws {
        let source = stage.appendingPathComponent("encoder.mlmodel")
        try model.writeVisionEncoder(to: source)
        defer { try? FileManager.default.removeItem(at: source) }
        let compiled = try MLModel.compileModel(at: source)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let encoder = try MLModel(contentsOf: compiled)
        var random = FactoryRandom(seed: UInt64(settings.seed))
        let total = plan.trainingCount * settings.views + plan.validationCount
        var completed = 0
        for (index, sample) in (plan.training + plan.validation).enumerated() {
            let count = index < plan.trainingCount ? settings.views : 1
            for view in 0..<count {
                try cancellation.check()
                let crop = view > 0 ? ClassifierTransform(size: size, transform: settings.transform, random: &random) : nil
                let values: [Float] = try autoreleasepool {
                    let pixels = try classifierPixelBuffer(sample.file, width: size, height: size,
                        format: kCVPixelFormatType_32BGRA, view: crop)
                    let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pixels)])
                    let output = try encoder.prediction(from: input)
                    guard let tensor = output.featureValue(for: "features")?.multiArrayValue,
                          tensor.dataType == .float32, tensor.count == model.inputCount else {
                        throw LoomError("Vision did not return the expected 768 image features.")
                    }
                    return tensor.withUnsafeBufferPointer(ofType: Float.self) { Array($0) }
                }
                features[sample.file, default: []].append(values)
                completed += 1
                progress(.init(type: "features", message: "Preparing Vision features · \(completed) of \(total)",
                               progress: 0.25 * Double(completed) / Double(total)))
            }
        }
    }

    func append(_ file: URL, view: Int, transform: Bool, random: inout FactoryRandom, to inputs: inout [Float]) throws {
        if let vectors = features[file] {
            inputs.append(contentsOf: vectors[view])
            return
        }
        let crop = view > 0
        let side = crop ? 2 * size : size
        let key = "\(side):\(file.path)" as NSString
        let tensor: MLMultiArray
        if let cached = cache.object(forKey: key) { tensor = cached }
        else {
            tensor = try autoreleasepool { try classifierTensor(file, width: side, height: side) }
            cache.setObject(tensor, forKey: key, cost: tensor.count * MemoryLayout<Float>.size)
        }
        let x = crop ? Int.random(in: 0...size, using: &random) : 0
        let y = crop ? Int.random(in: 0...size, using: &random) : 0
        let orientation = transform ? Int.random(in: 0..<8, using: &random) : 0
        let swap = orientation & 4 != 0
        let dx = (swap ? side : 1) * (orientation & 1 == 0 ? 1 : -1)
        let dy = (swap ? 1 : side) * (orientation & 2 == 0 ? 1 : -1)
        let origin = y * side + x - (min(0, dx) + min(0, dy)) * (size - 1)
        tensor.withUnsafeBufferPointer(ofType: Float.self) { source in
            if orientation == 0, !crop { inputs.append(contentsOf: source); return }
            for channel in 0..<3 {
                for row in 0..<size {
                    let start = channel * side * side + origin + row * dy
                    for col in 0..<size { inputs.append(source[start + col * dx]) }
                }
            }
        }
    }
}
