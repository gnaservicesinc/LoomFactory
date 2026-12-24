import CoreML
import Foundation
import LoomNative

/// The V3 and V4 encoders are fixed. Retain only one response vector per
/// orientation. Fit the normalization exclusively on the training partition.
final class TextureStatisticsTraining {
    struct Key: Hashable {
        let file: URL
        let orientation: Int
    }

    private let model: NativeClassifier
    private let encoder: MLModel
    private let decay: Float
    private var cache = [Key: [Float]]()
    private var center: [Float]
    private var scale: [Float]
    private var parameters: [Float]
    private var gradient: [Float]
    private var first: [Float]
    private var second: [Float]
    private var pending = 0
    private(set) var updates = 0
    private let count: Int
    private var bias: Int { count * model.labels.count }

    init(model: NativeClassifier, weightDecay: Double, training: [ClassifierSample],
         cancellation: NativeCancellation, progress: @Sendable (TrainingEvent) -> Void) throws {
        self.model = model
        count = model.featureCount
        decay = Float(weightDecay)
        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: temporary) }
        try model.exportStatistics(to: temporary)
        let compiled = try MLModel.compileModel(at: temporary)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        encoder = try MLModel(contentsOf: compiled, configuration: config)
        center = Array(repeating: 0, count: count)
        scale = center
        parameters = Array(repeating: 0, count: (count + 1) * model.labels.count)
        gradient = parameters
        first = parameters
        second = parameters

        for (index, sample) in training.enumerated() {
            try cancellation.check()
            progress(.init(type: "status", message: "Measuring texture features on training material \(index + 1) of \(training.count)"))
            let row = try autoreleasepool {
                let field = try ClassifierField(file: sample.file, minimum: model.size, cancellation: cancellation)
                return try features(Key(file: sample.file, orientation: 0), field)
            }
            // Welford's online variance keeps faint high-frequency responses.
            for j in row.indices {
                let delta = row[j] - center[j]
                center[j] += delta / Float(index + 1)
                scale[j] += delta * (row[j] - center[j])
            }
        }
        for j in scale.indices {
            scale[j] = 0.6 / max(0.00001, sqrt(max(0, scale[j]) / Float(training.count)))
        }
    }

    func cached(_ file: URL, _ orientation: Int) -> Bool {
        cache[Key(file: file, orientation: orientation)] != nil
    }

    func features(_ key: Key, _ field: ClassifierField?) throws -> [Float] {
        if let values = cache[key] { return values }
        guard let field else { throw LoomError("A requested texture view was not prepared.") }
        let input = try MLDictionaryFeatureProvider(dictionary: ["native_rgb": MLFeatureValue(multiArray: field.tensor())])
        guard let array = try encoder.prediction(from: input).featureValue(for: "features")?.multiArrayValue,
              array.count == count else { throw LoomError("Core ML returned an incompatible texture descriptor.") }
        let values = (0..<count).map { array[$0].floatValue }
        guard values.allSatisfy(\.isFinite) else { throw LoomError("A texture response was not finite.") }
        cache[key] = values
        return values
    }

    func run(file: URL, orientation: Int, field: ClassifierField?, label: Int?, batchCount: Int) throws
        -> (probabilities: [Float], loss: Double?) {
        let raw = try features(Key(file: file, orientation: orientation), field)
        let input = raw.indices.map { tanh((raw[$0] - center[$0]) * scale[$0]) }
        var logits = [Float]()
        for c in model.labels.indices {
            var value = parameters[bias + c]
            for j in input.indices { value += parameters[c * count + j] * input[j] }
            logits.append(value)
        }
        guard logits.allSatisfy(\.isFinite) else { throw LoomError("The classifier scores were not finite.") }
        let maximum = logits.max()!
        let numerators = logits.map { exp($0 - maximum) }
        let sum = numerators.reduce(0, +)
        let probabilities = numerators.map { $0 / sum }
        guard let label else { return (probabilities, nil) }
        for c in model.labels.indices {
            let d = (probabilities[c] - (c == label ? 1 : 0)) / Float(batchCount)
            gradient[bias + c] += d
            for j in input.indices { gradient[c * count + j] += d * input[j] }
        }
        pending += 1
        return (probabilities, Double(log(sum) + maximum - logits[label]))
    }

    func apply(learningRate: Double) throws {
        guard pending > 0 else { throw LoomError("The classifier batch is empty.") }
        let lr = Float(learningRate)
        let mCorrection = 1 - pow(Float(0.9), Float(updates + 1))
        let vCorrection = 1 - pow(Float(0.999), Float(updates + 1))
        let offset = bias
        for j in parameters.indices {
            let g = gradient[j]
            first[j] = 0.9 * first[j] + 0.1 * g
            second[j] = 0.999 * second[j] + 0.001 * g * g
            let update = (first[j] / mCorrection) / (sqrt(second[j] / vCorrection) + 1e-8)
            if j < offset { parameters[j] *= 1 - lr * decay }
            parameters[j] -= lr * update
            gradient[j] = 0
        }
        guard parameters.allSatisfy(\.isFinite) else { throw LoomError("The classifier update was not finite.") }
        pending = 0
        updates += 1
    }

    func weights() -> [String: NativeTensor] {
        ["center": NativeTensor(shape: [count], values: center),
         "scale": NativeTensor(shape: [count], values: scale),
         "head.weight": NativeTensor(shape: [model.labels.count, count, 1, 1], values: Array(parameters.prefix(bias))),
         "head.bias": NativeTensor(shape: [model.labels.count], values: Array(parameters.dropFirst(bias)))]
    }
}

enum ClassifierFit {
    case cnn(NativeClassifierSession)
    case statistics(TextureStatisticsTraining)

    var updates: Int {
        switch self {
        case .cnn(let session): session.updates
        case .statistics(let session): session.updates
        }
    }

    func weights() -> [String: NativeTensor] {
        switch self {
        case .cnn(let session): session.weights()
        case .statistics(let session): session.weights()
        }
    }

    func apply(learningRate: Double, cancellation: NativeCancellation) throws {
        try cancellation.check()
        switch self {
        case .cnn(let session): try session.apply(learningRate: learningRate, cancellation: cancellation)
        case .statistics(let session): try session.apply(learningRate: learningRate)
        }
    }

    func cached(_ file: URL, _ orientation: Int) -> Bool {
        if case .statistics(let session) = self { return session.cached(file, orientation) }
        return false
    }

    func run(_ file: URL, _ view: ClassifierView, label: Int? = nil, batchCount: Int = 1,
             cancellation: NativeCancellation) throws -> (probabilities: [Float], loss: Double?) {
        try cancellation.check()
        switch self {
        case .cnn(let session):
            guard let field = view.field else { throw LoomError("The classifier needs the original image.") }
            return try session.run(rgb: field.rgb, width: field.width, height: field.height, label: label,
                                   batchCount: batchCount, cancellation: cancellation)
        case .statistics(let session):
            return try session.run(file: file, orientation: view.orientation, field: view.field,
                                   label: label, batchCount: batchCount)
        }
    }
}
