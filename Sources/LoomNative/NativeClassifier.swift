import Foundation
import Metal
import MetalPerformanceShadersGraph

/// Stored IDs describe the actual encoder, including older read-only models.
public enum ClassifierNetwork: String, Codable, Sendable {
    case textureCNN = "loom-factory-texture-cnn-v2"
    case texturePatch = "loom-factory-texture-patch-v4"
    case textureStatistics = "loom-factory-texture-statistics-v3"
    case textureV1 = "loom-factory-texture-cnn-v1"
    case legacy = "loom-factory-vision-mlp-v1"
    public var usesFixedFeatures: Bool { self == .textureStatistics || self == .texturePatch }
    public var trainable: Bool { self == .textureCNN || usesFixedFeatures }
}

/// V2 fits a CNN, V3 measures directional bands and V4 pools pretrained patch responses.
public struct NativeClassifier: Sendable {
    public let network: ClassifierNetwork
    public var identifier: String { network.rawValue }
    public static let scales = 8
    public static let statisticsCount = 6 + scales * 5 * 3
    public let size: Int
    public let width: Int
    public let labels: [String]
    public static let dilations = [1, 1, 2, 4, 8]
    let patchEncoder: TexturePatchEncoder?
    public let featureCount: Int
    let shapes: [String: [Int]]

    public init(size: Int, width: Int, labels: [String], network: ClassifierNetwork = .textureCNN,
                patchEncoder: TexturePatchEncoder? = nil) throws {
        guard (network == .texturePatch) == (patchEncoder != nil) else {
            throw NativeTrainingError.invalid("V4 requires the verified DINOv2 Small encoder.")
        }
        self.patchEncoder = patchEncoder
        guard network.trainable, [1024, 2048].contains(size), [8, 16, 32].contains(width),
              labels.count >= 2, Set(labels).count == labels.count, !labels.contains("") else {
            throw NativeTrainingError.invalid("Choose a 1K or 2K minimum, a supported width and at least two distinct categories.")
        }
        self.network = network
        self.size = size
        self.width = width
        self.labels = labels
        if network.usesFixedFeatures {
            featureCount = network == .texturePatch ? TexturePatchEncoder.featureCount : Self.statisticsCount
            shapes = ["center": [featureCount], "scale": [featureCount],
                      "head.weight": [labels.count, featureCount, 1, 1], "head.bias": [labels.count]]
            return
        }
        var shapes = [String: [Int]]()
        for i in Self.dilations.indices {
            shapes["stage\(i).weight"] = [width, i == 0 ? 3 : width, 3, 3]
            shapes["stage\(i).bias"] = [width]
        }
        featureCount = 6 + width * Self.dilations.count * 2
        shapes["head.weight"] = [labels.count, featureCount, 1, 1]
        shapes["head.bias"] = [labels.count]
        self.shapes = shapes
    }

    func initialWeights(seed: UInt64) -> [String: NativeTensor] {
        var random = NativeRandom(state: seed)
        var result = [String: NativeTensor]()
        for key in shapes.keys.sorted() {
            let shape = shapes[key]!, count = shape.reduce(1, *)
            let values: [Float]
            if key == "head.weight" {
                values = random.values(count: count, bound: 0.01)
            } else if key.hasSuffix(".weight") {
                var weights = random.values(count: count, bound: sqrt(6 / Float(shape.dropFirst().reduce(1, *))))
                // Start three quarters of the first filters as local contrast
                // detectors. Keep color filters too. All coefficients can learn.
                if key == "stage0.weight" {
                    for start in stride(from: 0, to: 27 * (3 * width / 4), by: 9) {
                        let mean = weights[start..<(start + 9)].reduce(0, +) / 9
                        for i in start..<(start + 9) { weights[i] = (weights[i] - mean) * 3 }
                    }
                }
                values = weights
            } else {
                values = [Float](repeating: 0, count: count)
            }
            result[key] = NativeTensor(shape: shape, values: values)
        }
        return result
    }
}

private struct ClassifierGrid: Hashable {
    let height: Int
    let width: Int
}

/// A tile contributes a weighted sum to the whole image's logits. Replaying
/// the graph with dL/dlogits keeps only one tile's activations resident.
private final class ClassifierGraph {
    let graph = MPSGraph()
    let storage = NativeGraphStorage()
    var inputs = [String: MPSGraphTensor]()
    var gradients = [String: MPSGraphTensor]()
    let logits: MPSGraphTensor

    init(model: NativeClassifier, grid: ClassifierGrid) {
        let g = graph
        var placeholders = [String: MPSGraphTensor]()
        func input(_ name: String, _ shape: [Int]) -> MPSGraphTensor {
            let tensor = g.placeholder(shape: shape.map(NSNumber.init(value:)), dataType: .float32, name: name)
            placeholders[name] = tensor
            return tensor
        }
        let names = model.shapes.keys.sorted()
        for key in names { _ = input(key, model.shapes[key]!) }
        let rgb = input("rgb", [1, 3, grid.height, grid.width])
        let mask = input("mask", [1, grid.height, grid.width, 1])
        var value = g.transpose(g.subtraction(g.scaled(rgb, 2), g.scalar(1), name: nil),
                                permutation: [0, 2, 3, 1], name: nil)
        var features = [MPSGraphTensor]()
        features.append(g.reductionSum(with: g.multiplication(value, mask, name: nil), axes: [1, 2], name: nil))
        features.append(g.reductionSum(with: g.multiplication(g.square(with: value, name: nil), mask, name: nil),
                                       axes: [1, 2], name: nil))
        for (i, d) in NativeClassifier.dilations.enumerated() {
            let key = "stage\(i)"
            let descriptor = MPSGraphConvolution2DOpDescriptor(strideInX: 1, strideInY: 1,
                dilationRateInX: d, dilationRateInY: d, groups: 1,
                paddingLeft: d, paddingRight: d, paddingTop: d, paddingBottom: d,
                paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .HWIO)!
            let kernel = g.transpose(placeholders[key + ".weight"]!, permutation: [2, 3, 1, 0], name: nil)
            let conv = g.convolution2D(value, weights: kernel, descriptor: descriptor, name: nil)
            value = g.tanh(with: g.addition(conv, placeholders[key + ".bias"]!, name: nil), name: nil)
            features.append(g.reductionSum(with: g.multiplication(value, mask, name: nil), axes: [1, 2], name: nil))
            features.append(g.reductionSum(with: g.multiplication(g.absolute(with: value, name: nil), mask, name: nil),
                                           axes: [1, 2], name: nil))
        }
        let pooled = g.concatTensors(features, dimension: 3, name: nil)
        let scores = g.convolution(pooled, weight: placeholders["head.weight"]!, kernel: 1, channelsLast: true)
        let bias = g.multiplication(placeholders["head.bias"]!, input("fraction", []), name: nil)
        logits = g.reshape(g.addition(scores, bias, name: nil), shape: [NSNumber(value: model.labels.count)], name: nil)
        let derivative = input("derivative", [model.labels.count])
        let product = g.reductionSum(with: g.multiplication(logits, derivative, name: nil), axes: nil, name: nil)
        let backward = g.gradients(of: product, with: names.map { placeholders[$0]! }, name: nil)
        for name in names {
            let previous = input("sum." + name, model.shapes[name]!)
            gradients[name] = g.addition(previous, backward[placeholders[name]!]!, name: nil)
        }
        inputs = placeholders
    }
}

public final class NativeClassifierSession {
    private let queue: MTLCommandQueue
    private let model: NativeClassifier
    private let options: NativeTrainingOptions
    private let optimizer: NativeOptimizerGraph
    private let optimizerStorage = NativeGraphStorage()
    private var state = [String: NativeTensorStorage]()
    private var sums = [String: NativeTensorStorage]()
    private var zeros = [String: NativeTensorStorage]()
    private var graphs = [ClassifierGrid: ClassifierGraph]()
    private var pending = 0
    private var batchSize = 0
    public private(set) var updates = 0

    public init(model: NativeClassifier, seed: UInt64, weightDecay: Double) throws {
        guard model.network == .textureCNN else {
            throw NativeTrainingError.invalid("The convolutional training session requires Loom Classifier V2.")
        }
        guard let queue = MTLCreateSystemDefaultDevice()?.makeCommandQueue() else {
            throw NativeTrainingError.unavailable("Classifier training requires a Metal GPU.")
        }
        self.queue = queue
        self.model = model
        options = try NativeTrainingOptions(weightDecay: weightDecay, gradientClipNorm: 0, gradientClipPolicy: "off",
                                            excludeNormAndBiasFromWeightDecay: true)
        optimizer = NativeOptimizerGraph(shapes: model.shapes, options: options)
        for (name, tensor) in model.initialWeights(seed: seed) {
            let shape = tensor.shape.map(NSNumber.init(value:))
            state[name] = try storage(tensor.values, shape)
            let zero = try storage([Float](repeating: 0, count: tensor.values.count), shape)
            zeros[name] = zero
            state["first." + name] = zero
            state["second." + name] = zero
        }
        sums = zeros
    }

    private func storage(_ values: [Float], _ shape: [NSNumber], reusing existing: MTLBuffer? = nil) throws -> NativeTensorStorage {
        let length = values.count * MemoryLayout<Float>.stride
        guard let buffer = existing ?? queue.device.makeBuffer(length: length, options: .storageModeShared),
              buffer.length == length else {
            throw NativeTrainingError.unavailable("Could not allocate classifier input storage.")
        }
        values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return NativeTensorStorage(data: MPSGraphTensorData(buffer, shape: shape, dataType: .float32), backingBuffer: buffer)
    }

    private func floats(_ tensor: NativeTensorStorage) -> [Float] {
        let buffer = tensor.backingBuffer
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self),
                                         count: buffer.length / MemoryLayout<Float>.stride))
    }

    public func weights() -> [String: NativeTensor] {
        model.shapes.reduce(into: [:]) { result, pair in
            result[pair.key] = NativeTensor(shape: pair.value, values: floats(state[pair.key]!))
        }
    }

    /// The training unit is one complete native RGB field. Tiles are an
    /// execution detail. Every original pixel owns one term in the readout.
    public func run(rgb: [Float], width: Int, height: Int, label: Int? = nil, batchCount: Int = 1,
                    cancellation: NativeCancellation = NativeCancellation()) throws
        -> (probabilities: [Float], loss: Double?) {
        try cancellation.check()
        guard (model.size...8192).contains(width), (model.size...8192).contains(height),
              rgb.count == 3 * width * height, label.map(model.labels.indices.contains) ?? true else {
            throw NativeTrainingError.invalid("Classifier V2 needs a complete native RGB grid at least \(model.size) pixels on each side.")
        }
        // Bound individual backward passes on a shared display GPU.
        let side = model.width == 8 ? 1024 : 512
        let halo = NativeClassifier.dilations.reduce(0, +)
        let grid = ClassifierGrid(height: min(height, side + 2 * halo), width: min(width, side + 2 * halo))
        let net: ClassifierGraph
        if let cached = graphs[grid] { net = cached } else {
            if graphs.count >= 2 { graphs.removeAll() }
            net = ClassifierGraph(model: model, grid: grid)
            graphs[grid] = net
        }
        var logits = [Double](repeating: 0, count: model.labels.count)
        func pass(_ derivative: [Float]?) throws {
            for y in stride(from: 0, to: height, by: side) {
                for x in stride(from: 0, to: width, by: side) {
                    try autoreleasepool {
                        try cancellation.check()
                        let top = max(0, min(y - halo, height - grid.height))
                        let left = max(0, min(x - halo, width - grid.width))
                        let area = grid.height * grid.width
                        var pixels = [Float]()
                        if width == grid.width && height == grid.height { pixels = rgb }
                        else {
                            pixels.reserveCapacity(3 * area)
                            for channel in 0..<3 {
                                for row in top..<(top + grid.height) {
                                    let start = (channel * height + row) * width + left
                                    pixels.append(contentsOf: rgb[start..<(start + grid.width)])
                                }
                            }
                        }
                        let rows = min(side, height - y), columns = min(side, width - x)
                        let scale = 1 / Float(height * width)
                        var mask = [Float](repeating: 0, count: area)
                        for row in y..<(y + rows) {
                            let start = (row - top) * grid.width + x - left
                            for index in start..<(start + columns) { mask[index] = scale }
                        }
                        var feeds = [MPSGraphTensor: NativeTensorStorage]()
                        func bind(_ name: String, _ values: [Float]) throws {
                            let tensor = net.inputs[name]!
                            let data = try storage(values, tensor.shape!, reusing: net.storage.feeds[tensor])
                            net.storage.feeds[tensor] = data.backingBuffer
                            feeds[tensor] = data
                        }
                        for key in model.shapes.keys { feeds[net.inputs[key]!] = state[key] }
                        try bind("rgb", pixels)
                        try bind("mask", mask)
                        try bind("fraction", [Float(rows * columns) * scale])
                        if let derivative {
                            try bind("derivative", derivative)
                            for key in model.shapes.keys { feeds[net.inputs["sum." + key]!] = sums[key] }
                        }
                        let targets = derivative == nil ? [net.logits] : Array(net.gradients.values)
                        let (out, _) = try NativeTrainingSession.executeGraph(net.graph, storage: net.storage,
                            feeds: feeds, targets: targets, queue: queue)
                        try cancellation.check()
                        if let scores = out[net.logits] {
                            for (i, score) in floats(scores).enumerated() { logits[i] += Double(score) }
                        } else {
                            for (key, tensor) in net.gradients { sums[key] = out[tensor] }
                        }
                    }
                }
            }
        }
        try pass(nil)
        guard logits.allSatisfy(\.isFinite) else { throw NativeTrainingError.nonFinite("Classifier scores are not finite.") }
        let maximum = logits.max()!
        let exponents = logits.map { exp($0 - maximum) }
        let denominator = exponents.reduce(0, +)
        let probabilities = exponents.map { Float($0 / denominator) }
        guard let label else { return (probabilities, nil) }
        guard (1...128).contains(batchCount), pending == 0 || (batchCount == batchSize && pending < batchSize) else {
            throw NativeTrainingError.invalid("Classifier batch size changed before the update.")
        }
        batchSize = batchCount
        var derivative = probabilities
        derivative[label] -= 1
        do { try pass(derivative.map { $0 / Float(batchCount) }) }
        catch { sums = zeros; pending = 0; throw error }
        pending += 1
        return (probabilities, log(denominator) + maximum - logits[label])
    }

    /// One AdamW update per logical batch, including a short final batch.
    public func apply(learningRate: Double, cancellation: NativeCancellation = NativeCancellation()) throws {
        try cancellation.check()
        guard pending > 0, pending == batchSize, learningRate > 0, learningRate <= 1 else {
            throw NativeTrainingError.invalid("A classifier update requires a batch and a positive learning rate.")
        }
        let opt = optimizer
        var feeds = [MPSGraphTensor: NativeTensorStorage]()
        for key in model.shapes.keys {
            feeds[opt.parameters[key]!] = state[key]
            feeds[opt.first[key]!] = state["first." + key]
            feeds[opt.second[key]!] = state["second." + key]
            feeds[opt.gradients[key]!] = sums[key]
        }
        feeds[opt.rate] = try storage([Float(learningRate)], [])
        feeds[opt.firstCorrection] = try storage([Float(1 - pow(options.beta1, Double(updates + 1)))], [])
        feeds[opt.secondCorrection] = try storage([Float(1 - pow(options.beta2, Double(updates + 1)))], [])
        feeds[opt.clipThreshold] = try storage([0], [])
        let (out, _) = try NativeTrainingSession.executeGraph(opt.graph, storage: optimizerStorage, feeds: feeds,
            targets: opt.targets, queue: queue)
        guard floats(out[opt.valid]!)[0] == 0, floats(out[opt.norm]!)[0].isFinite else {
            throw NativeTrainingError.nonFinite("The classifier produced a non-finite update. Try a lower learning rate.")
        }
        try cancellation.check()
        for key in model.shapes.keys {
            state[key] = out[opt.updated[key]!]
            state["first." + key] = out[opt.updatedFirst[key]!]
            state["second." + key] = out[opt.updatedSecond[key]!]
        }
        pending = 0
        sums = zeros
        updates += 1
    }
}
