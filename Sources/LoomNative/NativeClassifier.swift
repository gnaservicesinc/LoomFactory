import Foundation
import Metal
import MetalPerformanceShadersGraph

public enum ClassifierNetwork: String, Codable, CaseIterable, Sendable {
    case textureCNN = "loom-factory-texture-cnn-v1"
    case visionMLP = "loom-factory-vision-mlp-v1"

    public var name: String {
        switch self {
        case .textureCNN: "Texture CNN"
        case .visionMLP: "Vision + MLP"
        }
    }
}

/// Texture statistics at five receptive fields, with no position-dependent
/// dense layer. Training and Core ML share the parameter order and image grid.
public struct NativeClassifier: Sendable {
    public let network: ClassifierNetwork
    public var identifier: String { network.rawValue }
    public var inputCount: Int { network == .visionMLP ? 768 : size * size * 3 }
    public let size: Int
    public let width: Int
    public let labels: [String]
    let channels: [Int]
    let shapes: [String: [Int]]
    static let epsilon = 0.00001

    public init(size: Int, width: Int, labels: [String], network: ClassifierNetwork = .textureCNN) throws {
        guard [64, 128, 192, 256].contains(size), [8, 16, 32].contains(width),
              labels.count >= 2, Set(labels).count == labels.count, !labels.contains("") else {
            throw NativeTrainingError.invalid("Choose a supported classifier size, width and at least two distinct categories.")
        }
        self.network = network
        self.size = network == .visionMLP ? 360 : size
        self.width = width
        self.labels = labels
        if network == .visionMLP {
            let hidden = width * 8
            channels = [hidden]
            shapes = ["hidden.weight": [hidden, 768, 1, 1], "hidden.bias": [hidden],
                      "head.weight": [labels.count, hidden, 1, 1], "head.bias": [labels.count]]
            return
        }
        channels = [1, 2, 3, 4, 6].map { width * $0 }
        var shapes = [String: [Int]]()
        var previous = 3
        for (i, count) in channels.enumerated() {
            shapes["stage\(i).weight"] = [count, previous, 3, 3]
            shapes["stage\(i).bias"] = [count]
            shapes["stage\(i).mean"] = [count]
            shapes["stage\(i).variance"] = [count]
            previous = count
        }
        shapes["head.weight"] = [labels.count, channels.reduce(0, +), 1, 1]
        shapes["head.bias"] = [labels.count]
        self.shapes = shapes
    }

    func initialWeights(seed: UInt64) -> [String: NativeTensor] {
        var random = NativeRandom(state: seed)
        var result = [String: NativeTensor]()
        for key in shapes.keys.sorted() {
            let shape = shapes[key]!, count = shape.reduce(1, *)
            let values = key.hasSuffix(".weight")
                ? random.values(count: count, bound: sqrt(6 / Float(shape.dropFirst().reduce(1, *))))
                : [Float](repeating: key.hasSuffix(".variance") ? 1 : 0, count: count)
            result[key] = NativeTensor(shape: shape, values: values)
        }
        return result
    }
}

/// One graph per actual batch size. A short final batch never introduces
/// padding examples into the batch statistics or the loss.
private final class ClassifierGraph {
    let graph = MPSGraph()
    let storage = NativeGraphStorage()
    var inputs = [String: MPSGraphTensor]()
    var outputs = [String: MPSGraphTensor]()

    init(model: NativeClassifier, batch: Int, training: Bool, options: NativeTrainingOptions) {
        let g = graph
        func input(_ name: String, _ shape: [Int]) -> MPSGraphTensor {
            let tensor = g.placeholder(shape: shape.map(NSNumber.init(value:)), dataType: .float32, name: name)
            inputs[name] = tensor
            return tensor
        }
        var parameters = [String: MPSGraphTensor]()
        for key in model.shapes.keys.sorted() {
            parameters[key] = input(key, model.shapes[key]!)
        }
        let pooled: MPSGraphTensor
        if model.network == .visionMLP {
            let features = input("input", [batch, 1, 1, 768])
            let hidden = g.convolution(features, weight: parameters["hidden.weight"]!, kernel: 1, channelsLast: true)
            pooled = g.leakyReLU(with: g.addition(hidden, parameters["hidden.bias"]!, name: nil), alpha: 0.1, name: nil)
        } else {
            let rgb = input("input", [batch, 3, model.size, model.size])
            let momentum = training ? input("momentum", []) : nil
            var value = g.transpose(g.subtraction(g.scaled(rgb, 2), g.scalar(1), name: nil),
                                    permutation: [0, 2, 3, 1], name: nil)
            var features = [MPSGraphTensor]()
            for i in model.channels.indices {
                let key = "stage\(i)"
                let convolution = g.convolution(value, weight: parameters[key + ".weight"]!,
                                                  kernel: 3, stride: 2, channelsLast: true)
                let axes: [NSNumber] = [0, 1, 2]
                let mean = training ? g.mean(of: convolution, axes: axes, name: nil) : parameters[key + ".mean"]!
                let centered = g.subtraction(convolution, mean, name: nil)
                let variance = training ? g.mean(of: g.square(with: centered, name: nil), axes: axes, name: nil)
                                        : parameters[key + ".variance"]!
                if let momentum {
                    for (suffix, statistic) in [(".mean", mean), (".variance", variance)] {
                        let old = parameters[key + suffix]!
                        let delta = g.subtraction(g.reshape(statistic, shape: [-1], name: nil), old, name: nil)
                        outputs[key + suffix] = g.addition(old, g.multiplication(momentum, delta, name: nil), name: nil)
                    }
                }
                let scale = g.squareRoot(with: g.addition(variance, g.scalar(NativeClassifier.epsilon), name: nil), name: nil)
                let normalized = g.division(centered, scale, name: nil)
                value = g.leakyReLU(with: g.addition(normalized, parameters[key + ".bias"]!, name: nil), alpha: 0.1, name: nil)
                features.append(g.mean(of: value, axes: [1, 2], name: nil))
            }
            pooled = g.concatTensors(features, dimension: 3, name: nil)
        }
        let scores = g.convolution(pooled, weight: parameters["head.weight"]!, kernel: 1, channelsLast: true)
        let logits = g.reshape(g.addition(scores, parameters["head.bias"]!, name: nil),
                               shape: [NSNumber(value: batch), -1], name: nil)
        outputs["probabilities"] = g.softMax(with: logits, axis: 1, name: nil)
        guard training else { return }

        let targets = input("targets", [batch, model.labels.count])
        let loss = g.softMaxCrossEntropy(logits, labels: targets, axis: 1, reuctionType: .mean, name: nil)
        outputs["loss"] = loss
        let names = parameters.keys.filter { $0.hasSuffix(".weight") || $0.hasSuffix(".bias") }.sorted()
        let gradients = g.gradients(of: loss, with: names.map { parameters[$0]! }, name: nil)
        func moments(_ prefix: String) -> [String: MPSGraphTensor] {
            Dictionary(uniqueKeysWithValues: names.map { ($0, input(prefix + $0, model.shapes[$0]!)) })
        }
        let step = g.buildOptimizerSubgraph(sortedNames: names, parameters: parameters,
            gradients: parameters.compactMapValues { gradients[$0] },
            first: moments("first."), second: moments("second."), ema: [:],
            rate: input("rate", []), firstCorrection: input("correction1", []), secondCorrection: input("correction2", []),
            clipThreshold: g.scalar(options.gradientClipNorm), emaDecayRate: nil, options: options)
        outputs["invalid"] = step.valid
        for name in names {
            outputs[name] = step.updated[name]
            outputs["first." + name] = step.updatedFirst[name]
            outputs["second." + name] = step.updatedSecond[name]
        }
    }
}

public final class NativeClassifierSession {
    private let queue: MTLCommandQueue
    private let model: NativeClassifier
    private let options: NativeTrainingOptions
    private var state = [String: NativeTensorStorage]()
    private var graphs = [Int: ClassifierGraph]()
    public private(set) var updates = 0

    public init(model: NativeClassifier, seed: UInt64, weightDecay: Double) throws {
        guard let queue = MTLCreateSystemDefaultDevice()?.makeCommandQueue() else {
            throw NativeTrainingError.unavailable("Classifier training requires a Metal GPU.")
        }
        self.queue = queue
        self.model = model
        options = try NativeTrainingOptions(weightDecay: weightDecay, gradientClipNorm: 5,
                                            excludeNormAndBiasFromWeightDecay: true)
        for (name, tensor) in model.initialWeights(seed: seed) {
            let shape = tensor.shape.map(NSNumber.init(value:))
            state[name] = try storage(tensor.values, shape)
            if name.hasSuffix(".weight") || name.hasSuffix(".bias") {
                let zeros = [Float](repeating: 0, count: tensor.values.count)
                state["first." + name] = try storage(zeros, shape)
                state["second." + name] = try storage(zeros, shape)
            }
        }
    }

    private func storage(_ values: [Float], _ shape: [NSNumber]) throws -> NativeTensorStorage {
        let buffer = values.withUnsafeBytes {
            queue.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }
        guard let buffer else { throw NativeTrainingError.unavailable("Could not allocate classifier input storage.") }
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

    /// Pass one-hot targets and a learning rate for an update.
    /// Omitting both evaluates with frozen statistics and does no optimization.
    public func run(inputs: [Float], targets: [Float]? = nil, learningRate: Double? = nil) throws
        -> (probabilities: [Float], loss: Double?) {
        let stride = model.inputCount
        let batch = inputs.count / stride
        guard (1...128).contains(batch), batch * stride == inputs.count,
              (targets == nil) == (learningRate == nil),
              targets.map({ $0.count == batch * model.labels.count }) ?? true,
              learningRate.map({ $0 > 0 && $0 <= 1 }) ?? true else {
            throw NativeTrainingError.invalid("Invalid classifier batch or learning rate.")
        }
        return try autoreleasepool {
            let key = targets == nil ? -batch : batch
            let net = graphs[key] ?? ClassifierGraph(model: model, batch: batch, training: targets != nil, options: options)
            graphs[key] = net
            var input = ["input": inputs]
            if let targets, let learningRate {
                input["targets"] = targets
                input["rate"] = [Float(learningRate)]
                input["correction1"] = [Float(1 - pow(options.beta1, Double(updates + 1)))]
                input["correction2"] = [Float(1 - pow(options.beta2, Double(updates + 1)))]
                input["momentum"] = [max(0.1, 1 / Float(updates + 1))]
            }
            var feeds = [MPSGraphTensor: NativeTensorStorage]()
            for (name, tensor) in net.inputs {
                if let data = state[name] { feeds[tensor] = data }
                else { feeds[tensor] = try storage(input[name]!, tensor.shape!) }
            }
            let (results, _) = try NativeTrainingSession.executeGraph(net.graph, storage: net.storage, feeds: feeds,
                targets: Array(net.outputs.values), queue: queue)
            func result(_ name: String) -> [Float] { floats(results[net.outputs[name]!]!) }
            let probabilities = result("probabilities")
            let loss = targets == nil ? nil : Double(result("loss")[0])
            guard probabilities.allSatisfy(\.isFinite), loss?.isFinite != false,
                  targets == nil || result("invalid")[0] == 0 else {
                throw NativeTrainingError.nonFinite("The classifier produced non-finite values. Try a lower learning rate.")
            }
            if targets != nil {
                for (name, tensor) in net.outputs where state[name] != nil { state[name] = results[tensor] }
                updates += 1
            }
            return (probabilities, loss)
        }
    }
}
