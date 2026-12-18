import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// Stop is independent of the serial GPU worker. The UI never has to wait for
/// that worker's actor or dispatch queue to set the cancellation flag.
public final class NativeCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var requested = false
    private let parent: NativeCancellation?
    public init(parent: NativeCancellation? = nil) { self.parent = parent }
    public func cancel() { lock.withLock { requested = true } }
    public var isCancelled: Bool { lock.withLock { requested } || (parent?.isCancelled ?? false) }
    public func check() throws { if isCancelled { throw CancellationError() } }
}

/// Measurements of the latest training, optimizer, evaluation, or prediction
/// call. The graph may split execution over several command buffers.
/// gpuSpanSeconds stays zero because CPU waits cannot measure GPU utilization.
public struct NativeGraphExecutionMeasurements: Sendable {
    public fileprivate(set) var feedSeconds: Double = 0
    public fileprivate(set) var resultSetupSeconds: Double = 0
    public fileprivate(set) var encodingSeconds: Double = 0
    public fileprivate(set) var waitSeconds: Double = 0
    public fileprivate(set) var gpuSpanSeconds: Double = 0
    public fileprivate(set) var scalarReadSeconds: Double = 0
    public fileprivate(set) var totalSeconds: Double = 0
    public fileprivate(set) var feedBufferAllocationCount: Int = 0
    public fileprivate(set) var resultBufferAllocationCount: Int = 0

    fileprivate mutating func include(_ other: Self) {
        feedSeconds += other.feedSeconds
        resultSetupSeconds += other.resultSetupSeconds
        encodingSeconds += other.encodingSeconds
        waitSeconds += other.waitSeconds
        gpuSpanSeconds += other.gpuSpanSeconds
        scalarReadSeconds += other.scalarReadSeconds
        feedBufferAllocationCount += other.feedBufferAllocationCount
        resultBufferAllocationCount += other.resultBufferAllocationCount
    }
}

private struct NativeBatchShape: Hashable {
    let batch: Int
    let height: Int
    let width: Int
    var tiles: NativeResidualTiles?
}

/// Every feed and persistent result owns contiguous Metal storage through the
/// complete graph call. No checkpoint tensor depends on graph scratch storage.
struct NativeTensorStorage {
    let data: MPSGraphTensorData
    let backingBuffer: MTLBuffer
    init(data: MPSGraphTensorData, backingBuffer: MTLBuffer) {
        self.data = data; self.backingBuffer = backingBuffer
    }
}

/// Graph calls are synchronous and have one serial owner. Retain fixed feed
/// storage and at most two result buffers per target, alternating when the last
/// result is an input to this call. Never clear or write a currently fed buffer.
/// This keeps autorelease drains without allocating every tensor on every step.
final class NativeGraphStorage {
    // Create a fresh TensorData wrapper when reusing a buffer. Reusing the
    // wrapper itself failed the full-resolution gradient regression, even with
    // disjoint feed and result buffers. Preserve the uncached binding lifetime.
    var feeds: [MPSGraphTensor: MTLBuffer] = [:]
    var results: [MPSGraphTensor: [MTLBuffer]] = [:]
    var feedBufferAllocationCount = 0
    func beginOperation() { feedBufferAllocationCount = 0 }
}

extension MPSGraph {
    func trainingObjective(input: MPSGraphTensor, logits: MPSGraphTensor, prediction: MPSGraphTensor, target: MPSGraphTensor,
                           architecture: NativeArchitecture, scalarLoss: NativeScalarLoss,
                           tile: NativeTileLoss? = nil) -> MPSGraphTensor {
        if architecture.isFlowV2 {
            if let spec = architecture.flowSpec, spec.usesStructuralEdgeLoss {
                return flowEDMStructuralVelocityMSELoss(input: input, prediction: prediction, target: target,
                                                        spatialChannels: spec.spatialInputChannels, sigmaData: spec.edmSigmaData)
            }
            if let spec = architecture.flowSpec, spec.usesEDMPreconditioning {
                return flowEDMVelocityMSELoss(input: input, prediction: prediction, target: target,
                                              spatialChannels: spec.spatialInputChannels, sigmaData: spec.edmSigmaData)
            }
            return flowVelocityMSELoss(prediction: prediction, target: target)
        }
        if architecture.isGenerator {
            return squaredStructureLoss(prediction: prediction, target: target)
        }
        if architecture.isMissingMaps {
            return missingMapsLoss(input: input, prediction: prediction, target: target)
        }
        if architecture.isCompact {
            switch scalarLoss {
            case .squaredStructureV1:
                return squaredStructureLoss(prediction: prediction, target: target)
            case .sharpDetailV2:
                return sharpDetailLoss(prediction: prediction, target: target, mapKind: architecture.mapKind)
            default:
                return linearDetailLoss(prediction: prediction, target: target)
            }
        } else if architecture.mapKind == "normal" || scalarLoss == .absoluteV1 {
            return materialLoss(prediction: prediction, target: target, mapKind: architecture.mapKind, tile: tile)
        } else {
            let level = scalarLogitCrossEntropy(logits: logits, target: target, tile: tile)
            return scalarLoss == .nativeDetailV3
                ? addition(level, scaled(nativeDetailLoss(prediction: prediction, target: target, tile: tile), 2), name: nil)
                : level
        }
    }
}

private final class NativeEvaluationGraph {
    let graph = MPSGraph()
    let storage = NativeGraphStorage()
    let input: MPSGraphTensor
    let target: MPSGraphTensor
    let prediction: MPSGraphTensor
    let loss: MPSGraphTensor
    var parameters: [String: MPSGraphTensor] = [:]
    init(shape: NativeBatchShape, architecture: NativeArchitecture, shapes: [String: [Int]],
         adapter: NativeAdapterConfiguration?, channelsLast: Bool, scalarLoss: NativeScalarLoss) {
        input = graph.placeholder(shape: [shape.batch, architecture.product.inputChannels, shape.height, shape.width].map(NSNumber.init(value:)), dataType: .float32, name: "rgb")
        target = graph.placeholder(shape: [shape.batch, architecture.outputChannels, shape.height, shape.width].map(NSNumber.init(value:)), dataType: .float32, name: "target")
        for name in shapes.keys.sorted() {
            parameters[name] = graph.placeholder(shape: shapes[name]!.map(NSNumber.init(value:)), dataType: .float32, name: name)
        }
        let logits = graph.materialLogits(input: input, architecture: architecture, parameters: parameters,
            adapter: adapter, channelsLast: channelsLast)
        prediction = graph.materialPrediction(logits: logits, architecture: architecture)
        loss = graph.trainingObjective(input: input, logits: logits, prediction: prediction, target: target,
            architecture: architecture, scalarLoss: scalarLoss)
    }
}

private final class NativeBatchGraph {
    let graph = MPSGraph()
    let storage = NativeGraphStorage()
    let input: MPSGraphTensor
    let target: MPSGraphTensor
    let weight: MPSGraphTensor
    let tile: NativeTileLoss?
    let prediction: MPSGraphTensor
    let loss: MPSGraphTensor
    var parameters: [String: MPSGraphTensor] = [:]
    var accumulators: [String: MPSGraphTensor] = [:]
    var accumulated: [String: MPSGraphTensor] = [:]
    init(shape: NativeBatchShape, architecture: NativeArchitecture, shapes: [String: [Int]],
         trainable: Set<String>, adapter: NativeAdapterConfiguration?, channelsLast: Bool,
         scalarLoss: NativeScalarLoss) {
        input = graph.placeholder(shape: [shape.batch, architecture.product.inputChannels, shape.height, shape.width].map(NSNumber.init(value:)), dataType: .float32, name: "rgb")
        target = graph.placeholder(shape: [shape.batch, architecture.outputChannels, shape.height, shape.width].map(NSNumber.init(value:)), dataType: .float32, name: "target")
        weight = graph.placeholder(shape: [], dataType: .float32, name: "accumulation_weight")
        for name in shapes.keys.sorted() {
            parameters[name] = graph.placeholder(shape: shapes[name]!.map(NSNumber.init(value:)), dataType: .float32, name: name)
        }
        let logits = graph.materialLogits(input: input, architecture: architecture, parameters: parameters,
            adapter: adapter, channelsLast: channelsLast)
        prediction = graph.materialPrediction(logits: logits, architecture: architecture)
        if let grid = shape.tiles {
            let mask = graph.placeholder(shape: [1, 1, shape.height, shape.width].map(NSNumber.init(value:)),
                dataType: .float32, name: "pixel_weights")
            tile = NativeTileLoss(grid: grid, mask: mask)
        } else {
            tile = nil
        }
        loss = graph.trainingObjective(input: input, logits: logits, prediction: prediction, target: target,
            architecture: architecture, scalarLoss: scalarLoss, tile: tile)
        let weightedLoss = graph.multiplication(loss, weight, name: nil)
        let names = trainable.sorted()
        let gradients = graph.gradients(of: weightedLoss, with: names.map { parameters[$0]! }, name: nil)
        for name in names {
            let placeholder = graph.placeholder(shape: shapes[name]!.map(NSNumber.init(value:)), dataType: .float32, name: "accumulated." + name)
            accumulators[name] = placeholder
            accumulated[name] = graph.addition(placeholder, gradients[parameters[name]!]!, name: "sum." + name)
        }
    }
    var trainingTargets: [MPSGraphTensor] { [loss] + accumulated.keys.sorted().compactMap { accumulated[$0] } }
}

/// Fused forward + loss + autodiff + optimizer (+ optional EMA) graph for
/// single-batch updates (`gradientAccumulation == 1`). Eliminates intermediate
/// gradient materialization and saves ~10.4 GB wired Metal RAM on 1K Compact NAF.
private final class NativeFusedStepGraph {
    let graph = MPSGraph()
    let storage = NativeGraphStorage()
    let input: MPSGraphTensor
    let target: MPSGraphTensor
    let rate: MPSGraphTensor
    let firstCorrection: MPSGraphTensor
    let secondCorrection: MPSGraphTensor
    let clipThreshold: MPSGraphTensor?
    let emaDecayRate: MPSGraphTensor?
    let loss: MPSGraphTensor
    let norm: MPSGraphTensor
    let valid: MPSGraphTensor
    var parameters: [String: MPSGraphTensor] = [:]
    var first: [String: MPSGraphTensor] = [:]
    var second: [String: MPSGraphTensor] = [:]
    var ema: [String: MPSGraphTensor] = [:]
    var updated: [String: MPSGraphTensor] = [:]
    var updatedFirst: [String: MPSGraphTensor] = [:]
    var updatedSecond: [String: MPSGraphTensor] = [:]
    var updatedEMA: [String: MPSGraphTensor] = [:]

    init(shape: NativeBatchShape, architecture: NativeArchitecture, shapes: [String: [Int]],
         trainable: Set<String>, adapter: NativeAdapterConfiguration?, channelsLast: Bool,
         options: NativeTrainingOptions) {
        input = graph.placeholder(shape: [shape.batch, architecture.product.inputChannels, shape.height, shape.width].map(NSNumber.init(value:)), dataType: .float32, name: "rgb")
        target = graph.placeholder(shape: [shape.batch, architecture.outputChannels, shape.height, shape.width].map(NSNumber.init(value:)), dataType: .float32, name: "target")
        rate = graph.placeholder(shape: [], dataType: .float32, name: "learning_rate")
        firstCorrection = graph.placeholder(shape: [], dataType: .float32, name: "bias_correction_1")
        secondCorrection = graph.placeholder(shape: [], dataType: .float32, name: "bias_correction_2")
        clipThreshold = options.isClippingDisabled ? nil : graph.placeholder(shape: [], dataType: .float32, name: "gradient_clip_threshold")
        emaDecayRate = options.emaDecay > 0 ? graph.placeholder(shape: [], dataType: .float32, name: "ema_decay") : nil

        for name in shapes.keys.sorted() {
            parameters[name] = graph.placeholder(shape: shapes[name]!.map(NSNumber.init(value:)), dataType: .float32, name: name)
        }
        let trainableNames = trainable.sorted()
        for name in trainableNames {
            let tensorShape = shapes[name]!.map(NSNumber.init(value:))
            first[name] = graph.placeholder(shape: tensorShape, dataType: .float32, name: "first." + name)
            second[name] = graph.placeholder(shape: tensorShape, dataType: .float32, name: "second." + name)
            if options.emaDecay > 0 {
                ema[name] = graph.placeholder(shape: tensorShape, dataType: .float32, name: "ema." + name)
            }
        }

        let logits = graph.materialLogits(input: input, architecture: architecture, parameters: parameters,
            adapter: adapter, channelsLast: channelsLast)
        let prediction = graph.materialPrediction(logits: logits, architecture: architecture)
        loss = graph.trainingObjective(input: input, logits: logits, prediction: prediction, target: target,
            architecture: architecture, scalarLoss: options.scalarLoss)

        let paramPlaceholders = parameters
        let rawGrads = graph.gradients(of: loss, with: trainableNames.map { paramPlaceholders[$0]! }, name: nil)
        var gradsByName: [String: MPSGraphTensor] = [:]
        for name in trainableNames { gradsByName[name] = rawGrads[paramPlaceholders[name]!]! }

        let optOutputs = graph.buildOptimizerSubgraph(
            sortedNames: trainableNames, parameters: parameters, gradients: gradsByName,
            first: first, second: second, ema: ema,
            rate: rate, firstCorrection: firstCorrection, secondCorrection: secondCorrection,
            clipThreshold: clipThreshold, emaDecayRate: emaDecayRate, options: options)
        norm = optOutputs.norm; valid = optOutputs.valid
        updated = optOutputs.updated; updatedFirst = optOutputs.updatedFirst
        updatedSecond = optOutputs.updatedSecond; updatedEMA = optOutputs.updatedEMA
    }

    var targets: [MPSGraphTensor] {
        [loss, norm, valid]
            + updated.keys.sorted().compactMap { updated[$0] }
            + updatedFirst.keys.sorted().compactMap { updatedFirst[$0] }
            + updatedSecond.keys.sorted().compactMap { updatedSecond[$0] }
            + updatedEMA.keys.sorted().compactMap { updatedEMA[$0] }
    }
}

/// A session has one serial owner. GPU tensors, gradients and optimizer moments
/// remain resident across steps; only loss/norm cross to the CPU during training.
/// Whole checkpoints are transferred by the explicit weights/state methods.
public final class NativeTrainingSession {
    public let architecture: NativeArchitecture
    public let options: NativeTrainingOptions
    public let adapter: NativeAdapterConfiguration?
    public let cancellation: NativeCancellation
    public let deviceName: String
    public private(set) var channelsLast: Bool
    public private(set) var trainingLayoutSelection: NativeTrainingLayoutSelection?
    public private(set) var updateCount: Int
    public private(set) var lastExecutionMeasurements: NativeGraphExecutionMeasurements?
    public var trainableParameterCount: Int { trainableShapes.values.reduce(0) { $0 + $1.reduce(1, *) } }
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let shapes: [String: [Int]]
    private let trainableShapes: [String: [Int]]
    private var parameters: [String: NativeTensorStorage] = [:]
    private var accumulation: [String: NativeTensorStorage] = [:]
    private var zeroAccumulation: [String: NativeTensorStorage] = [:]
    private var first: [String: NativeTensorStorage] = [:]
    private var second: [String: NativeTensorStorage] = [:]
    private var emaParameters: [String: NativeTensorStorage] = [:]
    private var batchGraphs: [NativeBatchShape: NativeBatchGraph] = [:]
    private var fusedGraphs: [NativeBatchShape: NativeFusedStepGraph] = [:]
    private var evaluationGraphs: [NativeBatchShape: NativeEvaluationGraph] = [:]
    private lazy var optimizerGraph = NativeOptimizerGraph(shapes: trainableShapes, options: options)
    private let optimizerStorage = NativeGraphStorage()
    private var accumulatedBatches = 0
    private let automaticallySelectLayout: Bool

    public init(architecture: NativeArchitecture, options: NativeTrainingOptions,
                seed: UInt64, weights: [String: NativeTensor]? = nil,
                adapter: NativeAdapterConfiguration? = nil, adapterWeights: [String: NativeTensor]? = nil,
                optimizerState: [String: NativeTensor]? = nil, initialUpdateCount: Int = 0,
                device: String = "auto", cancellation: NativeCancellation = NativeCancellation(),
                channelsLast: Bool? = nil, emaWeights: [String: NativeTensor]? = nil) throws {
        try cancellation.check()
        guard ["auto", "mps"].contains(device) else {
            throw NativeTrainingError.unavailable("Native training requires the Apple GPU. Select Automatic or Apple GPU (Metal).")
        }
        guard let metal = MTLCreateSystemDefaultDevice(), let queue = metal.makeCommandQueue(), MPSSupportsMTLDevice(metal) else {
            throw NativeTrainingError.unavailable("No Apple GPU supporting native MPSGraph training is available.")
        }
        if architecture.isFlowV2 {
            guard options.scalarLoss == .flowVelocityMSEV2 else {
                throw NativeTrainingError.invalid("Flow U-Net v2 requires its rectified-flow velocity MSE objective.")
            }
            if channelsLast == true {
                throw NativeTrainingError.invalid("Flow U-Net v2 uses its verified NCHW layout.")
            }
        } else {
            guard !options.scalarLoss.isFlowV2Objective else {
                throw NativeTrainingError.invalid("The rectified-flow velocity MSE objective belongs to Flow U-Net v2.")
            }
            guard architecture.isCompact == options.scalarLoss.isCompactObjective else {
                throw NativeTrainingError.invalid("Compact NAF requires its recorded linear detail objective; residual models retain their own objective.")
            }
            if architecture.isCompact, channelsLast == true {
                throw NativeTrainingError.invalid("Compact NAF currently uses its verified NCHW layout.")
            }
        }
        guard initialUpdateCount >= 0 else { throw NativeTrainingError.invalid("Optimizer step count cannot be negative.") }
        if (architecture.isGenerator || architecture.isMissingMaps) && adapter != nil {
            throw NativeTrainingError.invalid("This product does not support adapters.")
        }
        if architecture.isPhoto && adapter != nil { throw NativeTrainingError.invalid("Photo enhancer adapters are not supported in v1.") }
        if adapter != nil && weights == nil { throw NativeTrainingError.invalid("LoRA training requires the exact installed base weights.") }
        if adapter == nil && adapterWeights != nil { throw NativeTrainingError.invalid("Adapter weights require a LoRA configuration.") }
        self.architecture = architecture; self.options = options; self.adapter = adapter
        self.cancellation = cancellation; self.device = metal; self.queue = queue
        // Layout performance varies with width and GPU. Large residual batches
        // calibrate both unchanged Float32 graphs before the first real update.
        // Explicit diagnostic choices, Compact NAF and Pyramid keep their layout.
        self.channelsLast = channelsLast ?? (!architecture.isPyramid && !architecture.isCompact && !architecture.isFlowV2)
        automaticallySelectLayout = channelsLast == nil && architecture.isFullResolutionResidual
        deviceName = metal.name; updateCount = initialUpdateCount
        var allShapes = architecture.parameterShapes
        var trainedShapes = allShapes
        if let adapter {
            trainedShapes = [:]
            for name in architecture.adaptableConvolutionNames {
                let baseShape = allShapes[name + ".weight"]!
                trainedShapes[name + ".down.weight"] = [adapter.rank, baseShape[1], baseShape[2], baseShape[3]]
                trainedShapes[name + ".up.weight"] = [baseShape[0], adapter.rank, 1, 1]
            }
            allShapes.merge(trainedShapes) { _, new in new }
        }
        shapes = allShapes; trainableShapes = trainedShapes
        if let weights { try Self.validate(weights, expected: architecture.parameterShapes, purpose: "Base weights") }
        if let adapterWeights { try Self.validate(adapterWeights, expected: trainedShapes, purpose: "Adapter weights") }
        if let emaWeights, options.emaDecay > 0 { try Self.validate(emaWeights, expected: trainedShapes, purpose: "EMA weights") }
        var random = NativeRandom(state: seed)
        var initialValuesByName: [String: [Float]] = [:]
        for name in allShapes.keys.sorted() {
            try cancellation.check()
            let shape = allShapes[name]!
            let supplied = weights?[name] ?? adapterWeights?[name]
            let values: [Float]
            if let supplied { values = supplied.values }
            else if architecture.isFlowV2, architecture.parameterShapes[name] != nil {
                values = NativeFlowNetwork.initialValues(name: name, shape: shape, random: &random, architecture: architecture)
            }
            else if architecture.isCompact, architecture.parameterShapes[name] != nil {
                values = NativeCompactNetwork.initialValues(name: name, shape: shape, random: &random, architecture: architecture)
            }
            else if name.hasSuffix(".up.weight") { values = Array(repeating: 0, count: shape.reduce(1, *)) }
            else {
                let fanIn: Int
                if shape.count == 4 { fanIn = shape[1] * shape[2] * shape[3] }
                else { fanIn = allShapes[String(name.dropLast(4)) + "weight"]!.dropFirst().reduce(1, *) }
                values = random.values(count: shape.reduce(1, *), bound: 1 / sqrt(Float(fanIn)))
            }
            parameters[name] = try tensorData(values, shape: shape)
            if options.emaDecay > 0, trainedShapes[name] != nil { initialValuesByName[name] = values }
        }
        var stateShapes: [String: [Int]] = [:]
        for (name, shape) in trainedShapes { stateShapes["first." + name] = shape; stateShapes["second." + name] = shape }
        if let optimizerState { try Self.validate(optimizerState, expected: stateShapes, purpose: "Optimizer state") }
        for (name, shape) in trainedShapes {
            let zeros = Array(repeating: Float(0), count: shape.reduce(1, *))
            accumulation[name] = try tensorData(zeros, shape: shape)
            zeroAccumulation[name] = accumulation[name]
            first[name] = try tensorData(optimizerState?["first." + name]?.values ?? zeros, shape: shape)
            second[name] = try tensorData(optimizerState?["second." + name]?.values ?? zeros, shape: shape)
            if options.emaDecay > 0 {
                emaParameters[name] = try tensorData(emaWeights?[name]?.values ?? initialValuesByName[name]!, shape: shape)
            }
        }
    }

    private func trainingShape(input: [Float], target: [Float], batchSize: Int, height: Int, width: Int) throws -> NativeBatchShape {
        _ = try validateBatch(input: input, target: target, batchSize: batchSize, height: height, width: width)
        // Do not run the large graph even as a throwaway layout probe.
        if let tiles = NativeResidualTiles(architecture: architecture, scalarLoss: options.scalarLoss,
                                           batch: batchSize, height: height, width: width) {
            return NativeBatchShape(batch: 1, height: tiles.tileHeight, width: tiles.tileWidth, tiles: tiles)
        }
        try calibrateLayoutIfEligible(input: input, target: target, batchSize: batchSize, height: height, width: width)
        return NativeBatchShape(batch: batchSize, height: height, width: width)
    }

    private func calibrateLayoutIfEligible(input: [Float], target: [Float], batchSize: Int, height: Int, width: Int) throws {
        guard automaticallySelectLayout, trainingLayoutSelection == nil, min(height, width) >= 512,
              UInt64(device.currentAllocatedSize) < device.recommendedMaxWorkingSetSize,
              UInt64(batchSize) * UInt64(height) * UInt64(width) * UInt64(architecture.width) * 4
                   * UInt64(2 * architecture.blocks + 12)
                   <= (device.recommendedMaxWorkingSetSize - UInt64(device.currentAllocatedSize)) / 2 else {
            return
        }
        let selection = try NativeTrainingLayout.select(architecture: architecture, options: options,
            adapter: adapter, input: input, target: target,
            batch: batchSize, height: height, width: width, weights: { try self.weights() },
            adapters: { try self.adapter.map { _ in try self.adapterWeights() } }, cancellation: cancellation)
        if channelsLast != selection.channelsLast {
            batchGraphs.removeAll()
            fusedGraphs.removeAll()
            evaluationGraphs.removeAll()
            channelsLast = selection.channelsLast
        }
        trainingLayoutSelection = selection
    }

    /// One optimizer update for a single batch. Only large residual batches
    /// need separate backward calls before clipping, optimizer and EMA.
    @discardableResult
    public func trainStep(input: [Float], target: [Float], batchSize: Int, height: Int, width: Int,
                          learningRate: Double) throws -> (loss: Double, gradientNorm: Double) {
        return try autoreleasepool {
            let executionStart = ProcessInfo.processInfo.systemUptime
            try cancellation.check()
            guard accumulatedBatches == 0 else {
                throw NativeTrainingError.invalid("Fused training steps cannot run while accumulated gradients are pending.")
            }
            guard learningRate.isFinite, learningRate >= 0, learningRate <= 1 else {
                throw NativeTrainingError.invalid("A finite learning rate is required for a fused training step.")
            }
            let shape = try trainingShape(input: input, target: target, batchSize: batchSize, height: height, width: width)
            if shape.tiles != nil {
                defer { resetAccumulatedGradients() }
                let loss = try accumulate(input: input, target: target, shape: shape, weight: 1, start: executionStart)
                var measurements = lastExecutionMeasurements!
                let norm = try applyGradients(learningRate: learningRate)
                measurements.include(lastExecutionMeasurements!)
                measurements.totalSeconds = ProcessInfo.processInfo.systemUptime - executionStart
                lastExecutionMeasurements = measurements
                return (loss, norm)
            }
            let compiled = try fusedStepGraph(shape: shape)
            compiled.storage.beginOperation()
            var feeds: [MPSGraphTensor: NativeTensorStorage] = [:]
            for (name, placeholder) in compiled.parameters { feeds[placeholder] = parameters[name]! }
            for name in trainableShapes.keys {
                feeds[compiled.first[name]!] = first[name]!
                feeds[compiled.second[name]!] = second[name]!
                if let emaPlaceholder = compiled.ema[name], let emaValue = emaParameters[name] {
                    feeds[emaPlaceholder] = emaValue
                }
            }
            feeds[compiled.input] = try cachedFeed(input, tensor: compiled.input, storage: compiled.storage)
            feeds[compiled.target] = try cachedFeed(target, tensor: compiled.target, storage: compiled.storage)
            feeds[compiled.rate] = try cachedFeed([Float(learningRate)], tensor: compiled.rate, storage: compiled.storage)
            feeds[compiled.firstCorrection] = try cachedFeed([Float(1 - pow(options.beta1, Double(updateCount + 1)))], tensor: compiled.firstCorrection, storage: compiled.storage)
            feeds[compiled.secondCorrection] = try cachedFeed([Float(1 - pow(options.beta2, Double(updateCount + 1)))], tensor: compiled.secondCorrection, storage: compiled.storage)
            if let clipPlaceholder = compiled.clipThreshold {
                feeds[clipPlaceholder] = try cachedFeed([Float(options.gradientClipThreshold(updateCount: updateCount))], tensor: clipPlaceholder, storage: compiled.storage)
            }
            if let emaPlaceholder = compiled.emaDecayRate {
                feeds[emaPlaceholder] = try cachedFeed([Float(options.effectiveEMADecay(nextUpdateNumber: updateCount + 1))], tensor: emaPlaceholder, storage: compiled.storage)
            }
            try cancellation.check()
            let results = try runGraph(compiled.graph, storage: compiled.storage, feeds: feeds, targets: compiled.targets,
                                       feedSeconds: ProcessInfo.processInfo.systemUptime - executionStart)
            let loss = Double(readScalar(results[compiled.loss]!))
            let norm = Double(readScalar(results[compiled.norm]!))
            let invalidWeights = readScalar(results[compiled.valid]!)
            guard loss.isFinite, norm.isFinite, invalidWeights == 0 else {
                throw NativeTrainingError.nonFinite("Training produced non-finite loss, gradients, or weights. The last finite checkpoint was preserved.")
            }
            try cancellation.check()
            for (name, result) in compiled.updated { parameters[name] = results[result]! }
            for (name, result) in compiled.updatedFirst { first[name] = results[result]! }
            for (name, result) in compiled.updatedSecond { second[name] = results[result]! }
            for (name, result) in compiled.updatedEMA { emaParameters[name] = results[result]! }
            updateCount += 1
            lastExecutionMeasurements?.totalSeconds = ProcessInfo.processInfo.systemUptime - executionStart
            return (loss, norm)
        }
    }

    /// Adds the weighted mean batch gradient. Use batchCount/windowCount for an
    /// accumulation window with a smaller final batch, matching sample means.
    @discardableResult
    public func train(input: [Float], target: [Float], batchSize: Int, height: Int, width: Int, weight: Float = 1) throws -> Double {
        // A detached training worker may run for hours without returning to
        // a run loop. Drain transient Objective-C/Metal graph objects each
        // operation; persistent tensors retain their owned buffers.
        return try autoreleasepool {
            let executionStart = ProcessInfo.processInfo.systemUptime
            try cancellation.check()
            guard weight.isFinite, weight > 0 else { throw NativeTrainingError.invalid("Gradient accumulation weight must be positive and finite.") }
            let shape = try trainingShape(input: input, target: target, batchSize: batchSize, height: height, width: width)
            return try accumulate(input: input, target: target, shape: shape, weight: weight, start: executionStart)
        }
    }

    private func accumulate(input: [Float], target: [Float], shape: NativeBatchShape,
                            weight: Float, start: Double) throws -> Double {
        let compiled = try batchGraph(shape: shape)
        var measurements = NativeGraphExecutionMeasurements()
        var loss = 0.0
        var feedStart = start
        func add(_ rgb: [Float], _ expected: [Float], mask: [Float]?) throws {
            try autoreleasepool {
                try cancellation.check()
                compiled.storage.beginOperation()
                var feeds = parameterFeeds(compiled.parameters, useEMA: false)
                feeds[compiled.input] = try cachedFeed(rgb, tensor: compiled.input, storage: compiled.storage)
                feeds[compiled.target] = try cachedFeed(expected, tensor: compiled.target, storage: compiled.storage)
                if let tile = compiled.tile, let mask {
                    feeds[tile.mask] = try cachedFeed(mask, tensor: tile.mask, storage: compiled.storage)
                }
                feeds[compiled.weight] = try cachedFeed([weight], tensor: compiled.weight, storage: compiled.storage)
                for (name, placeholder) in compiled.accumulators { feeds[placeholder] = accumulation[name]! }
                try cancellation.check()
                let results = try runGraph(compiled.graph, storage: compiled.storage, feeds: feeds, targets: compiled.trainingTargets,
                                           feedSeconds: ProcessInfo.processInfo.systemUptime - feedStart)
                loss += Double(readScalar(results[compiled.loss]!))
                guard loss.isFinite else { throw NativeTrainingError.nonFinite("Training produced a non-finite loss. The previous checkpoint remains intact.") }
                try cancellation.check()
                for (name, result) in compiled.accumulated { accumulation[name] = results[result]! }
                measurements.include(lastExecutionMeasurements!)
                feedStart = ProcessInfo.processInfo.systemUptime
            }
        }
        if let tiles = shape.tiles {
            do {
                try tiles.forEach(input: input, target: target, outputChannels: architecture.outputChannels) {
                    try add($0, $1, mask: $2)
                }
            } catch {
                // A partially written accumulation window must never be applied.
                resetAccumulatedGradients()
                throw error
            }
        } else {
            try add(input, target, mask: nil)
        }
        accumulatedBatches += 1
        measurements.totalSeconds = ProcessInfo.processInfo.systemUptime - start
        lastExecutionMeasurements = measurements
        return loss
    }

    @discardableResult
    public func applyGradients(learningRate: Double) throws -> Double {
        return try autoreleasepool {
            let executionStart = ProcessInfo.processInfo.systemUptime
            try cancellation.check()
            guard learningRate.isFinite, learningRate >= 0, learningRate <= 1, accumulatedBatches > 0 else {
                throw NativeTrainingError.invalid("A finite learning rate and accumulated gradients are required for an optimizer step.")
            }
            let compiled = optimizerGraph
            optimizerStorage.beginOperation()
            var feeds: [MPSGraphTensor: NativeTensorStorage] = [:]
            for name in trainableShapes.keys {
                feeds[compiled.parameters[name]!] = parameters[name]!
                feeds[compiled.gradients[name]!] = accumulation[name]!
                feeds[compiled.first[name]!] = first[name]!
                feeds[compiled.second[name]!] = second[name]!
                if let emaPlaceholder = compiled.ema[name], let emaValue = emaParameters[name] {
                    feeds[emaPlaceholder] = emaValue
                }
            }
            feeds[compiled.rate] = try cachedFeed([Float(learningRate)], tensor: compiled.rate, storage: optimizerStorage)
            feeds[compiled.clipThreshold] = try cachedFeed([Float(options.gradientClipThreshold(updateCount: updateCount))], tensor: compiled.clipThreshold, storage: optimizerStorage)
            feeds[compiled.firstCorrection] = try cachedFeed([Float(1 - pow(options.beta1, Double(updateCount + 1)))], tensor: compiled.firstCorrection, storage: optimizerStorage)
            feeds[compiled.secondCorrection] = try cachedFeed([Float(1 - pow(options.beta2, Double(updateCount + 1)))], tensor: compiled.secondCorrection, storage: optimizerStorage)
            if let emaPlaceholder = compiled.emaDecayRate {
                feeds[emaPlaceholder] = try cachedFeed([Float(options.effectiveEMADecay(nextUpdateNumber: updateCount + 1))], tensor: emaPlaceholder, storage: optimizerStorage)
            }
            let results = try runGraph(compiled.graph, storage: optimizerStorage, feeds: feeds, targets: compiled.targets,
                                       feedSeconds: ProcessInfo.processInfo.systemUptime - executionStart)
            let norm = Double(readScalar(results[compiled.norm]!))
            let invalidWeights = readScalar(results[compiled.valid]!)
            guard norm.isFinite, invalidWeights == 0 else {
                throw NativeTrainingError.nonFinite("Training produced non-finite gradients or weights. The last finite checkpoint was preserved.")
            }
            try cancellation.check()
            for (name, result) in compiled.updated { parameters[name] = results[result]! }
            for (name, result) in compiled.updatedFirst { first[name] = results[result]! }
            for (name, result) in compiled.updatedSecond { second[name] = results[result]! }
            for (name, result) in compiled.updatedEMA { emaParameters[name] = results[result]! }
            updateCount += 1
            resetAccumulatedGradients()
            lastExecutionMeasurements?.totalSeconds = ProcessInfo.processInfo.systemUptime - executionStart
            return norm
        }
    }

    public func resetAccumulatedGradients() {
        accumulation = zeroAccumulation
        accumulatedBatches = 0
    }

    public func evaluate(input: [Float], target: [Float], batchSize: Int, height: Int, width: Int, useEMA: Bool = false) throws -> Double {
        return try autoreleasepool {
            let executionStart = ProcessInfo.processInfo.systemUptime
            try cancellation.check()
            let compiled = try evaluationGraph(input: input, target: target, batchSize: batchSize, height: height, width: width)
            compiled.storage.beginOperation()
            var feeds = parameterFeeds(compiled.parameters, useEMA: useEMA)
            feeds[compiled.input] = try cachedFeed(input, tensor: compiled.input, storage: compiled.storage)
            feeds[compiled.target] = try cachedFeed(target, tensor: compiled.target, storage: compiled.storage)
            let result = try runGraph(compiled.graph, storage: compiled.storage, feeds: feeds, targets: [compiled.loss],
                                      feedSeconds: ProcessInfo.processInfo.systemUptime - executionStart)
            let loss = Double(readScalar(result[compiled.loss]!))
            try cancellation.check()
            guard loss.isFinite else { throw NativeTrainingError.nonFinite("Held-out evaluation produced a non-finite loss.") }
            lastExecutionMeasurements?.totalSeconds = ProcessInfo.processInfo.systemUptime - executionStart
            return loss
        }
    }

    public func predict(input: [Float], batchSize: Int, height: Int, width: Int, useEMA: Bool = false) throws -> [Float] {
        return try autoreleasepool {
            let executionStart = ProcessInfo.processInfo.systemUptime
            try cancellation.check()
            let count = try validateBatch(input: input, target: nil, batchSize: batchSize, height: height, width: width)
            let compiled = try evaluationGraph(input: input, target: nil, batchSize: batchSize, height: height, width: width)
            compiled.storage.beginOperation()
            var feeds = parameterFeeds(compiled.parameters, useEMA: useEMA)
            feeds[compiled.input] = try cachedFeed(input, tensor: compiled.input, storage: compiled.storage)
            let result = try runGraph(compiled.graph, storage: compiled.storage, feeds: feeds, targets: [compiled.prediction],
                                      feedSeconds: ProcessInfo.processInfo.systemUptime - executionStart)
            let values = read(result[compiled.prediction]!, count: count * architecture.outputChannels)
            try cancellation.check()
            guard Self.isAllFinite(values) else { throw NativeTrainingError.nonFinite("Prediction produced non-finite pixels.") }
            lastExecutionMeasurements?.totalSeconds = ProcessInfo.processInfo.systemUptime - executionStart
            return values
        }
    }

    /// Available after cancellation as well, so Stop can save the latest finite
    /// update. No pending partial accumulation is presented as an optimizer step.
    public func weights() throws -> [String: NativeTensor] {
        try export(names: Array(architecture.parameterShapes.keys), from: parameters)
    }
    public func emaWeights() throws -> [String: NativeTensor]? {
        guard options.emaDecay > 0, !emaParameters.isEmpty else { return nil }
        return try export(names: Array(trainableShapes.keys), from: emaParameters)
    }
    public func adapterWeights() throws -> [String: NativeTensor] {
        guard adapter != nil else { throw NativeTrainingError.invalid("This session does not train a LoRA adapter.") }
        return try export(names: Array(trainableShapes.keys), from: parameters)
    }
    public func optimizerState() throws -> [String: NativeTensor] {
        var state: [String: NativeTensor] = [:]
        for (name, shape) in trainableShapes {
            state["first." + name] = NativeTensor(shape: shape, values: read(first[name]!, count: shape.reduce(1, *)))
            state["second." + name] = NativeTensor(shape: shape, values: read(second[name]!, count: shape.reduce(1, *)))
        }
        return state
    }
    public func accumulatedGradients() throws -> [String: NativeTensor] {
        Dictionary(uniqueKeysWithValues: trainableShapes.map { name, shape in
            (name, NativeTensor(shape: shape, values: read(accumulation[name]!, count: shape.reduce(1, *))))
        })
    }

    /// LoRA fusion uses the exact frozen kernels and rank update OIHW, without
    /// replacing or writing the installed base. This path only runs at export.
    public func fusedWeights() throws -> [String: NativeTensor] {
        var result = try weights()
        guard let adapter else { return result }
        let deltas = try adapterWeights()
        let scale = Float(adapter.alpha / Double(adapter.rank))
        for name in architecture.adaptableConvolutionNames {
            try cancellation.check()
            let down = deltas[name + ".down.weight"]!
            let up = deltas[name + ".up.weight"]!
            var kernel = result[name + ".weight"]!
            let fanIn = down.shape.dropFirst().reduce(1, *)
            for output in 0..<kernel.shape[0] {
                for rank in 0..<adapter.rank {
                    let factor = up.values[output * adapter.rank + rank] * scale
                    if factor == 0 { continue }
                    for index in 0..<fanIn { kernel.values[output * fanIn + index] += factor * down.values[rank * fanIn + index] }
                }
            }
            guard Self.isAllFinite(kernel.values) else { throw NativeTrainingError.nonFinite("LoRA fusion produced non-finite weights.") }
            result[name + ".weight"] = kernel
        }
        return result
    }

    private func tensorData(_ values: [Float], shape: [Int]) throws -> NativeTensorStorage {
        return try autoreleasepool {
            // Own the feed's Metal storage explicitly. NSData-backed feeds may be
            // uploaded lazily; short-lived Swift Data must never own live GPU state.
            let buffer = values.withUnsafeBytes {
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            }
            guard let buffer else { throw NativeTrainingError.unavailable("The Apple GPU could not allocate native training tensor storage.") }
            return NativeTensorStorage(data: MPSGraphTensorData(buffer, shape: shape.map(NSNumber.init(value:)), dataType: .float32), backingBuffer: buffer)
        }
    }
    private func cachedFeed(_ values: [Float], tensor: MPSGraphTensor,
                            storage: NativeGraphStorage) throws -> NativeTensorStorage {
        if let existing = storage.feeds[tensor] {
            values.withUnsafeBytes { bytes in
                existing.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
            return NativeTensorStorage(data: MPSGraphTensorData(existing, shape: tensor.shape!, dataType: .float32), backingBuffer: existing)
        }
        let created = try tensorData(values, shape: tensor.shape!.map(\.intValue))
        storage.feeds[tensor] = created.backingBuffer
        storage.feedBufferAllocationCount += 1
        return created
    }
    private func runGraph(_ graph: MPSGraph, storage: NativeGraphStorage,
                          feeds: [MPSGraphTensor: NativeTensorStorage],
                          targets: [MPSGraphTensor], feedSeconds: Double) throws -> [MPSGraphTensor: NativeTensorStorage] {
        let (results, measurements) = try Self.executeGraph(graph, storage: storage, feeds: feeds,
            targets: targets, queue: queue, feedSeconds: feedSeconds)
        lastExecutionMeasurements = measurements
        return results
    }

    static func executeGraph(_ graph: MPSGraph, storage: NativeGraphStorage,
                             feeds: [MPSGraphTensor: NativeTensorStorage], targets: [MPSGraphTensor],
                             queue: MTLCommandQueue, feedSeconds: Double = 0) throws
        -> ([MPSGraphTensor: NativeTensorStorage], NativeGraphExecutionMeasurements) {
        let device = queue.device
        // Automatically allocated target data, fed into another graph without
        // CPU materialization, produced allocation-dependent gradients at full
        // resolution despite an identical loss. Preserve explicit, zeroed output
        // buffers; no CPU gradient readback is required.
        let setupStart = ProcessInfo.processInfo.systemUptime
        var measurements = NativeGraphExecutionMeasurements()
        measurements.feedSeconds = feedSeconds
        measurements.feedBufferAllocationCount = storage.feedBufferAllocationCount
        var results: [MPSGraphTensor: NativeTensorStorage] = [:]
        let activeBuffers = Set(feeds.values.map { ObjectIdentifier($0.backingBuffer) })
        guard let initialization = queue.makeCommandBuffer(), let blit = initialization.makeBlitCommandEncoder() else {
            throw NativeTrainingError.unavailable("The Apple GPU could not initialize native training result storage.")
        }
        for tensor in targets {
            guard let shape = tensor.shape, shape.allSatisfy({ $0.intValue > 0 }), tensor.dataType == .float32 else {
                blit.endEncoding()
                throw NativeTrainingError.invalid("Native training requires fixed float32 result shapes.")
            }
            let byteCount = max(1, shape.reduce(1) { $0 * $1.intValue }) * MemoryLayout<Float>.size
            let buffer: MTLBuffer
            if let reusable = storage.results[tensor]?.first(where: { !activeBuffers.contains(ObjectIdentifier($0)) }) {
                buffer = reusable
            } else {
                // Only the latest result for a target can be a feed. A third
                // slot would indicate an ownership bug rather than justify
                // unbounded cache growth.
                guard (storage.results[tensor]?.count ?? 0) < 2 else {
                    blit.endEncoding()
                    throw NativeTrainingError.invalid("Native training result storage overlaps active inputs.")
                }
                guard let created = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
                    blit.endEncoding()
                    throw NativeTrainingError.unavailable("The Apple GPU could not allocate native training result storage.")
                }
                buffer = created
                storage.results[tensor, default: []].append(buffer)
                measurements.resultBufferAllocationCount += 1
            }
            let result = NativeTensorStorage(data: MPSGraphTensorData(buffer, shape: shape, dataType: .float32), backingBuffer: buffer)
            blit.fill(buffer: result.backingBuffer, range: 0..<byteCount, value: 0)
            results[tensor] = result
        }
        blit.endEncoding()
        let graphFeeds = feeds.mapValues(\.data)
        let graphResults = results.mapValues(\.data)
        measurements.resultSetupSeconds = ProcessInfo.processInfo.systemUptime - setupStart
        let waitStart = ProcessInfo.processInfo.systemUptime
        initialization.commit()
        initialization.waitUntilCompleted()
        measurements.waitSeconds = ProcessInfo.processInfo.systemUptime - waitStart
        guard initialization.status == .completed else {
            throw NativeTrainingError.unavailable("The Apple GPU could not initialize native training results: \(initialization.error?.localizedDescription ?? "command did not complete").")
        }
        let runStart = ProcessInfo.processInfo.systemUptime
        // A blocking graph.run can return after a command abort with partially
        // zeroed outputs and no Swift error. Never consume those as gradients,
        // predictions or updated weights. MPS can commit and continue while
        // encoding, so check both the original and final command buffers.
        guard let first = queue.makeCommandBuffer() else {
            throw NativeTrainingError.unavailable("The Apple GPU could not schedule a training step.")
        }
        let command = MPSCommandBuffer(commandBuffer: first)
        try withExtendedLifetime((feeds, results)) {
            graph.encode(to: command, feeds: graphFeeds, targetOperations: nil, resultsDictionary: graphResults,
                         executionDescriptor: nil)
            let last = command.rootCommandBuffer
            measurements.encodingSeconds = ProcessInfo.processInfo.systemUptime - runStart
            let wait = ProcessInfo.processInfo.systemUptime
            command.commit()
            command.waitUntilCompleted()
            measurements.waitSeconds += ProcessInfo.processInfo.systemUptime - wait
            for buffer in [first, last] where buffer.status != .completed {
                let detail = buffer.error?.localizedDescription ?? "command did not complete"
                throw NativeTrainingError.unavailable("The GPU interrupted training. The incomplete result was discarded. \(detail)")
            }
        }
        measurements.totalSeconds = feedSeconds + ProcessInfo.processInfo.systemUptime - setupStart
        return (results, measurements)
    }
    private func readScalar(_ tensor: NativeTensorStorage) -> Float {
        let start = ProcessInfo.processInfo.systemUptime
        let value = withExtendedLifetime(tensor) {
            tensor.backingBuffer.contents().load(as: Float.self)
        }
        lastExecutionMeasurements?.scalarReadSeconds += ProcessInfo.processInfo.systemUptime - start
        return value
    }
    private func read(_ tensor: NativeTensorStorage, count: Int) -> [Float] {
        withExtendedLifetime(tensor) { read(tensor.data, count: count) }
    }
    private func read(_ tensor: MPSGraphTensorData, count: Int) -> [Float] {
        return autoreleasepool {
            var values = Array(repeating: Float(0), count: count)
            values.withUnsafeMutableBytes { tensor.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil) }
            return values
        }
    }
    private func export(names: [String], from storage: [String: NativeTensorStorage]) throws -> [String: NativeTensor] {
        var result: [String: NativeTensor] = [:]
        for name in names {
            let shape = shapes[name]!
            let values = read(storage[name]!, count: shape.reduce(1, *))
            guard Self.isAllFinite(values) else { throw NativeTrainingError.nonFinite("Cannot checkpoint non-finite weights.") }
            result[name] = NativeTensor(shape: shape, values: values)
        }
        return result
    }
    private func parameterFeeds(_ placeholders: [String: MPSGraphTensor], useEMA: Bool) -> [MPSGraphTensor: NativeTensorStorage] {
        Dictionary(uniqueKeysWithValues: placeholders.map { name, placeholder in
            let storage = (useEMA ? emaParameters[name] : nil) ?? parameters[name]!
            return (placeholder, storage)
        })
    }
    private func enforceTrainingGraphBudget() {
        let allocated = UInt64(device.currentAllocatedSize)
        let threshold = device.recommendedMaxWorkingSetSize / 3
        if batchGraphs.count + fusedGraphs.count >= 2 || (allocated > threshold && (!batchGraphs.isEmpty || !fusedGraphs.isEmpty)) {
            batchGraphs.removeAll()
            fusedGraphs.removeAll()
        }
    }
    private func batchGraph(shape: NativeBatchShape) throws -> NativeBatchGraph {
        if let compiled = batchGraphs[shape] { return compiled }
        try cancellation.check()
        enforceTrainingGraphBudget()
        let compiled = NativeBatchGraph(shape: shape, architecture: architecture, shapes: shapes,
            trainable: Set(trainableShapes.keys), adapter: adapter, channelsLast: channelsLast,
            scalarLoss: options.scalarLoss)
        batchGraphs[shape] = compiled
        return compiled
    }
    private func fusedStepGraph(shape: NativeBatchShape) throws -> NativeFusedStepGraph {
        if let compiled = fusedGraphs[shape] { return compiled }
        try cancellation.check()
        enforceTrainingGraphBudget()
        let compiled = NativeFusedStepGraph(shape: shape, architecture: architecture, shapes: shapes,
            trainable: Set(trainableShapes.keys), adapter: adapter, channelsLast: channelsLast,
            options: options)
        fusedGraphs[shape] = compiled
        return compiled
    }
    private func evaluationGraph(input: [Float], target: [Float]?, batchSize: Int, height: Int, width: Int) throws -> NativeEvaluationGraph {
        _ = try validateBatch(input: input, target: target, batchSize: batchSize, height: height, width: width)
        let shape = NativeBatchShape(batch: batchSize, height: height, width: width)
        if let compiled = evaluationGraphs[shape] { return compiled }
        try cancellation.check()
        let allocated = UInt64(device.currentAllocatedSize)
        if evaluationGraphs.count >= 2 || (allocated > device.recommendedMaxWorkingSetSize / 2 && !evaluationGraphs.isEmpty) {
            evaluationGraphs.removeAll()
        }
        let compiled = NativeEvaluationGraph(shape: shape, architecture: architecture, shapes: shapes,
            adapter: adapter, channelsLast: channelsLast, scalarLoss: options.scalarLoss)
        evaluationGraphs[shape] = compiled
        return compiled
    }
    private func validateBatch(input: [Float], target: [Float]?, batchSize: Int, height: Int, width: Int) throws -> Int {
        guard (1...256).contains(batchSize), (1...8192).contains(height), (1...8192).contains(width) else {
            throw NativeTrainingError.invalid("Invalid native batch dimensions.")
        }
        if !architecture.supportsGrid(height: height, width: width) {
            if let spec = architecture.flowSpec {
                throw NativeTrainingError.invalid("Flow U-Net v2 requires native dimensions of at least \(spec.minimumGridSize) pixels and multiples of \(spec.gridMultiple).")
            }
            throw NativeTrainingError.invalid("Compact NAF needs native dimensions of at least 32 pixels and multiples of 8. Choose a matching native crop; originals are unchanged.")
        }
        let pixels = batchSize * height * width
        guard input.count == pixels * architecture.product.inputChannels, target == nil || target!.count == pixels * architecture.outputChannels else {
            throw NativeTrainingError.invalid("Native NCHW input or target shape does not match its pixels.")
        }
        guard (architecture.isGenerator ? Self.isAllFinite(input) : Self.isUnitRangeAndFinite(input)),
              target == nil || (architecture.isGenerator ? Self.isAllFinite(target!) : Self.isUnitRangeAndFinite(target!)) else {
            throw NativeTrainingError.invalid(architecture.isGenerator
                ? "Generator input and target tensors must contain finite float32 values."
                : "Native input and target pixels must be finite values in [0,1].")
        }
        return pixels
    }
    private static func isUnitRangeAndFinite(_ values: [Float]) -> Bool {
        values.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return true }
            let count = buffer.count
            let zero = SIMD8<Float>(repeating: 0)
            let one = SIMD8<Float>(repeating: 1)
            let allTrue = SIMDMask<SIMD8<Int32>>(repeating: true)
            var index = 0
            // IEEE-754 comparisons with NaN evaluate false; ±Inf fail [0,1].
            while index + 8 <= count {
                let vector = UnsafeRawPointer(base.advanced(by: index)).loadUnaligned(as: SIMD8<Float>.self)
                if ((vector .>= zero) .& (vector .<= one)) != allTrue { return false }
                index += 8
            }
            while index < count {
                let value = base[index]
                if !(value >= 0 && value <= 1) { return false }
                index += 1
            }
            return true
        }
    }
    private static func isAllFinite(_ values: [Float]) -> Bool {
        values.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return true }
            let count = values.count
            let expMask = SIMD8<UInt32>(repeating: 0x7f80_0000)
            var index = 0
            while index + 8 <= count {
                let bits = base.advanced(by: index * 4).loadUnaligned(as: SIMD8<UInt32>.self)
                if any((bits & expMask) .== expMask) { return false }
                index += 8
            }
            while index < count {
                let bits = base.advanced(by: index * 4).loadUnaligned(as: UInt32.self)
                if (bits & 0x7f80_0000) == 0x7f80_0000 { return false }
                index += 1
            }
            return true
        }
    }
    private static func validate(_ values: [String: NativeTensor], expected: [String: [Int]], purpose: String) throws {
        guard Set(values.keys) == Set(expected.keys) else { throw NativeTrainingError.invalid("\(purpose) parameter names do not match the saved architecture.") }
        for (name, shape) in expected {
            guard values[name]!.shape == shape, values[name]!.values.count == shape.reduce(1, *), Self.isAllFinite(values[name]!.values) else {
                throw NativeTrainingError.invalid("\(purpose) tensor \(name) has an incompatible shape or non-finite values.")
            }
        }
    }
}
