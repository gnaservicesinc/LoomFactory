import Foundation
import MetalPerformanceShadersGraph

/// Loss contracts are versioned independently of the unchanged inference graph.
/// Existing checkpoints retain their recorded objective unless explicitly changed.
public enum NativeScalarLoss: String, Codable, CaseIterable, Sendable {
    case absoluteV1 = "absolute-v1"
    case logitCrossEntropyV2 = "logit-cross-entropy-v2"
    case nativeDetailV3 = "native-detail-v3"
    case linearDetailV1 = "linear-detail-v1"
    case squaredStructureV1 = "squared-structure-v1"
    case sharpDetailV2 = "sharp-detail-v2"
    case flowVelocityMSEV2 = "flow-velocity-mse-v2"

    public var isCompactObjective: Bool {
        self == .linearDetailV1 || self == .squaredStructureV1 || self == .sharpDetailV2
    }

    public var isFlowV2Objective: Bool {
        self == .flowVelocityMSEV2
    }

    public var displayName: String {
        switch self {
        case .absoluteV1: "L1 Absolute Error"
        case .logitCrossEntropyV2: "Logit Cross-Entropy"
        case .nativeDetailV3: "Native Detail (experimental)"
        case .linearDetailV1: "Linear L1 + Detail"
        case .squaredStructureV1: "Squared Structure (experimental)"
        case .sharpDetailV2: "Multi-Scale & Diagonal L1 (experimental)"
        case .flowVelocityMSEV2: "Rectified-Flow Velocity MSE"
        }
    }
}

public struct NativeTrainingOptions: Sendable, Equatable {
    public let optimizer: String
    public let weightDecay: Double
    public let excludeNormAndBiasFromWeightDecay: Bool
    public let beta1: Double
    public let beta2: Double
    public let momentum: Double
    public let gradientClipNorm: Double
    public let gradientClipPolicy: String
    public let gradientClipWarmupStartNorm: Double
    public let gradientClipWarmupUpdates: Int
    public let emaDecay: Double
    public let scalarLoss: NativeScalarLoss
    public init(optimizer: String = "adamw", weightDecay: Double = 0.01, beta1: Double = 0.9,
                beta2: Double = 0.999, momentum: Double = 0.9, gradientClipNorm: Double = 1,
                gradientClipPolicy: String = "fixed", gradientClipWarmupStartNorm: Double = 0.25,
                gradientClipWarmupUpdates: Int = 100,
                scalarLoss: NativeScalarLoss = .absoluteV1,
                excludeNormAndBiasFromWeightDecay: Bool = false,
                emaDecay: Double = 0) throws {
        let activeBeta1 = optimizer == "sgd" ? 0.9 : beta1
        let activeBeta2 = optimizer == "sgd" ? 0.999 : beta2
        let activeMomentum = optimizer == "sgd" ? momentum : 0.9
        let activeClipNorm = gradientClipPolicy == "off" ? 0 : gradientClipNorm
        let usesWarmup = gradientClipPolicy == "warmup" && activeClipNorm > 0
        let activeWarmupStart = usesWarmup ? gradientClipWarmupStartNorm : 0.25
        let activeWarmupUpdates = usesWarmup ? gradientClipWarmupUpdates : 100
        guard ["adamw", "adam", "sgd", "lion"].contains(optimizer), weightDecay.isFinite,
              (0...10).contains(weightDecay), ["fixed", "warmup", "off"].contains(gradientClipPolicy),
              activeClipNorm.isFinite, (0...1_000_000).contains(activeClipNorm),
              activeWarmupStart.isFinite, activeWarmupStart > 0,
              !usesWarmup || activeWarmupStart <= activeClipNorm,
              (1...1_000_000).contains(activeWarmupUpdates),
              emaDecay.isFinite, emaDecay == 0 || (emaDecay >= 0.5 && emaDecay < 1.0),
              activeBeta1.isFinite, activeBeta2.isFinite, (0..<1).contains(activeBeta1), (0..<1).contains(activeBeta2),
              activeMomentum.isFinite, (0...1).contains(activeMomentum) else {
            throw NativeTrainingError.invalid("Invalid native optimizer settings.")
        }
        self.optimizer = optimizer; self.weightDecay = weightDecay
        self.excludeNormAndBiasFromWeightDecay = excludeNormAndBiasFromWeightDecay
        self.beta1 = activeBeta1; self.beta2 = activeBeta2; self.momentum = activeMomentum
        self.gradientClipNorm = activeClipNorm; self.gradientClipPolicy = gradientClipPolicy
        self.gradientClipWarmupStartNorm = activeWarmupStart; self.gradientClipWarmupUpdates = activeWarmupUpdates
        self.emaDecay = emaDecay
        self.scalarLoss = scalarLoss
    }

    public var isClippingDisabled: Bool { gradientClipPolicy == "off" || gradientClipNorm == 0 }

    /// Dense convolution weights (and LoRA adapters) receive weight decay;
    /// biases, normalization affines, residual branch scales and depthwise
    /// spatial filters are excluded when selective decay is enabled.
    public static func shouldApplyWeightDecay(parameterName: String) -> Bool {
        if parameterName.hasSuffix(".bias") || parameterName.contains(".norm")
            || parameterName.hasSuffix(".beta") || parameterName.hasSuffix(".gamma")
            || parameterName == "stem_scale" || parameterName.hasSuffix(".depthwise.weight") {
            return false
        }
        return true
    }

    /// Bias-free warmup EMA decay matching standard vision restoration training.
    public func effectiveEMADecay(nextUpdateNumber: Int) -> Double {
        guard emaDecay > 0 else { return 0 }
        let step = Double(max(1, nextUpdateNumber))
        return min(emaDecay, (1.0 + step) / (10.0 + step))
    }

    /// The threshold for the next update. Warmup starts tight and reaches the
    /// final cap after this many successful updates. Restored step counts keep
    /// their progress; accumulated batches and skipped updates do not advance it.
    /// This is a tunable global-norm schedule, not delta-GClip or a lower bound.
    public func gradientClipThreshold(updateCount: Int) -> Double {
        guard gradientClipPolicy != "off", gradientClipNorm > 0 else { return 0 }
        guard gradientClipPolicy == "warmup" else { return gradientClipNorm }
        let completed = min(max(0, updateCount), gradientClipWarmupUpdates)
        let fraction = Double(completed) / Double(gradientClipWarmupUpdates)
        return gradientClipWarmupStartNorm + (gradientClipNorm - gradientClipWarmupStartNorm) * fraction
    }
    public static func learningRate(base: Double, step: Int, totalSteps: Int, stepsPerEpoch: Int,
                                    warmupEpochs: Int, schedule: String, minimumRatio: Double,
                                    warmupUpdates: Int = 0) -> Double {
        let clampedStep = max(0, step)
        let warmupSteps = warmupUpdates > 0 ? warmupUpdates : max(0, warmupEpochs) * max(0, stepsPerEpoch)
        if warmupSteps > 0 && clampedStep < warmupSteps {
            return base * Double(clampedStep + 1) / Double(warmupSteps)
        }
        let decaySteps = max(1, totalSteps - warmupSteps)
        let postWarmup = max(0, clampedStep - warmupSteps)
        switch schedule {
        case "cosine":
            let fraction = decaySteps > 1 ? min(1.0, max(0.0, Double(postWarmup) / Double(decaySteps - 1))) : 0.0
            return base * (minimumRatio + (1 - minimumRatio) * (1 + cos(.pi * fraction)) / 2)
        case "wsd":
            // A single update must reach the base rate before any cooldown.
            guard decaySteps > 1 else { return base }
            let cooldownSteps = max(1, Int((Double(decaySteps) * 0.25).rounded()))
            let holdSteps = max(0, decaySteps - cooldownSteps)
            if postWarmup < holdSteps { return base }
            let fraction = cooldownSteps > 1 ? min(1.0, max(0.0, Double(postWarmup - holdSteps) / Double(cooldownSteps - 1))) : 1.0
            return base * (minimumRatio + (1 - minimumRatio) * (1 + cos(.pi * fraction)) / 2)
        case "cosine_restarts":
            let cycle1 = max(1, decaySteps / 3)
            let cycle2 = max(1, decaySteps - cycle1)
            let (position, length) = postWarmup < cycle1
                ? (postWarmup, cycle1)
                : (min(postWarmup - cycle1, cycle2 - 1), cycle2)
            let fraction = length > 1 ? min(1.0, max(0.0, Double(position) / Double(length - 1))) : 0.0
            return base * (minimumRatio + (1 - minimumRatio) * (1 + cos(.pi * fraction)) / 2)
        default:
            return base
        }
    }
}

struct NativeOptimizerOutputs {
    let norm: MPSGraphTensor
    let valid: MPSGraphTensor
    let updated: [String: MPSGraphTensor]
    let updatedFirst: [String: MPSGraphTensor]
    let updatedSecond: [String: MPSGraphTensor]
    let updatedEMA: [String: MPSGraphTensor]
}

extension MPSGraph {
    /// Shared Metal optimizer subgraph used by both the two-graph accumulation
    /// path (`NativeOptimizerGraph`) and the fused single-step path.
    func buildOptimizerSubgraph(
        sortedNames: [String],
        parameters: [String: MPSGraphTensor],
        gradients: [String: MPSGraphTensor],
        first: [String: MPSGraphTensor],
        second: [String: MPSGraphTensor],
        ema: [String: MPSGraphTensor],
        rate: MPSGraphTensor,
        firstCorrection: MPSGraphTensor,
        secondCorrection: MPSGraphTensor,
        clipThreshold: MPSGraphTensor?,
        emaDecayRate: MPSGraphTensor?,
        options: NativeTrainingOptions
    ) -> NativeOptimizerOutputs {
        // Overflow-safe global L2 norm across all trainable gradients: rescale
        // by max(|g|) before squaring so finite large gradients cannot overflow
        // Float32 (~3.4e38) when gradient clipping is off.
        var maxAbs = scalar(0)
        for name in sortedNames {
            let absMax = reductionMaximum(with: absolute(with: gradients[name]!, name: nil), axes: nil, name: nil)
            maxAbs = maximum(maxAbs, reshape(absMax, shape: [], name: nil), name: nil)
        }
        let safeDivisor = maximum(maxAbs, scalar(1e-30), name: nil)
        var scaledSum = scalar(0)
        for name in sortedNames {
            let normalizedGrad = division(gradients[name]!, safeDivisor, name: nil)
            let reduce = reductionSum(with: square(with: normalizedGrad, name: nil), axes: nil, name: nil)
            scaledSum = addition(scaledSum, reshape(reduce, shape: [], name: nil), name: nil)
        }
        let norm = multiplication(safeDivisor, squareRoot(with: scaledSum, name: nil), name: "gradient_norm")

        // One scale for the entire accumulated gradient vector preserves its
        // direction; when clipping is statically disabled skip the multiply.
        let scale: MPSGraphTensor?
        if let clipThreshold, !options.isClippingDisabled {
            let clippedScale = minimum(scalar(1), division(clipThreshold,
                addition(norm, scalar(1e-6), name: nil), name: nil), name: nil)
            scale = select(predicate: greaterThan(clipThreshold, scalar(0), name: nil),
                trueTensor: clippedScale, falseTensor: scalar(1), name: nil)
        } else {
            scale = nil
        }

        var updated: [String: MPSGraphTensor] = [:]
        var updatedFirst: [String: MPSGraphTensor] = [:]
        var updatedSecond: [String: MPSGraphTensor] = [:]
        var updatedEMA: [String: MPSGraphTensor] = [:]
        var finite = scalar(0)

        let oneMinusEMADecay = emaDecayRate.map { subtraction(scalar(1), $0, name: nil) }

        for name in sortedNames {
            let parameter = parameters[name]!
            var gradient = scale.map { multiplication(gradients[name]!, $0, name: nil) } ?? gradients[name]!
            let applyDecay = options.weightDecay > 0
                && (!options.excludeNormAndBiasFromWeightDecay || NativeTrainingOptions.shouldApplyWeightDecay(parameterName: name))
            if applyDecay && (options.optimizer == "adam" || options.optimizer == "sgd") {
                gradient = addition(gradient, scaled(parameter, options.weightDecay), name: nil)
            }
            var paramFiniteMask: MPSGraphTensor?
            func trackFinite(_ tensor: MPSGraphTensor) {
                let isTensorFinite = isFinite(with: tensor, name: nil)
                paramFiniteMask = paramFiniteMask.map { logicalAND($0, isTensorFinite, name: nil) } ?? isTensorFinite
            }
            let direction: MPSGraphTensor
            let oldFirst = first[name]!
            if options.optimizer == "sgd" {
                let buffer = addition(scaled(oldFirst, options.momentum), gradient, name: nil)
                updatedFirst[name] = buffer
                trackFinite(buffer)
                direction = buffer
            } else if options.optimizer == "lion" {
                let blend = addition(scaled(oldFirst, options.beta1), scaled(gradient, 1 - options.beta1), name: nil)
                direction = sign(with: blend, name: nil)
                let nextFirst = addition(scaled(oldFirst, options.beta2), scaled(gradient, 1 - options.beta2), name: nil)
                updatedFirst[name] = nextFirst
                trackFinite(nextFirst)
            } else {
                let moment = addition(scaled(oldFirst, options.beta1), scaled(gradient, 1 - options.beta1), name: nil)
                let variance = addition(scaled(second[name]!, options.beta2),
                    scaled(square(with: gradient, name: nil), 1 - options.beta2), name: nil)
                updatedFirst[name] = moment; updatedSecond[name] = variance
                trackFinite(moment)
                trackFinite(variance)
                let correctedMoment = division(moment, firstCorrection, name: nil)
                let denominator = addition(squareRoot(with: division(variance, secondCorrection, name: nil), name: nil), scalar(1e-8), name: nil)
                direction = division(correctedMoment, denominator, name: nil)
            }
            var value = parameter
            if applyDecay && (options.optimizer == "adamw" || options.optimizer == "lion") {
                let decay = subtraction(scalar(1), scaled(rate, options.weightDecay), name: nil)
                value = multiplication(value, decay, name: nil)
            }
            let nextParameter = subtraction(value, multiplication(rate, direction, name: nil), name: nil)
            updated[name] = nextParameter
            trackFinite(nextParameter)

            if let emaDecayRate, let oneMinusEMADecay, let oldEMA = ema[name] {
                let nextEMA = addition(
                    multiplication(oldEMA, emaDecayRate, name: nil),
                    multiplication(nextParameter, oneMinusEMADecay, name: nil),
                    name: nil)
                updatedEMA[name] = nextEMA
                trackFinite(nextEMA)
            }
            if let paramFiniteMask {
                let invalid = select(predicate: paramFiniteMask, trueTensor: scalar(0), falseTensor: scalar(1), name: nil)
                let proof = reductionMaximum(with: invalid, axes: nil, name: nil)
                finite = addition(finite, reshape(proof, shape: [], name: nil), name: nil)
            }
        }
        return NativeOptimizerOutputs(norm: norm, valid: finite, updated: updated,
            updatedFirst: updatedFirst, updatedSecond: updatedSecond, updatedEMA: updatedEMA)
    }
}

/// All optimizer arithmetic stays on Metal. First/second moments and optional
/// EMA weights are fed back as GPU tensor data, rather than round-tripping
/// millions of weights through Swift.
final class NativeOptimizerGraph {
    let graph = MPSGraph()
    var parameters: [String: MPSGraphTensor] = [:]
    var gradients: [String: MPSGraphTensor] = [:]
    var first: [String: MPSGraphTensor] = [:]
    var second: [String: MPSGraphTensor] = [:]
    var ema: [String: MPSGraphTensor] = [:]
    var updated: [String: MPSGraphTensor] = [:]
    var updatedFirst: [String: MPSGraphTensor] = [:]
    var updatedSecond: [String: MPSGraphTensor] = [:]
    var updatedEMA: [String: MPSGraphTensor] = [:]
    let rate: MPSGraphTensor
    let firstCorrection: MPSGraphTensor
    let secondCorrection: MPSGraphTensor
    let clipThreshold: MPSGraphTensor
    let emaDecayRate: MPSGraphTensor?
    let norm: MPSGraphTensor
    let valid: MPSGraphTensor

    init(shapes: [String: [Int]], options: NativeTrainingOptions) {
        rate = graph.placeholder(shape: [], dataType: .float32, name: "learning_rate")
        firstCorrection = graph.placeholder(shape: [], dataType: .float32, name: "bias_correction_1")
        secondCorrection = graph.placeholder(shape: [], dataType: .float32, name: "bias_correction_2")
        clipThreshold = graph.placeholder(shape: [], dataType: .float32, name: "gradient_clip_threshold")
        emaDecayRate = options.emaDecay > 0 ? graph.placeholder(shape: [], dataType: .float32, name: "ema_decay") : nil
        let sortedNames = shapes.keys.sorted()
        for name in sortedNames {
            let shape = shapes[name]!.map(NSNumber.init(value:))
            parameters[name] = graph.placeholder(shape: shape, dataType: .float32, name: name)
            gradients[name] = graph.placeholder(shape: shape, dataType: .float32, name: "gradient." + name)
            first[name] = graph.placeholder(shape: shape, dataType: .float32, name: "first." + name)
            second[name] = graph.placeholder(shape: shape, dataType: .float32, name: "second." + name)
            if options.emaDecay > 0 {
                ema[name] = graph.placeholder(shape: shape, dataType: .float32, name: "ema." + name)
            }
        }
        let outputs = graph.buildOptimizerSubgraph(
            sortedNames: sortedNames, parameters: parameters, gradients: gradients,
            first: first, second: second, ema: ema,
            rate: rate, firstCorrection: firstCorrection, secondCorrection: secondCorrection,
            clipThreshold: clipThreshold, emaDecayRate: emaDecayRate, options: options)
        norm = outputs.norm; valid = outputs.valid
        updated = outputs.updated; updatedFirst = outputs.updatedFirst
        updatedSecond = outputs.updatedSecond; updatedEMA = outputs.updatedEMA
    }
    var targets: [MPSGraphTensor] {
        [norm, valid] + updated.keys.sorted().compactMap { updated[$0] }
            + updatedFirst.keys.sorted().compactMap { updatedFirst[$0] }
            + updatedSecond.keys.sorted().compactMap { updatedSecond[$0] }
            + updatedEMA.keys.sorted().compactMap { updatedEMA[$0] }
    }
}
