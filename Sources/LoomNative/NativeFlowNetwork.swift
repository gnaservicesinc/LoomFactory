import Foundation
import MetalPerformanceShadersGraph

/// Dedicated Float32 Flow U-Net v2 with sinusoidal time embeddings, AdaGN,
/// bottleneck multi-head self-attention, circular wrap padding, lossless
/// DCR space-to-depth / depth-to-space stems, and Flow v2.4 directional strips
/// with toroidal harmonic RoPE axial & bottleneck attention.
public enum NativeFlowNetwork {
    public enum Version: String, Sendable, Equatable {
        case v2, v21, v22, v23, v24
    }

    public struct Spec: Sendable, Equatable {
        public let version: Version
        public let dataChannels: Int
        public let conditioningChannels: Int
        public let patchSize: Int
        public let channelMultipliers: [Int]
        public let useBottleneckAttention: Bool
        public let usesXPrediction: Bool
        public let usesVarianceScaling: Bool
        public let usesConditioningResidual: Bool
        public let velocityDenomMin: Float
        public let usesEDMPreconditioning: Bool
        public let edmSigmaData: Float
        public let axialContextMinLevel: Int?
        public let usesAntiAliasedDownsample: Bool
        public let directionalStripLevels: Set<Int>
        public let axialAttentionLevels: Set<Int>
        public let usesBottleneckAxialAttention: Bool
        public let usesBottleneck2DRoPE: Bool
        public let usesStructuralEdgeLoss: Bool
        public let groups: Int = 8
        public let attentionHeads: Int = 4
        public let timeFreqCount: Int = 32
        public var spatialInputChannels: Int { dataChannels + conditioningChannels }
        public var timeInputDim: Int { timeFreqCount * 2 }
        public var downsampleCount: Int { max(0, channelMultipliers.count - 1) }
        public var downsampleKernel: Int { usesAntiAliasedDownsample ? 3 : 2 }
        public var gridMultiple: Int { patchSize * (1 << downsampleCount) }
        public var minimumGridSize: Int { max(32, gridMultiple) }
        public func hasAxialContext(atLevel level: Int) -> Bool {
            guard let minLevel = axialContextMinLevel else { return false }
            return level >= minLevel
        }
        public var hasBottleneckAxialContext: Bool { axialContextMinLevel != nil }
        public func hasDirectionalStrip(atLevel level: Int) -> Bool {
            directionalStripLevels.contains(level)
        }
        public func hasAxialAttention(atLevel level: Int) -> Bool {
            axialAttentionLevels.contains(level)
        }

        public init(version: Version = .v2,
                    dataChannels: Int, conditioningChannels: Int, patchSize: Int,
                    channelMultipliers: [Int], useBottleneckAttention: Bool,
                    usesXPrediction: Bool = false, usesVarianceScaling: Bool = false,
                    usesConditioningResidual: Bool = false, velocityDenomMin: Float = 0.05,
                    usesEDMPreconditioning: Bool = false, edmSigmaData: Float = 0.5,
                    axialContextMinLevel: Int? = nil,
                    usesAntiAliasedDownsample: Bool = false,
                    directionalStripLevels: Set<Int> = [],
                    axialAttentionLevels: Set<Int> = [],
                    usesBottleneckAxialAttention: Bool = false,
                    usesBottleneck2DRoPE: Bool = false,
                    usesStructuralEdgeLoss: Bool = false) {
            self.version = version
            self.dataChannels = dataChannels
            self.conditioningChannels = conditioningChannels
            self.patchSize = patchSize
            self.channelMultipliers = channelMultipliers
            self.useBottleneckAttention = useBottleneckAttention
            self.usesXPrediction = usesXPrediction
            self.usesVarianceScaling = usesVarianceScaling
            self.usesConditioningResidual = usesConditioningResidual
            self.velocityDenomMin = velocityDenomMin
            self.usesEDMPreconditioning = usesEDMPreconditioning
            self.edmSigmaData = edmSigmaData
            self.axialContextMinLevel = axialContextMinLevel
            self.usesAntiAliasedDownsample = usesAntiAliasedDownsample
            self.directionalStripLevels = directionalStripLevels
            self.axialAttentionLevels = axialAttentionLevels
            self.usesBottleneckAxialAttention = usesBottleneckAxialAttention
            self.usesBottleneck2DRoPE = usesBottleneck2DRoPE
            self.usesStructuralEdgeLoss = usesStructuralEdgeLoss
        }
    }

    public static func spec(for identifier: String) -> Spec? {
        switch identifier {
        case NativeArchitecture.diffuseFlowUNetV2Identifier:
            Spec(version: .v2, dataChannels: 3, conditioningChannels: 0, patchSize: 4,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true)
        case NativeArchitecture.diffuseCascadeBaseV2Identifier:
            Spec(version: .v2, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true)
        case NativeArchitecture.diffuseCascadeRefinerV2Identifier:
            Spec(version: .v2, dataChannels: 3, conditioningChannels: 3, patchSize: 2,
                 channelMultipliers: [1, 2, 3, 4], useBottleneckAttention: false)
        case NativeArchitecture.pbrFlowUNetV2Identifier:
            Spec(version: .v2, dataChannels: 8, conditioningChannels: 0, patchSize: 4,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true)
        case NativeArchitecture.pbrCascadeBaseV2Identifier:
            Spec(version: .v2, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true)
        case NativeArchitecture.pbrCascadeRefinerV2Identifier:
            Spec(version: .v2, dataChannels: 8, conditioningChannels: 8, patchSize: 2,
                 channelMultipliers: [1, 2, 3, 4], useBottleneckAttention: false)
        case NativeArchitecture.diffuseFlowUNetV21Identifier:
            Spec(version: .v21, dataChannels: 3, conditioningChannels: 0, patchSize: 4,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: true, usesVarianceScaling: true, usesConditioningResidual: false, velocityDenomMin: 0.05)
        case NativeArchitecture.diffuseCascadeBaseV21Identifier:
            Spec(version: .v21, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: true, usesVarianceScaling: true, usesConditioningResidual: false, velocityDenomMin: 0.05)
        case NativeArchitecture.diffuseCascadeRefinerV21Identifier:
            Spec(version: .v21, dataChannels: 3, conditioningChannels: 3, patchSize: 2,
                 channelMultipliers: [1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: true, usesVarianceScaling: true, usesConditioningResidual: true, velocityDenomMin: 0.05)
        case NativeArchitecture.pbrFlowUNetV21Identifier:
            Spec(version: .v21, dataChannels: 8, conditioningChannels: 0, patchSize: 4,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: true, usesVarianceScaling: true, usesConditioningResidual: false, velocityDenomMin: 0.05)
        case NativeArchitecture.pbrCascadeBaseV21Identifier:
            Spec(version: .v21, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: true, usesVarianceScaling: true, usesConditioningResidual: false, velocityDenomMin: 0.05)
        case NativeArchitecture.pbrCascadeRefinerV21Identifier:
            Spec(version: .v21, dataChannels: 8, conditioningChannels: 8, patchSize: 2,
                 channelMultipliers: [1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: true, usesVarianceScaling: true, usesConditioningResidual: true, velocityDenomMin: 0.05)
        case NativeArchitecture.diffuseFlowUNetV22Identifier:
            Spec(version: .v22, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false)
        case NativeArchitecture.diffuseCascadeBaseV22Identifier:
            Spec(version: .v22, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false)
        case NativeArchitecture.diffuseCascadeRefinerV22Identifier:
            Spec(version: .v22, dataChannels: 3, conditioningChannels: 3, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false)
        case NativeArchitecture.pbrFlowUNetV22Identifier:
            Spec(version: .v22, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false)
        case NativeArchitecture.pbrCascadeBaseV22Identifier:
            Spec(version: .v22, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false)
        case NativeArchitecture.pbrCascadeRefinerV22Identifier:
            Spec(version: .v22, dataChannels: 8, conditioningChannels: 8, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false)
        case NativeArchitecture.diffuseFlowUNetV23Identifier:
            Spec(version: .v23, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: 3)
        case NativeArchitecture.diffuseCascadeBaseV23Identifier:
            Spec(version: .v23, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: 2)
        case NativeArchitecture.diffuseCascadeRefinerV23Identifier:
            Spec(version: .v23, dataChannels: 3, conditioningChannels: 3, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: true,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: 2)
        case NativeArchitecture.pbrFlowUNetV23Identifier:
            Spec(version: .v23, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: 3)
        case NativeArchitecture.pbrCascadeBaseV23Identifier:
            Spec(version: .v23, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: 2)
        case NativeArchitecture.pbrCascadeRefinerV23Identifier:
            Spec(version: .v23, dataChannels: 8, conditioningChannels: 8, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: true,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: 2)
        case NativeArchitecture.diffuseFlowUNetV24Identifier:
            Spec(version: .v24, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: nil,
                 usesAntiAliasedDownsample: true, directionalStripLevels: [2, 3, 4],
                 axialAttentionLevels: [4, 5], usesBottleneckAxialAttention: false,
                 usesBottleneck2DRoPE: true, usesStructuralEdgeLoss: true)
        case NativeArchitecture.diffuseCascadeBaseV24Identifier:
            Spec(version: .v24, dataChannels: 3, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: nil,
                 usesAntiAliasedDownsample: true, directionalStripLevels: [1, 2],
                 axialAttentionLevels: [2, 3], usesBottleneckAxialAttention: false,
                 usesBottleneck2DRoPE: true, usesStructuralEdgeLoss: true)
        case NativeArchitecture.diffuseCascadeRefinerV24Identifier:
            Spec(version: .v24, dataChannels: 3, conditioningChannels: 3, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: true,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: nil,
                 usesAntiAliasedDownsample: true, directionalStripLevels: [2, 3],
                 axialAttentionLevels: [4], usesBottleneckAxialAttention: true,
                 usesBottleneck2DRoPE: false, usesStructuralEdgeLoss: true)
        case NativeArchitecture.pbrFlowUNetV24Identifier:
            Spec(version: .v24, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: nil,
                 usesAntiAliasedDownsample: true, directionalStripLevels: [2, 3, 4],
                 axialAttentionLevels: [4, 5], usesBottleneckAxialAttention: false,
                 usesBottleneck2DRoPE: true, usesStructuralEdgeLoss: true)
        case NativeArchitecture.pbrCascadeBaseV24Identifier:
            Spec(version: .v24, dataChannels: 8, conditioningChannels: 0, patchSize: 1,
                 channelMultipliers: [1, 2, 3, 4, 4], useBottleneckAttention: true,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: false,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: nil,
                 usesAntiAliasedDownsample: true, directionalStripLevels: [1, 2],
                 axialAttentionLevels: [2, 3], usesBottleneckAxialAttention: false,
                 usesBottleneck2DRoPE: true, usesStructuralEdgeLoss: true)
        case NativeArchitecture.pbrCascadeRefinerV24Identifier:
            Spec(version: .v24, dataChannels: 8, conditioningChannels: 8, patchSize: 1,
                 channelMultipliers: [1, 1, 2, 3, 4], useBottleneckAttention: false,
                 usesXPrediction: false, usesVarianceScaling: true, usesConditioningResidual: true,
                 usesEDMPreconditioning: true, edmSigmaData: 0.5, axialContextMinLevel: nil,
                 usesAntiAliasedDownsample: true, directionalStripLevels: [2, 3],
                 axialAttentionLevels: [4], usesBottleneckAxialAttention: true,
                 usesBottleneck2DRoPE: false, usesStructuralEdgeLoss: true)
        default:
            nil
        }
    }

    static let sinusoidalFrequencies: [Float] = (0..<32).map { k in
        Float(exp(-log(10_000.0) * Double(k) / 32.0) * 1000.0)
    }

    public static func toroidalRoPEAngles(pairCount: Int) -> [Float] {
        (0..<pairCount).map { m in
            Float(2.0 * Double.pi * Double((m % 32) + 1))
        }
    }

    static func toroidalRoPECosSin(pairCount: Int, length: Int) -> (cos: [Float], sin: [Float]) {
        let harmonics = toroidalRoPEAngles(pairCount: pairCount)
        var cosArr = [Float](repeating: 0, count: pairCount * length)
        var sinArr = [Float](repeating: 0, count: pairCount * length)
        for m in 0..<pairCount {
            let omega = harmonics[m]
            for pos in 0..<length {
                let angle = Double(Float(pos) / Float(length)) * Double(omega)
                cosArr[m * length + pos] = Float(Foundation.cos(angle))
                sinArr[m * length + pos] = Float(Foundation.sin(angle))
            }
        }
        return (cosArr, sinArr)
    }

    public static func parameterShapes(width: Int, spec: Spec) -> [String: [Int]] {
        var shapes: [String: [Int]] = [:]
        let tDim = width * 4
        let patchArea = spec.patchSize * spec.patchSize

        func convolution(_ name: String, _ incoming: Int, _ outgoing: Int, kernelH: Int, kernelW: Int, groups: Int = 1) {
            shapes[name + ".weight"] = [outgoing, incoming / groups, kernelH, kernelW]
            shapes[name + ".bias"] = [1, outgoing, 1, 1]
        }
        func convolution(_ name: String, _ incoming: Int, _ outgoing: Int, kernel: Int = 1) {
            convolution(name, incoming, outgoing, kernelH: kernel, kernelW: kernel)
        }
        func norm(_ name: String, _ channels: Int) {
            shapes[name + ".weight"] = [1, channels, 1, 1]
            shapes[name + ".bias"] = [1, channels, 1, 1]
        }
        func resBlock(_ name: String, _ inC: Int, _ outC: Int) {
            norm(name + ".norm1", inC)
            convolution(name + ".conv1", inC, outC, kernel: 3)
            convolution(name + ".time", tDim, outC * 2, kernel: 1)
            norm(name + ".norm2", outC)
            convolution(name + ".conv2", outC, outC, kernel: 3)
            if inC != outC {
                convolution(name + ".skip", inC, outC, kernel: 1)
            }
        }
        func axialContext(_ prefix: String, _ channels: Int) {
            norm(prefix + ".axial.norm", channels)
            convolution(prefix + ".axial.row", channels, channels, kernelH: 3, kernelW: 1)
            convolution(prefix + ".axial.col", channels, channels, kernelH: 1, kernelW: 3)
            convolution(prefix + ".axial.global", channels, channels, kernel: 1)
            convolution(prefix + ".axial.out", channels, channels, kernel: 1)
        }
        func directionalStrip(_ prefix: String, _ channels: Int) {
            norm(prefix + ".strip.norm", channels)
            convolution(prefix + ".strip.horiz.depthwise", channels, channels, kernelH: 1, kernelW: 7, groups: channels)
            convolution(prefix + ".strip.vert.depthwise", channels, channels, kernelH: 7, kernelW: 1, groups: channels)
            convolution(prefix + ".strip.mix", channels * 3, channels * 2, kernel: 1)
            convolution(prefix + ".strip.out", channels, channels, kernel: 1)
        }
        func axialAttention(_ prefix: String, _ channels: Int) {
            for branch in ["row_attn", "col_attn"] {
                let bPrefix = prefix + "." + branch
                norm(bPrefix + ".norm", channels)
                convolution(bPrefix + ".qkv", channels, channels * 3, kernel: 1)
                convolution(bPrefix + ".proj", channels, channels, kernel: 1)
            }
        }

        convolution("time.fc1", spec.timeInputDim, tDim, kernel: 1)
        convolution("time.fc2", tDim, tDim, kernel: 1)
        convolution("input", spec.spatialInputChannels * patchArea, width, kernel: 3)

        var currentC = width
        let levelCount = spec.channelMultipliers.count
        for level in 0..<levelCount {
            let outC = width * spec.channelMultipliers[level]
            resBlock("encoder.\(level)", currentC, outC)
            if spec.hasAxialContext(atLevel: level) {
                axialContext("encoder.\(level)", outC)
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                directionalStrip("encoder.\(level)", outC)
            }
            if spec.hasAxialAttention(atLevel: level) {
                axialAttention("encoder.\(level)", outC)
            }
            currentC = outC
            if level < levelCount - 1 {
                convolution("down.\(level)", outC, outC, kernel: spec.downsampleKernel)
            }
        }

        let midC = currentC
        resBlock("middle.0", midC, midC)
        if spec.hasBottleneckAxialContext {
            axialContext("middle.0", midC)
        }
        if spec.useBottleneckAttention {
            norm("middle.attn.norm", midC)
            convolution("middle.attn.qkv", midC, midC * 3, kernel: 1)
            convolution("middle.attn.proj", midC, midC, kernel: 1)
        } else if spec.usesBottleneckAxialAttention {
            axialAttention("middle", midC)
        }
        resBlock("middle.1", midC, midC)
        if spec.hasBottleneckAxialContext {
            axialContext("middle.1", midC)
        }

        for level in (0..<levelCount).reversed() {
            let levelC = width * spec.channelMultipliers[level]
            if level < levelCount - 1 {
                let prevC = width * spec.channelMultipliers[level + 1]
                convolution("up.\(level)", prevC, levelC, kernel: 3)
            }
            resBlock("decoder.\(level)", 2 * levelC, levelC)
            if spec.hasAxialContext(atLevel: level) {
                axialContext("decoder.\(level)", levelC)
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                directionalStrip("decoder.\(level)", levelC)
            }
            if spec.hasAxialAttention(atLevel: level) {
                axialAttention("decoder.\(level)", levelC)
            }
        }

        norm("output.norm", width)
        convolution("output", width, spec.dataChannels * patchArea, kernel: 3)
        return shapes
    }

    public static func convolutionNames(spec: Spec) -> [String] {
        var names: [String] = ["time.fc1", "time.fc2", "input"]
        func appendResBlock(_ prefix: String, hasSkip: Bool) {
            names.append(prefix + ".conv1")
            names.append(prefix + ".time")
            names.append(prefix + ".conv2")
            if hasSkip { names.append(prefix + ".skip") }
        }
        func appendAxialContext(_ prefix: String) {
            names.append(prefix + ".axial.row")
            names.append(prefix + ".axial.col")
            names.append(prefix + ".axial.global")
            names.append(prefix + ".axial.out")
        }
        func appendDirectionalStrip(_ prefix: String) {
            names.append(prefix + ".strip.horiz.depthwise")
            names.append(prefix + ".strip.vert.depthwise")
            names.append(prefix + ".strip.mix")
            names.append(prefix + ".strip.out")
        }
        func appendAxialAttention(_ prefix: String) {
            names.append(prefix + ".row_attn.qkv")
            names.append(prefix + ".row_attn.proj")
            names.append(prefix + ".col_attn.qkv")
            names.append(prefix + ".col_attn.proj")
        }
        let levelCount = spec.channelMultipliers.count
        var currentMult = 1
        for level in 0..<levelCount {
            let outMult = spec.channelMultipliers[level]
            appendResBlock("encoder.\(level)", hasSkip: currentMult != outMult)
            if spec.hasAxialContext(atLevel: level) {
                appendAxialContext("encoder.\(level)")
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                appendDirectionalStrip("encoder.\(level)")
            }
            if spec.hasAxialAttention(atLevel: level) {
                appendAxialAttention("encoder.\(level)")
            }
            currentMult = outMult
            if level < levelCount - 1 {
                names.append("down.\(level)")
            }
        }
        appendResBlock("middle.0", hasSkip: false)
        if spec.hasBottleneckAxialContext {
            appendAxialContext("middle.0")
        }
        if spec.useBottleneckAttention {
            names.append("middle.attn.qkv")
            names.append("middle.attn.proj")
        } else if spec.usesBottleneckAxialAttention {
            appendAxialAttention("middle")
        }
        appendResBlock("middle.1", hasSkip: false)
        if spec.hasBottleneckAxialContext {
            appendAxialContext("middle.1")
        }
        for level in (0..<levelCount).reversed() {
            if level < levelCount - 1 {
                names.append("up.\(level)")
            }
            appendResBlock("decoder.\(level)", hasSkip: true)
            if spec.hasAxialContext(atLevel: level) {
                appendAxialContext("decoder.\(level)")
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                appendDirectionalStrip("decoder.\(level)")
            }
            if spec.hasAxialAttention(atLevel: level) {
                appendAxialAttention("decoder.\(level)")
            }
        }
        names.append("output")
        return names
    }

    static func initialWeights(architecture: NativeArchitecture, seed: UInt64) -> [String: NativeTensor] {
        var random = NativeRandom(state: seed)
        var result: [String: NativeTensor] = [:]
        let shapes = architecture.parameterShapes
        for name in shapes.keys.sorted() {
            let shape = shapes[name]!
            result[name] = NativeTensor(shape: shape,
                                        values: initialValues(name: name, shape: shape, random: &random, architecture: architecture))
        }
        return result
    }

    static func initialValues(name: String, shape: [Int], random: inout NativeRandom,
                              architecture: NativeArchitecture) -> [Float] {
        let count = shape.reduce(1, *)
        if name.contains(".norm"), name.hasSuffix(".weight") { return Array(repeating: 1, count: count) }
        if name.contains(".norm"), name.hasSuffix(".bias") { return Array(repeating: 0, count: count) }
        if name.hasSuffix(".conv2.bias")
            || name.hasSuffix(".proj.weight") || name.hasSuffix(".proj.bias")
            || name.hasSuffix(".axial.out.weight") || name.hasSuffix(".axial.out.bias")
            || name.hasSuffix(".strip.out.weight") || name.hasSuffix(".strip.out.bias")
            || name.hasSuffix(".time.bias")
            || (architecture.flowSpec?.usesVarianceScaling == true && name.hasSuffix(".time.weight"))
            || name == "output.weight" || name == "output.bias" {
            return Array(repeating: 0, count: count)
        }
        if name.hasSuffix(".bias") { return Array(repeating: 0, count: count) }
        let isDepthwise = name.contains(".depthwise.")
        let incoming = shape[1] * shape[2] * shape[3]
        let outgoing = (isDepthwise ? 1 : shape[0]) * shape[2] * shape[3]
        let scale: Float = name.hasSuffix(".conv2.weight") ? 0.1 : 1.0
        let limit = sqrt(Float(6) / Float(incoming + outgoing)) * scale
        return (0..<count).map { _ in
            let unit = Float(random.next() >> 40) / Float(1 << 24)
            return (unit * 2 - 1) * limit
        }
    }
}

extension MPSGraph {
    /// Numerically stable last-axis softmax built from an O(log N) pairwise
    /// `maximum` reduction tree plus `exp` / `sum`. Avoids `MPSGraph.softMax`
    /// whose autodiff fallback leaks Metal buffers on every training step while
    /// preserving exact Float32 forward and gradient semantics (and avoiding
    /// `reductionMaximum`, whose MPSGraph gradient is unimplemented).
    func stableSoftMaxLastAxis(_ x: MPSGraphTensor) -> MPSGraphTensor {
        let shape = x.shape!.map(\.intValue)
        let rank = shape.count
        let lastAxis = rank - 1
        let strides = Array(repeating: 1, count: rank).map(NSNumber.init(value:))
        var currentMax = x
        var length = shape[lastAxis]
        while length > 1 {
            let half = length / 2
            let evenLength = half * 2
            let startsA = Array(repeating: 0, count: rank).map(NSNumber.init(value:))
            var endsA = shape
            endsA[lastAxis] = half
            var startsB = Array(repeating: 0, count: rank)
            startsB[lastAxis] = half
            var endsB = shape
            endsB[lastAxis] = evenLength
            let left = sliceTensor(currentMax, starts: startsA,
                                   ends: endsA.map(NSNumber.init(value:)), strides: strides, name: nil)
            let right = sliceTensor(currentMax, starts: startsB.map(NSNumber.init(value:)),
                                    ends: endsB.map(NSNumber.init(value:)), strides: strides, name: nil)
            var merged = maximum(left, right, name: nil)
            if evenLength < length {
                var startsRem = Array(repeating: 0, count: rank)
                startsRem[lastAxis] = evenLength
                var endsRem = shape
                endsRem[lastAxis] = length
                let remainder = sliceTensor(currentMax, starts: startsRem.map(NSNumber.init(value:)),
                                            ends: endsRem.map(NSNumber.init(value:)), strides: strides, name: nil)
                merged = concatTensors([merged, remainder], dimension: lastAxis, name: nil)
                length = half + 1
            } else {
                length = half
            }
            currentMax = merged
        }
        let shifted = subtraction(x, currentMax, name: nil)
        let exponents = exponent(with: shifted, name: nil)
        let denominator = reductionSum(with: exponents, axis: lastAxis, name: nil)
        return division(exponents, denominator, name: nil)
    }

    /// Dedicated NCHW Float32 Flow U-Net v2 forward graph.
    func flowUNetNetwork(input: MPSGraphTensor, architecture: NativeArchitecture,
                         parameters: [String: MPSGraphTensor]) -> MPSGraphTensor {
        let spec = architecture.flowSpec!
        let width = architecture.width
        let inputShape = input.shape!.map(\.intValue)
        let batch = inputShape[0]
        let height = inputShape[2]
        let gridWidth = inputShape[3]
        let spatialChannels = spec.spatialInputChannels

        func silu(_ x: MPSGraphTensor) -> MPSGraphTensor {
            multiplication(x, sigmoid(with: x, name: nil), name: nil)
        }

        func conv(_ x: MPSGraphTensor, _ name: String, stride: Int = 1, groups: Int = 1) -> MPSGraphTensor {
            let desc = MPSGraphConvolution2DOpDescriptor(
                strideInX: stride, strideInY: stride,
                dilationRateInX: 1, dilationRateInY: 1, groups: groups,
                paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
                paddingStyle: .explicit, dataLayout: .NCHW, weightsLayout: .OIHW
            )!
            let c = convolution2D(x, weights: parameters[name + ".weight"]!, descriptor: desc, name: nil)
            return addition(c, parameters[name + ".bias"]!, name: nil)
        }

        func circularPadH(_ x: MPSGraphTensor, pad: Int) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], h = shape[2], w = shape[3]
            let top = sliceTensor(x, starts: [0, 0, NSNumber(value: h - pad), 0],
                                  ends: [NSNumber(value: b), NSNumber(value: c), NSNumber(value: h), NSNumber(value: w)],
                                  strides: [1, 1, 1, 1], name: nil)
            let bottom = sliceTensor(x, starts: [0, 0, 0, 0],
                                     ends: [NSNumber(value: b), NSNumber(value: c), NSNumber(value: pad), NSNumber(value: w)],
                                     strides: [1, 1, 1, 1], name: nil)
            return concatTensors([top, x, bottom], dimension: 2, name: nil)
        }

        func circularPadW(_ x: MPSGraphTensor, pad: Int) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], h = shape[2], w = shape[3]
            let left = sliceTensor(x, starts: [0, 0, 0, NSNumber(value: w - pad)],
                                   ends: [NSNumber(value: b), NSNumber(value: c), NSNumber(value: h), NSNumber(value: w)],
                                   strides: [1, 1, 1, 1], name: nil)
            let right = sliceTensor(x, starts: [0, 0, 0, 0],
                                    ends: [NSNumber(value: b), NSNumber(value: c), NSNumber(value: h), NSNumber(value: pad)],
                                    strides: [1, 1, 1, 1], name: nil)
            return concatTensors([left, x, right], dimension: 3, name: nil)
        }

        func circularPadH1(_ x: MPSGraphTensor) -> MPSGraphTensor { circularPadH(x, pad: 1) }
        func circularPadW1(_ x: MPSGraphTensor) -> MPSGraphTensor { circularPadW(x, pad: 1) }

        func circularPadTop1Left1(_ x: MPSGraphTensor) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], h = shape[2], w = shape[3]
            let top = sliceTensor(x, starts: [0, 0, NSNumber(value: h - 1), 0],
                                  ends: [NSNumber(value: b), NSNumber(value: c), NSNumber(value: h), NSNumber(value: w)],
                                  strides: [1, 1, 1, 1], name: nil)
            let padH = concatTensors([top, x], dimension: 2, name: nil)
            let left = sliceTensor(padH, starts: [0, 0, 0, NSNumber(value: w - 1)],
                                   ends: [NSNumber(value: b), NSNumber(value: c), NSNumber(value: h + 1), NSNumber(value: w)],
                                   strides: [1, 1, 1, 1], name: nil)
            return concatTensors([left, padH], dimension: 3, name: nil)
        }

        func circularPad1(_ x: MPSGraphTensor) -> MPSGraphTensor {
            circularPadW1(circularPadH1(x))
        }

        func circularConv3x3(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            conv(circularPad1(x), name, stride: 1)
        }

        func groupNorm(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], h = shape[2], w = shape[3]
            let g = spec.groups
            let grouped = reshape(x, shape: [b * g, c / g, h, w].map(NSNumber.init(value:)), name: nil)
            let meanVal = mean(of: grouped, axes: [1, 2, 3], name: nil)
            let centered = subtraction(grouped, meanVal, name: nil)
            let variance = mean(of: square(with: centered, name: nil), axes: [1, 2, 3], name: nil)
            let invStd = reciprocalSquareRoot(addition(variance, scalar(1e-5), name: nil), name: nil)
            let normed = reshape(multiplication(centered, invStd, name: nil),
                                 shape: [b, c, h, w].map(NSNumber.init(value:)), name: nil)
            return addition(multiplication(normed, parameters[name + ".weight"]!, name: nil),
                            parameters[name + ".bias"]!, name: nil)
        }

        func spaceToDepth(_ x: MPSGraphTensor, blockSize p: Int) -> MPSGraphTensor {
            guard p > 1 else { return x }
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], h = shape[2], w = shape[3]
            let hp = h / p, wp = w / p
            let unstacked = reshape(x, shape: [b, c, hp, p, wp, p].map(NSNumber.init(value:)), name: nil)
            let permuted = transpose(unstacked, permutation: [0, 3, 5, 1, 2, 4], name: nil)
            return reshape(permuted, shape: [b, p * p * c, hp, wp].map(NSNumber.init(value:)), name: nil)
        }

        func depthToSpace(_ x: MPSGraphTensor, blockSize p: Int) -> MPSGraphTensor {
            guard p > 1 else { return x }
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1] / (p * p), hp = shape[2], wp = shape[3]
            let unstacked = reshape(x, shape: [b, p, p, c, hp, wp].map(NSNumber.init(value:)), name: nil)
            let permuted = transpose(unstacked, permutation: [0, 3, 4, 1, 5, 2], name: nil)
            return reshape(permuted, shape: [b, c, hp * p, wp * p].map(NSNumber.init(value:)), name: nil)
        }

        func nearestRepeat2x(_ x: MPSGraphTensor) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            return resize(x, size: [NSNumber(value: shape[2] * 2), NSNumber(value: shape[3] * 2)],
                          mode: .nearest, centerResult: true, alignCorners: false, layout: .NCHW, name: nil)
        }

        let invSqrt2 = 1.0 / sqrt(2.0)

        func resBlock(_ x: MPSGraphTensor, timeEmbed: MPSGraphTensor, _ name: String, inC: Int, outC: Int) -> MPSGraphTensor {
            let norm1 = groupNorm(x, name + ".norm1")
            var h = circularConv3x3(silu(norm1), name + ".conv1")
            let mod = conv(timeEmbed, name + ".time")
            let parts = split(mod, numSplits: 2, axis: 1, name: nil)
            let scale = addition(scalar(1), parts[0], name: nil)
            let shift = parts[1]
            h = addition(multiplication(groupNorm(h, name + ".norm2"), scale, name: nil), shift, name: nil)
            h = circularConv3x3(silu(h), name + ".conv2")
            let skip = (inC == outC) ? x : conv(spec.usesVarianceScaling ? norm1 : x, name + ".skip")
            let sum = addition(skip, h, name: nil)
            return spec.usesVarianceScaling ? scaled(sum, invSqrt2) : sum
        }

        func axialContext(_ x: MPSGraphTensor, _ prefix: String) -> MPSGraphTensor {
            let normed = groupNorm(x, prefix + ".axial.norm")
            let rowAvg = mean(of: normed, axes: [3], name: nil)
            let rowFeat = conv(circularPadH1(rowAvg), prefix + ".axial.row")
            let colAvg = mean(of: normed, axes: [2], name: nil)
            let colFeat = conv(circularPadW1(colAvg), prefix + ".axial.col")
            let globalAvg = mean(of: normed, axes: [2, 3], name: nil)
            let globalFeat = conv(globalAvg, prefix + ".axial.global")
            let combined = silu(addition(addition(rowFeat, colFeat, name: nil), globalFeat, name: nil))
            return addition(x, conv(combined, prefix + ".axial.out"), name: nil)
        }

        func directionalStrip(_ x: MPSGraphTensor, _ prefix: String, channels: Int) -> MPSGraphTensor {
            let normed = groupNorm(x, prefix + ".strip.norm")
            let horiz = conv(circularPadW(normed, pad: 3), prefix + ".strip.horiz.depthwise", stride: 1, groups: channels)
            let vert = conv(circularPadH(normed, pad: 3), prefix + ".strip.vert.depthwise", stride: 1, groups: channels)
            let stacked = concatTensors([normed, horiz, vert], dimension: 1, name: nil)
            let mixed = conv(stacked, prefix + ".strip.mix")
            let parts = split(mixed, numSplits: 2, axis: 1, name: nil)
            let gated = multiplication(parts[0], silu(parts[1]), name: nil)
            return addition(x, conv(gated, prefix + ".strip.out"), name: nil)
        }

        func apply1DToroidalRoPE(_ t: MPSGraphTensor, length: Int, pairCount: Int) -> MPSGraphTensor {
            let tables = NativeFlowNetwork.toroidalRoPECosSin(pairCount: pairCount, length: length)
            let cosTensor = constant(tables.cos.withUnsafeBytes { Data($0) },
                                     shape: [1, 1, NSNumber(value: pairCount), NSNumber(value: length)], dataType: .float32)
            let sinTensor = constant(tables.sin.withUnsafeBytes { Data($0) },
                                     shape: [1, 1, NSNumber(value: pairCount), NSNumber(value: length)], dataType: .float32)
            let halves = split(t, numSplits: 2, axis: 2, name: nil)
            let x0 = halves[0], x1 = halves[1]
            let rot0 = subtraction(multiplication(x0, cosTensor, name: nil),
                                   multiplication(x1, sinTensor, name: nil), name: nil)
            let rot1 = addition(multiplication(x0, sinTensor, name: nil),
                                multiplication(x1, cosTensor, name: nil), name: nil)
            return concatTensors([rot0, rot1], dimension: 2, name: nil)
        }

        func apply2DToroidalRoPE(_ t: MPSGraphTensor, height: Int, width: Int, quarterDim: Int) -> MPSGraphTensor {
            let yTables = NativeFlowNetwork.toroidalRoPECosSin(pairCount: quarterDim, length: height)
            let xTables = NativeFlowNetwork.toroidalRoPECosSin(pairCount: quarterDim, length: width)
            let cosY = constant(yTables.cos.withUnsafeBytes { Data($0) },
                                shape: [1, NSNumber(value: quarterDim), NSNumber(value: height), 1], dataType: .float32)
            let sinY = constant(yTables.sin.withUnsafeBytes { Data($0) },
                                shape: [1, NSNumber(value: quarterDim), NSNumber(value: height), 1], dataType: .float32)
            let cosX = constant(xTables.cos.withUnsafeBytes { Data($0) },
                                shape: [1, NSNumber(value: quarterDim), 1, NSNumber(value: width)], dataType: .float32)
            let sinX = constant(xTables.sin.withUnsafeBytes { Data($0) },
                                shape: [1, NSNumber(value: quarterDim), 1, NSNumber(value: width)], dataType: .float32)
            let quarters = split(t, numSplits: 4, axis: 1, name: nil)
            let ry0 = subtraction(multiplication(quarters[0], cosY, name: nil),
                                  multiplication(quarters[1], sinY, name: nil), name: nil)
            let ry1 = addition(multiplication(quarters[0], sinY, name: nil),
                               multiplication(quarters[1], cosY, name: nil), name: nil)
            let rx0 = subtraction(multiplication(quarters[2], cosX, name: nil),
                                  multiplication(quarters[3], sinX, name: nil), name: nil)
            let rx1 = addition(multiplication(quarters[2], sinX, name: nil),
                               multiplication(quarters[3], cosX, name: nil), name: nil)
            return concatTensors([ry0, ry1, rx0, rx1], dimension: 1, name: nil)
        }

        func axialAttention(_ x: MPSGraphTensor, _ prefix: String) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], h = shape[2], w = shape[3]
            let heads = spec.attentionHeads
            let headDim = c / heads
            let pairCount = headDim / 2
            let attnScale = 1.0 / sqrt(Double(headDim))

            // Attend along the contiguous last spatial axis; column attention transposes H<->W around it.
            func attendLastAxis(_ input: MPSGraphTensor, _ attnPrefix: String, rows: Int, cols: Int) -> MPSGraphTensor {
                let qkv = conv(groupNorm(input, attnPrefix + ".norm"), attnPrefix + ".qkv")
                let parts = split(qkv, numSplits: 3, axis: 1, name: nil)
                func toTokens(_ t: MPSGraphTensor) -> MPSGraphTensor {
                    let r = reshape(t, shape: [b * heads, headDim, rows, cols].map(NSNumber.init(value:)), name: nil)
                    return transpose(r, permutation: [0, 2, 1, 3], name: nil)
                }
                let q = apply1DToroidalRoPE(toTokens(parts[0]), length: cols, pairCount: pairCount)
                let k = apply1DToroidalRoPE(toTokens(parts[1]), length: cols, pairCount: pairCount)
                let v = toTokens(parts[2])
                let qT = transposeTensor(q, dimension: 2, withDimension: 3, name: nil)
                let scores = scaled(matrixMultiplication(primary: qT, secondary: k, name: nil), attnScale)
                let attn = stableSoftMaxLastAxis(scores)
                let attnT = transposeTensor(attn, dimension: 2, withDimension: 3, name: nil)
                let attended = matrixMultiplication(primary: v, secondary: attnT, name: nil)
                let restored = reshape(transpose(attended, permutation: [0, 2, 1, 3], name: nil),
                                       shape: [b, c, rows, cols].map(NSNumber.init(value:)), name: nil)
                return conv(restored, attnPrefix + ".proj")
            }

            let afterRow = addition(x, attendLastAxis(x, prefix + ".row_attn", rows: h, cols: w), name: nil)
            let afterRowT = transpose(afterRow, permutation: [0, 1, 3, 2], name: nil)
            let colDeltaT = attendLastAxis(afterRowT, prefix + ".col_attn", rows: w, cols: h)
            let colDelta = transpose(colDeltaT, permutation: [0, 1, 3, 2], name: nil)
            return addition(afterRow, colDelta, name: nil)
        }

        func selfAttention(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let shape = x.shape!.map(\.intValue)
            let b = shape[0], c = shape[1], hb = shape[2], wb = shape[3]
            let heads = spec.attentionHeads
            let headDim = c / heads
            let tokens = hb * wb
            let h = groupNorm(x, name + ".norm")
            let qkv = conv(h, name + ".qkv")
            let parts = split(qkv, numSplits: 3, axis: 1, name: nil)
            let rawQ: MPSGraphTensor
            let rawK: MPSGraphTensor
            if spec.usesBottleneck2DRoPE {
                let quarterDim = headDim / 4
                let qGrid = reshape(parts[0], shape: [b * heads, headDim, hb, wb].map(NSNumber.init(value:)), name: nil)
                let kGrid = reshape(parts[1], shape: [b * heads, headDim, hb, wb].map(NSNumber.init(value:)), name: nil)
                rawQ = apply2DToroidalRoPE(qGrid, height: hb, width: wb, quarterDim: quarterDim)
                rawK = apply2DToroidalRoPE(kGrid, height: hb, width: wb, quarterDim: quarterDim)
            } else {
                rawQ = parts[0]
                rawK = parts[1]
            }
            let q = reshape(rawQ, shape: [b, heads, headDim, tokens].map(NSNumber.init(value:)), name: nil)
            let k = reshape(rawK, shape: [b, heads, headDim, tokens].map(NSNumber.init(value:)), name: nil)
            let v = reshape(parts[2], shape: [b, heads, headDim, tokens].map(NSNumber.init(value:)), name: nil)
            let qT = transposeTensor(q, dimension: 2, withDimension: 3, name: nil)
            let attnScale = 1.0 / sqrt(Double(headDim))
            let scores = scaled(matrixMultiplication(primary: qT, secondary: k, name: nil), attnScale)
            let attn = stableSoftMaxLastAxis(scores)
            let attnT = transposeTensor(attn, dimension: 2, withDimension: 3, name: nil)
            let attended = matrixMultiplication(primary: v, secondary: attnT, name: nil)
            let restored = reshape(attended, shape: [b, c, hb, wb].map(NSNumber.init(value:)), name: nil)
            return addition(x, conv(restored, name + ".proj"), name: nil)
        }

        // Split spatial planes from scalar time plane
        let spatial = sliceTensor(input, starts: [0, 0, 0, 0],
                                  ends: [batch, spatialChannels, height, gridWidth].map(NSNumber.init(value:)),
                                  strides: [1, 1, 1, 1], name: nil)
        let timePlane = sliceTensor(input, starts: [0, NSNumber(value: spatialChannels), 0, 0],
                                    ends: [batch, spatialChannels + 1, height, gridWidth].map(NSNumber.init(value:)),
                                    strides: [1, 1, 1, 1], name: nil)
        let tScalar = mean(of: timePlane, axes: [2, 3], name: nil)

        // Sinusoidal time embedding + 2-layer SiLU MLP
        let freqBytes = NativeFlowNetwork.sinusoidalFrequencies.withUnsafeBytes { Data($0) }
        let freqs = constant(freqBytes, shape: [1, 32, 1, 1], dataType: .float32)
        let angles = multiplication(tScalar, freqs, name: nil)
        let sinCos = concatTensors([sin(with: angles, name: nil), cos(with: angles, name: nil)], dimension: 1, name: nil)
        let timeEmbed = silu(conv(silu(conv(sinCos, "time.fc1")), "time.fc2"))

        // EDM preconditioning input scaling (preserves O(1) variance across t in [0, 1])
        struct EDMState {
            let residual: MPSGraphTensor
            let condData: MPSGraphTensor?
            let oneMinusT: MPSGraphTensor
            let sigmaSq: Double
            let denomSq: MPSGraphTensor
            let denom: MPSGraphTensor
        }
        let edmState: EDMState?
        let unetSpatialInput: MPSGraphTensor
        if spec.usesEDMPreconditioning {
            let noisyData: MPSGraphTensor
            let condData: MPSGraphTensor?
            if spec.conditioningChannels > 0 {
                noisyData = sliceTensor(spatial, starts: [0, 0, 0, 0],
                                        ends: [batch, spec.dataChannels, height, gridWidth].map(NSNumber.init(value:)),
                                        strides: [1, 1, 1, 1], name: nil)
                condData = sliceTensor(spatial, starts: [0, NSNumber(value: spec.dataChannels), 0, 0],
                                       ends: [batch, spec.spatialInputChannels, height, gridWidth].map(NSNumber.init(value:)),
                                       strides: [1, 1, 1, 1], name: nil)
            } else {
                noisyData = spatial
                condData = nil
            }
            let residualState: MPSGraphTensor = if spec.usesConditioningResidual, let condData {
                subtraction(noisyData, multiplication(tScalar, condData, name: nil), name: nil)
            } else {
                noisyData
            }
            let oneMinusT = subtraction(scalar(1), tScalar, name: nil)
            let sigmaSq = Double(spec.edmSigmaData * spec.edmSigmaData)
            let denomSq = addition(
                multiplication(oneMinusT, oneMinusT, name: nil),
                scaled(multiplication(tScalar, tScalar, name: nil), sigmaSq),
                name: nil
            )
            let denom = squareRoot(with: denomSq, name: nil)
            let scaledNoisy = division(residualState, denom, name: nil)
            unetSpatialInput = condData.map { concatTensors([scaledNoisy, $0], dimension: 1, name: nil) } ?? scaledNoisy
            edmState = EDMState(residual: residualState, condData: condData, oneMinusT: oneMinusT,
                                sigmaSq: sigmaSq, denomSq: denomSq, denom: denom)
        } else {
            unetSpatialInput = spatial
            edmState = nil
        }

        // Stem
        let patched = spaceToDepth(unetSpatialInput, blockSize: spec.patchSize)
        var h = circularConv3x3(patched, "input")
        var currentC = width
        var skips: [MPSGraphTensor] = []
        let levelCount = spec.channelMultipliers.count

        // Encoder
        for level in 0..<levelCount {
            let outC = width * spec.channelMultipliers[level]
            h = resBlock(h, timeEmbed: timeEmbed, "encoder.\(level)", inC: currentC, outC: outC)
            if spec.hasAxialContext(atLevel: level) {
                h = axialContext(h, "encoder.\(level)")
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                h = directionalStrip(h, "encoder.\(level)", channels: outC)
            }
            if spec.hasAxialAttention(atLevel: level) {
                h = axialAttention(h, "encoder.\(level)")
            }
            currentC = outC
            skips.append(h)
            if level < levelCount - 1 {
                let downInput = spec.usesAntiAliasedDownsample ? circularPadTop1Left1(h) : h
                h = conv(downInput, "down.\(level)", stride: 2)
            }
        }

        // Bottleneck
        h = resBlock(h, timeEmbed: timeEmbed, "middle.0", inC: currentC, outC: currentC)
        if spec.hasBottleneckAxialContext {
            h = axialContext(h, "middle.0")
        }
        if spec.useBottleneckAttention {
            h = selfAttention(h, "middle.attn")
        } else if spec.usesBottleneckAxialAttention {
            h = axialAttention(h, "middle")
        }
        h = resBlock(h, timeEmbed: timeEmbed, "middle.1", inC: currentC, outC: currentC)
        if spec.hasBottleneckAxialContext {
            h = axialContext(h, "middle.1")
        }

        // Decoder
        for level in (0..<levelCount).reversed() {
            let levelC = width * spec.channelMultipliers[level]
            if level < levelCount - 1 {
                h = circularConv3x3(nearestRepeat2x(h), "up.\(level)")
            }
            let skipTensor = spec.usesVarianceScaling ? scaled(skips[level], invSqrt2) : skips[level]
            h = concatTensors([h, skipTensor], dimension: 1, name: nil)
            h = resBlock(h, timeEmbed: timeEmbed, "decoder.\(level)", inC: 2 * levelC, outC: levelC)
            if spec.hasAxialContext(atLevel: level) {
                h = axialContext(h, "decoder.\(level)")
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                h = directionalStrip(h, "decoder.\(level)", channels: levelC)
            }
            if spec.hasAxialAttention(atLevel: level) {
                h = axialAttention(h, "decoder.\(level)")
            }
        }

        // Output head
        h = circularConv3x3(silu(groupNorm(h, "output.norm")), "output")
        var output = depthToSpace(h, blockSize: spec.patchSize)
        if let edmState {
            let cSkipR = division(subtraction(scaled(tScalar, edmState.sigmaSq), edmState.oneMinusT, name: nil),
                                  edmState.denomSq, name: nil)
            let skipTerm = multiplication(cSkipR, edmState.residual, name: nil)
            let outTerm = multiplication(division(scalar(Double(spec.edmSigmaData)), edmState.denom, name: nil),
                                         output, name: nil)
            var velocity = addition(skipTerm, outTerm, name: nil)
            if spec.usesConditioningResidual, let condData = edmState.condData {
                velocity = addition(condData, velocity, name: nil)
            }
            output = velocity
        } else if spec.usesXPrediction {
            let noisyData: MPSGraphTensor
            if spec.conditioningChannels > 0 {
                noisyData = sliceTensor(spatial, starts: [0, 0, 0, 0],
                                        ends: [batch, spec.dataChannels, height, gridWidth].map(NSNumber.init(value:)),
                                        strides: [1, 1, 1, 1], name: nil)
                if spec.usesConditioningResidual {
                    let condData = sliceTensor(spatial, starts: [0, NSNumber(value: spec.dataChannels), 0, 0],
                                               ends: [batch, spec.spatialInputChannels, height, gridWidth].map(NSNumber.init(value:)),
                                               strides: [1, 1, 1, 1], name: nil)
                    output = addition(output, condData, name: nil)
                }
            } else {
                noisyData = spatial
            }
            let oneMinusT = subtraction(scalar(1), tScalar, name: nil)
            let denom = maximum(oneMinusT, scalar(Double(spec.velocityDenomMin)), name: nil)
            output = division(subtraction(output, noisyData, name: nil), denom, name: nil)
        }
        return output
    }
}
