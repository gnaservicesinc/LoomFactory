import Foundation
import MetalPerformanceShadersGraph

public enum NativeTrainingError: Error, LocalizedError {
    case invalid(String)
    case unavailable(String)
    case nonFinite(String)
    public var errorDescription: String? {
        switch self { case .invalid(let message), .unavailable(let message), .nonFinite(let message): message }
    }
}

/// Immutable native model constructors. Boundary tensors remain NCHW and all
/// learned convolution kernels use OIHW, including pyramid-v1's lower scales.
public struct NativeArchitecture: Sendable, Equatable {
    public static let diffuseFlowIdentifier = "loom-factory-diffuse-flow-v1"
    public static let diffuseFlowUNetV2Identifier = "loom-factory-diffuse-flow-unet-v2"
    public static let diffuseCascadeBaseV2Identifier = "loom-factory-diffuse-cascade-base-v2"
    public static let diffuseCascadeRefinerV2Identifier = "loom-factory-diffuse-cascade-refiner-v2"
    public static let pbrFlowUNetV2Identifier = "loom-factory-pbr-flow-unet-v2"
    public static let pbrCascadeBaseV2Identifier = "loom-factory-pbr-cascade-base-v2"
    public static let pbrCascadeRefinerV2Identifier = "loom-factory-pbr-cascade-refiner-v2"
    public static let diffuseFlowUNetV21Identifier = "loom-factory-diffuse-flow-unet-v2.1"
    public static let diffuseCascadeBaseV21Identifier = "loom-factory-diffuse-cascade-base-v2.1"
    public static let diffuseCascadeRefinerV21Identifier = "loom-factory-diffuse-cascade-refiner-v2.1"
    public static let pbrFlowUNetV21Identifier = "loom-factory-pbr-flow-unet-v2.1"
    public static let pbrCascadeBaseV21Identifier = "loom-factory-pbr-cascade-base-v2.1"
    public static let pbrCascadeRefinerV21Identifier = "loom-factory-pbr-cascade-refiner-v2.1"
    public static let diffuseFlowUNetV22Identifier = "loom-factory-diffuse-flow-unet-v2.2"
    public static let diffuseCascadeBaseV22Identifier = "loom-factory-diffuse-cascade-base-v2.2"
    public static let diffuseCascadeRefinerV22Identifier = "loom-factory-diffuse-cascade-refiner-v2.2"
    public static let pbrFlowUNetV22Identifier = "loom-factory-pbr-flow-unet-v2.2"
    public static let pbrCascadeBaseV22Identifier = "loom-factory-pbr-cascade-base-v2.2"
    public static let pbrCascadeRefinerV22Identifier = "loom-factory-pbr-cascade-refiner-v2.2"
    public static let diffuseFlowUNetV23Identifier = "loom-factory-diffuse-flow-unet-v2.3"
    public static let diffuseCascadeBaseV23Identifier = "loom-factory-diffuse-cascade-base-v2.3"
    public static let diffuseCascadeRefinerV23Identifier = "loom-factory-diffuse-cascade-refiner-v2.3"
    public static let pbrFlowUNetV23Identifier = "loom-factory-pbr-flow-unet-v2.3"
    public static let pbrCascadeBaseV23Identifier = "loom-factory-pbr-cascade-base-v2.3"
    public static let pbrCascadeRefinerV23Identifier = "loom-factory-pbr-cascade-refiner-v2.3"
    public static let diffuseFlowUNetV24Identifier = "loom-factory-diffuse-flow-unet-v2.4"
    public static let diffuseCascadeBaseV24Identifier = "loom-factory-diffuse-cascade-base-v2.4"
    public static let diffuseCascadeRefinerV24Identifier = "loom-factory-diffuse-cascade-refiner-v2.4"
    public static let pbrFlowUNetV24Identifier = "loom-factory-pbr-flow-unet-v2.4"
    public static let pbrCascadeBaseV24Identifier = "loom-factory-pbr-cascade-base-v2.4"
    public static let pbrCascadeRefinerV24Identifier = "loom-factory-pbr-cascade-refiner-v2.4"
    public static let missingMapsCompactIdentifier = "loom-factory-missing-maps-compact-v1"
    public static let identifier = "loom-factory-material-residual-v1"
    /// A distinct inference identity: negative hidden features retain a 0.1
    /// slope instead of permanently losing their teaching signal at ReLU.
    /// Existing residual-v1 and Pyramid checkpoints keep their original graph.
    public static let residualV2Identifier = "loom-factory-material-residual-v2"
    public static let pyramidIdentifier = "loom-factory-material-pyramid-v1"
    public static let pyramidV2Identifier = "loom-factory-material-pyramid-v2"
    public static let compactIdentifier = "loom-factory-material-compact-naf-v1"
    public static let compactV2Identifier = "loom-factory-material-compact-naf-v2"
    public static let compactV2SharedIdentifier = "loom-factory-material-compact-naf-v2.1"
    public static let photoCompactIdentifier = "loom-factory-photo-compact-naf-v1"
    public static var supportedIdentifiers: [String] { NativeArchitectureConstructor.all.map(\.id) }
    public let identifier: String
    public let mapKind: String
    public let width: Int
    public let blocks: Int
    public var product: NativeModelProduct { NativeModelProduct(rawValue: mapKind)! }
    public var isGenerator: Bool { product.isGenerator }
    public var isFlowV2: Bool { product.isFlowV2Generator }
    public var isFlowV21: Bool { flowSpec?.version == .v21 }
    public var isFlowV22: Bool { flowSpec?.version == .v22 }
    public var isFlowV23: Bool { flowSpec?.version == .v23 }
    public var isFlowV24: Bool { flowSpec?.version == .v24 }
    public var isLegacyCompactGenerator: Bool { identifier == Self.diffuseFlowIdentifier }
    public var isMissingMaps: Bool { product == .missingMapsReplacer }
    public var isPhoto: Bool { product.isPhoto }
    public var outputChannels: Int { product.channels }
    public var outputName: String { product.outputName }
    public var flowSpec: NativeFlowNetwork.Spec? { NativeFlowNetwork.spec(for: identifier) }
    public init(mapKind: String, width: Int, blocks: Int, identifier: String = Self.identifier) throws {
        guard let product = NativeModelProduct(rawValue: mapKind), product.constructors.contains(identifier), (1...512).contains(width), (1...64).contains(blocks),
              ![Self.compactIdentifier, Self.compactV2Identifier, Self.compactV2SharedIdentifier, Self.photoCompactIdentifier,
                Self.diffuseFlowIdentifier, Self.missingMapsCompactIdentifier].contains(identifier) || blocks == 1 else {
            throw NativeTrainingError.invalid("Unsupported native architecture identity, map kind, or dimensions.")
        }
        if product.isFlowV2Generator {
            guard blocks == 1, (8...256).contains(width), width.isMultiple(of: 8) else {
                throw NativeTrainingError.invalid("Flow U-Net v2 requires blocks == 1 and channel width 8–256 as a multiple of 8.")
            }
        }
        self.identifier = identifier; self.mapKind = mapKind; self.width = width; self.blocks = blocks
    }
    public var isPyramid: Bool { identifier == Self.pyramidIdentifier || isPyramidV2 }
    public var isPyramidV2: Bool { identifier == Self.pyramidV2Identifier }
    public var isCompactV2: Bool { identifier == Self.compactV2Identifier || usesSharedUpsampling }
    var usesSharedUpsampling: Bool {
        identifier == Self.compactV2SharedIdentifier || identifier == Self.diffuseFlowIdentifier
            || identifier == Self.missingMapsCompactIdentifier
    }
    public var isCompact: Bool { identifier == Self.compactIdentifier || isCompactV2 || identifier == Self.photoCompactIdentifier }
    public var isResidualV2: Bool { identifier == Self.residualV2Identifier }
    public var usesLeakyActivation: Bool { isResidualV2 || isPyramidV2 }
    public var hiddenNegativeSlope: Double { usesLeakyActivation ? 0.1 : 0 }
    public var isFullResolutionResidual: Bool { identifier == Self.identifier || isResidualV2 }
    public var residualNegativeSlope: Double { isResidualV2 ? 0.1 : 0 }
    public var parameterShapes: [String: [Int]] {
        if let flowSpec { return NativeFlowNetwork.parameterShapes(width: width, spec: flowSpec) }
        if isCompactV2 {
            return NativeCompactNetwork.v2ParameterShapes(width: width, inputChannels: product.inputChannels,
                outputChannels: outputChannels, sharedUpsampling: usesSharedUpsampling)
        }
        if isCompact { return NativeCompactNetwork.parameterShapes(width: width, outputChannels: outputChannels) }
        var shapes: [String: [Int]] = ["input.weight": [width, product.inputChannels, 3, 3], "input.bias": [width],
                                      "output.weight": [outputChannels, width, 3, 3], "output.bias": [outputChannels]]
        let bodyWidth = isPyramid ? width * 4 : width
        if isPyramid {
            for (name, input, output) in [("encoder.half", width, width * 2),
                                          ("encoder.quarter", width * 2, width * 4),
                                          ("decoder.half", width * 4, width * 2),
                                          ("decoder.full", width * 2, width)] {
                shapes[name + ".weight"] = [output, input, 3, 3]
                shapes[name + ".bias"] = [output]
            }
        }
        for block in 0..<blocks {
            for conv in 1...2 {
                shapes["body.\(block).conv\(conv).weight"] = [bodyWidth, bodyWidth, 3, 3]
                shapes["body.\(block).conv\(conv).bias"] = [bodyWidth]
            }
        }
        return shapes
    }
    public var convolutionNames: [String] {
        if let flowSpec { return NativeFlowNetwork.convolutionNames(spec: flowSpec) }
        if isCompactV2 { return NativeCompactNetwork.v2ConvolutionNames }
        if isCompact { return NativeCompactNetwork.convolutionNames }
        return ["input"] + (isPyramid ? ["encoder.half", "encoder.quarter"] : [])
            + (0..<blocks).flatMap { ["body.\($0).conv1", "body.\($0).conv2"] }
            + (isPyramid ? ["decoder.half", "decoder.full"] : []) + ["output"]
    }
    public func convolutionStride(_ name: String) -> Int {
        if isCompact { return name.hasPrefix("down.") ? 2 : 1 }
        return isPyramid && ["encoder.half", "encoder.quarter"].contains(name) ? 2 : 1
    }
    public func convolutionKernelSize(_ name: String) -> Int {
        if isCompact {
            if name.hasPrefix("down.") { return 2 }
            return name == "input" || name == "output" || name.hasSuffix(".depthwise") ? 3 : 1
        }
        return 3
    }
    public func convolutionGroups(_ name: String) -> Int {
        guard isCompact, name.hasSuffix(".depthwise") else { return 1 }
        return parameterShapes[name + ".weight"]![0]
    }
    public func convolutionDilation(_ name: String) -> Int {
        guard isCompactV2 else { return 1 }
        return NativeCompactNetwork.v2Dilation(forConvolution: name)
    }
    /// Depthwise kernels, affine normalization and residual gains remain part
    /// of the frozen base. Compact LoRA adapts only its dense convolutions.
    public var adaptableConvolutionNames: [String] {
        (isGenerator || isMissingMaps) ? [] : isCompact ? convolutionNames.filter { !$0.hasSuffix(".depthwise") } : convolutionNames
    }
    public var usesLinearOutput: Bool { isCompact || isFlowV2 }
    /// Compact's three unpadded stride-two levels require exact multiples of
    /// eight; Flow v2 requires exact multiples of its patch/downsample grid.
    public func supportsGrid(height: Int, width: Int) -> Bool {
        if let flowSpec {
            return height >= flowSpec.minimumGridSize && width >= flowSpec.minimumGridSize
                && height.isMultiple(of: flowSpec.gridMultiple) && width.isMultiple(of: flowSpec.gridMultiple)
        }
        return !isCompact || (height >= 32 && width >= 32 && height % 8 == 0 && width % 8 == 0)
    }
    public var parameterCount: Int { parameterShapes.values.reduce(0) { $0 + $1.reduce(1, *) } }
    public var descriptor: [String: Any] {
        var result: [String: Any] = ["id": identifier, "width": width, "blocks": blocks, "input_channels": product.inputChannels,
         "output_channels": outputChannels, "input": "RGB sRGB float32 NCHW [0,1]",
         "output": "float32 NCHW [0,1]", "padding": "zero",
         "normal_convention": mapKind == "normal" ? "OpenGL" as Any : NSNull()]
        if usesLeakyActivation {
            result["hidden_activation"] = "leaky-relu"
            result["negative_slope"] = hiddenNegativeSlope
        }
        if isPyramidV2 {
            result["head_activation"] = mapKind == "normal" ? "unit-linear-vector-v1" : "sigmoid"
        }
        if isPyramid {
            result["scale_channels"] = [width, width * 2, width * 4]
            result["residual_scale"] = 4
            result["upsampling"] = "nearest-2x-trim-to-skip"
        } else if isCompactV2 {
            result["output"] = "float32 NCHW raw linear values"
            result["head_activation"] = "linear"
            result["padding"] = "reflect-v1"
            result["scale_channels"] = [width, width * 2, width * 4, width * 8]
            result["stage_blocks"] = [1, 1, 1, 4, 1, 1, 1]
            result["blocks_per_stage"] = 1
            result["middle_blocks"] = 4
            result["middle_dilations"] = [1, 2, 2, 1]
            result["stage_count"] = 7
            result["upsampling"] = usesSharedUpsampling ? "nearest-2x-exact-repeat" : "pixel-shuffle-2x-v1"
            result["local_attention_kernels"] = [0, 0, 5, 5, 5, 0, 0]
            result["stem_skip"] = "scaled-input-conv-v1"
            result["context_halo"] = 144
            result["grid_multiple"] = 8
            result["minimum_grid_size"] = 32
            result["normal_output_transform"] = "none"
            result["lora_scope"] = (isGenerator || isMissingMaps) ? "unsupported-v1" : "dense-convolutions-only"
        } else if let flowSpec {
            result["output"] = "float32 NCHW rectified-flow velocity"
            result["head_activation"] = "linear"
            result["padding"] = "circular-wrap-v1"
            result["patch_size"] = flowSpec.patchSize
            result["scale_channels"] = flowSpec.channelMultipliers.map { width * $0 }
            result["groups"] = flowSpec.groups
            result["bottleneck_attention_heads"] = flowSpec.useBottleneckAttention ? flowSpec.attentionHeads : 0
            result["time_embedding"] = "sinusoidal-64-silu-adagn-v1"
            result["grid_multiple"] = flowSpec.gridMultiple
            result["minimum_grid_size"] = flowSpec.minimumGridSize
            result["lora_scope"] = "unsupported-v1"
            result["product"] = mapKind
            result["sampler"] = isFlowV24
                ? "rectified-flow-heun-v2.4"
                : (isFlowV23
                    ? "rectified-flow-heun-v2.3"
                    : (isFlowV22
                        ? "rectified-flow-heun-v2.2"
                        : (flowSpec.usesXPrediction ? "rectified-flow-heun-v2.1" : "rectified-flow-heun-v2")))
            result["prediction_parameterization"] = flowSpec.usesEDMPreconditioning
                ? (flowSpec.usesConditioningResidual ? "edm-velocity-cond-residual-v1" : "edm-velocity-v1")
                : (flowSpec.usesXPrediction
                    ? (flowSpec.usesConditioningResidual ? "x1-cond-residual-to-velocity-v1" : "x1-to-velocity-v1")
                    : "velocity-v1")
            result["residual_scaling"] = flowSpec.usesVarianceScaling ? "inv-sqrt-2-v1" : "none"
            result["skip_projection"] = flowSpec.usesVarianceScaling ? "pre-norm1-v1" : "raw-v1"
            if flowSpec.usesXPrediction {
                result["velocity_denom_min"] = Double(flowSpec.velocityDenomMin)
            }
            if flowSpec.usesEDMPreconditioning {
                result["edm_sigma_data"] = Double(flowSpec.edmSigmaData)
                result["loss_weighting"] = flowSpec.usesStructuralEdgeLoss
                    ? "edm-velocity-snr-structural-v1"
                    : "edm-velocity-snr-v1"
            }
            if flowSpec.usesAntiAliasedDownsample {
                result["downsampling"] = "circular-3x3-stride2-v1"
            }
            if let minLevel = flowSpec.axialContextMinLevel {
                result["axial_context"] = "toroidal-row-col-global-v1"
                result["axial_context_min_level"] = minLevel
            }
            if !flowSpec.directionalStripLevels.isEmpty {
                result["directional_strips"] = "toroidal-gated-dw-1x7-7x1-v1"
                result["directional_strip_levels"] = flowSpec.directionalStripLevels.sorted()
            }
            if !flowSpec.axialAttentionLevels.isEmpty || flowSpec.usesBottleneckAxialAttention {
                result["axial_attention"] = "toroidal-row-col-rope-v1"
                result["axial_attention_levels"] = flowSpec.axialAttentionLevels.sorted()
            }
            if flowSpec.usesBottleneck2DRoPE {
                result["bottleneck_attention_rope"] = "toroidal-2d-harmonic-v1"
            }
            if product.isPBRGenerator {
                result["input"] = product.isCascadeRefiner
                    ? "NCHW float32 [noisy_pbr(8), cond_pbr(8), time(1)]"
                    : "NCHW float32 [noisy_pbr(8), time(1)]"
                result["channels_layout"] = [
                    "diffuse": [0, 1, 2],
                    "normal": [3, 4, 5],
                    "roughness": [6],
                    "depth": [7]
                ]
                result["normal_convention"] = "OpenGL"
            } else {
                result["input"] = product.isCascadeRefiner
                    ? "NCHW float32 [noisy_srgb(3), cond_srgb(3), time(1)]"
                    : "NCHW float32 [noisy_srgb(3), time(1)]"
            }
        } else if isCompact {
            result["output"] = "float32 NCHW raw linear values"
            result["head_activation"] = "linear"
            result["padding"] = "reflect-v1"
            result["scale_channels"] = [width, width * 2, width * 4, width * 8]
            result["blocks_per_stage"] = 1
            result["stage_count"] = 7
            result["upsampling"] = "nearest-2x-exact-repeat"
            result["grid_multiple"] = 8
            result["minimum_grid_size"] = 32
            result["normal_output_transform"] = "none"
            result["lora_scope"] = "dense-convolutions-only"
        }
        if isLegacyCompactGenerator {
            result["product"] = mapKind
            result["input"] = "NCHW float32 noisy sRGB mixture plus time"
            result["output"] = "NCHW float32 rectified-flow velocity"
            result["sampler"] = "rectified-flow-heun-v1"
        } else if isMissingMaps {
            result["product"] = mapKind
            result["input"] = "NCHW float32 [diffuse(3), normal(3), roughness(1), depth(1), mask(4)] in [0,1]"
            result["output"] = "NCHW float32 [diffuse(3), normal(3), roughness(1), depth(1)]"
            result["normal_convention"] = "OpenGL"
            result["channels_layout"] = ["diffuse": [0, 1, 2], "normal": [3, 4, 5], "roughness": [6], "depth": [7], "mask": [8, 9, 10, 11]]
        }
        if isPhoto {
            result["product"] = mapKind
            result["head_activation"] = "input-plus-linear-residual"
            result["output"] = "sRGB numeric RGB float32 NCHW raw; no normal-vector transform"
            result["initial_output"] = "identity-zero-residual-head"
            result["lora_scope"] = "unsupported-v1"
        }
        return result
    }
}

public struct NativeAdapterConfiguration: Sendable, Equatable {
    public let rank: Int
    public let alpha: Double
    public init(rank: Int, alpha: Double) throws {
        guard (1...256).contains(rank), alpha.isFinite, alpha > 0, Float(alpha).isFinite else {
            throw NativeTrainingError.invalid("LoRA rank and alpha must be positive finite values.")
        }
        self.rank = rank; self.alpha = alpha
    }
}

/// Deterministic initialization, independent of global RNG state. The uniform
/// bound is 1/sqrt(fan-in), matching Conv2d's Kaiming-uniform initialization.
struct NativeRandom {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var value = state
        value = (value ^ (value >> 30)) &* 0xbf58476d1ce4e5b9
        value = (value ^ (value >> 27)) &* 0x94d049bb133111eb
        return value ^ (value >> 31)
    }
    mutating func values(count: Int, bound: Float) -> [Float] {
        (0..<count).map { _ in (Float(Double(next() >> 11) / 9_007_199_254_740_992) * 2 - 1) * bound }
    }
}

/// The mask is zero in the halo and 1 / (batch * height * width) for
/// the pixels owned by this tile. Sums therefore have full-batch units.
struct NativeTileLoss {
    let grid: NativeResidualTiles
    let mask: MPSGraphTensor
}

extension MPSGraph {
    func scalar(_ value: Double) -> MPSGraphTensor { constant(value, dataType: .float32) }
    func scaled(_ value: MPSGraphTensor, _ scale: Double) -> MPSGraphTensor {
        multiplication(value, scalar(scale), name: nil)
    }
    func normalizedVector(_ value: MPSGraphTensor) -> MPSGraphTensor {
        let squares = square(with: value, name: nil)
        let sum = reductionSum(with: squares, axis: 1, name: nil)
        // Clamp squared length before sqrt: this preserves normalize(eps=1e-6)
        // while avoiding an undefined sqrt derivative for a zero vector.
        let length = squareRoot(with: maximum(sum, scalar(1e-12), name: nil), name: nil)
        return division(value, length, name: nil)
    }
    func convolution(_ source: MPSGraphTensor, weight: MPSGraphTensor, kernel: Int, stride: Int = 1, dilation: Int = 1,
                     channelsLast: Bool = false) -> MPSGraphTensor {
        let padding = kernel / 2 * dilation
        let descriptor = MPSGraphConvolution2DOpDescriptor(strideInX: stride, strideInY: stride,
            dilationRateInX: dilation, dilationRateInY: dilation, groups: 1,
            paddingLeft: padding, paddingRight: padding, paddingTop: padding, paddingBottom: padding,
            paddingStyle: .explicit, dataLayout: channelsLast ? .NHWC : .NCHW,
            weightsLayout: channelsLast ? .HWIO : .OIHW)!
        let kernelWeights = channelsLast ? transpose(weight, permutation: [2, 3, 1, 0], name: nil) : weight
        return convolution2D(source, weights: kernelWeights, descriptor: descriptor, name: nil)
    }
    func materialNetwork(input: MPSGraphTensor, architecture: NativeArchitecture,
                         parameters: [String: MPSGraphTensor], adapter: NativeAdapterConfiguration?,
                         channelsLast: Bool = false) -> MPSGraphTensor {
        materialPrediction(logits: materialLogits(input: input, architecture: architecture,
            parameters: parameters, adapter: adapter, channelsLast: channelsLast), architecture: architecture)
    }
    /// Pre-activation NCHW values are available to stable scalar training losses;
    /// exported predictions keep the exact same sigmoid/vector interpretation.
    func materialLogits(input: MPSGraphTensor, architecture: NativeArchitecture,
                        parameters: [String: MPSGraphTensor], adapter: NativeAdapterConfiguration?,
                        channelsLast: Bool = false) -> MPSGraphTensor {
        if architecture.isFlowV2 {
            return flowUNetNetwork(input: input, architecture: architecture, parameters: parameters)
        }
        if architecture.isCompact {
            let residual = compactMaterialNetwork(input: input, architecture: architecture, parameters: parameters,
                adapter: adapter, channelsLast: channelsLast)
            return architecture.isPhoto ? addition(input, residual, name: "photo_rgb_residual") : residual
        }
        func activation(_ value: MPSGraphTensor) -> MPSGraphTensor {
            architecture.usesLeakyActivation
                ? leakyReLU(with: value, alpha: architecture.hiddenNegativeSlope, name: nil)
                : reLU(with: value, name: nil)
        }
        func conv(_ source: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let stride = architecture.convolutionStride(name)
            var value = convolution(source, weight: parameters[name + ".weight"]!, kernel: 3,
                                    stride: stride, dilation: architecture.convolutionDilation(name), channelsLast: channelsLast)
            let bias = reshape(parameters[name + ".bias"]!, shape: channelsLast ? [1, 1, 1, -1] : [1, -1, 1, 1], name: nil)
            value = addition(value, bias, name: nil)
            if let adapter {
                let down = convolution(source, weight: parameters[name + ".down.weight"]!, kernel: 3,
                                       stride: stride, channelsLast: channelsLast)
                let up = convolution(down, weight: parameters[name + ".up.weight"]!, kernel: 1, channelsLast: channelsLast)
                value = addition(value, scaled(up, adapter.alpha / Double(adapter.rank)), name: nil)
            }
            return value
        }
        // Internal layout can change execution without changing checkpoint or
        // boundary tensor identities. Normal/loss still operate on NCHW below.
        let source = channelsLast ? transpose(input, permutation: [0, 2, 3, 1], name: nil) : input
        var value = activation(conv(source, "input"))
        let full = value
        let half: MPSGraphTensor?
        if architecture.isPyramid {
            let encodedHalf = activation(conv(value, "encoder.half"))
            half = encodedHalf
            value = activation(conv(encodedHalf, "encoder.quarter"))
        } else { half = nil }
        for block in 0..<architecture.blocks {
            let first = activation(conv(value, "body.\(block).conv1"))
            value = activation(addition(value, conv(first, "body.\(block).conv2"), name: nil))
        }
        if let half {
            value = nearestDouble(value, matching: half, channelsLast: channelsLast)
            value = activation(addition(conv(value, "decoder.half"), half, name: nil))
            value = nearestDouble(value, matching: full, channelsLast: channelsLast)
            value = activation(addition(conv(value, "decoder.full"), full, name: nil))
        }
        value = conv(value, "output")
        if channelsLast { value = transpose(value, permutation: [0, 3, 1, 2], name: nil) }
        return value
    }
    func materialPrediction(logits: MPSGraphTensor, architecture: NativeArchitecture) -> MPSGraphTensor {
        if architecture.usesLinearOutput { return logits }
        if architecture.isPyramidV2 && architecture.mapKind == "normal" {
            return addition(scaled(normalizedVector(logits), 0.5), scalar(0.5), name: nil)
        }
        var value = sigmoid(with: logits, name: nil)
        if architecture.mapKind == "normal" {
            value = addition(scaled(normalizedVector(subtraction(scaled(value, 2), scalar(1), name: nil)), 0.5), scalar(0.5), name: nil)
        }
        return value
    }
    /// Exact nearest 2x replication followed by bottom/right trimming. The
    /// resize primitive supplies its native GPU gradient for training.
    private func nearestDouble(_ source: MPSGraphTensor, matching skip: MPSGraphTensor,
                               channelsLast: Bool) -> MPSGraphTensor {
        // The current Metal resize gradient rejects some NHWC channel counts.
        // Keep this operation in NCHW while convolutions retain their measured
        // faster layout; the public tensor contract and precision stay intact.
        if channelsLast {
            let value = nearestDouble(transpose(source, permutation: [0, 3, 1, 2], name: nil),
                matching: transpose(skip, permutation: [0, 3, 1, 2], name: nil), channelsLast: false)
            return transpose(value, permutation: [0, 2, 3, 1], name: nil)
        }
        let shape = source.shape!.map(\.intValue), target = skip.shape!.map(\.intValue)
        let heightAxis = channelsLast ? 1 : 2, widthAxis = channelsLast ? 2 : 3
        var result = resize(source, size: [NSNumber(value: shape[heightAxis] * 2), NSNumber(value: shape[widthAxis] * 2)],
            mode: .nearest, centerResult: true, alignCorners: false, layout: .NCHW, name: nil)
        if shape[heightAxis] * 2 != target[heightAxis] || shape[widthAxis] * 2 != target[widthAxis] {
            var ends = shape; ends[heightAxis] = target[heightAxis]; ends[widthAxis] = target[widthAxis]
            result = sliceTensor(result, starts: [0, 0, 0, 0], ends: ends.map(NSNumber.init(value:)),
                strides: [1, 1, 1, 1], name: nil)
        }
        return result
    }
    private func pixelMean(_ error: MPSGraphTensor, tile: NativeTileLoss?) -> MPSGraphTensor {
        if let tile {
            return reductionSum(with: multiplication(error, tile.mask, name: nil), axes: nil, name: nil)
        }
        return mean(of: error, axes: [0, 1, 2, 3], name: nil)
    }

    func materialLoss(prediction: MPSGraphTensor, target: MPSGraphTensor, mapKind: String,
                      tile: NativeTileLoss?) -> MPSGraphTensor {
        let error: MPSGraphTensor
        if mapKind == "normal" {
            let predicted = normalizedVector(subtraction(scaled(prediction, 2), scalar(1), name: nil))
            let expected = normalizedVector(subtraction(scaled(target, 2), scalar(1), name: nil))
            let dot = reductionSum(with: multiplication(predicted, expected, name: nil), axis: 1, name: nil)
            error = subtraction(scalar(1), dot, name: nil)
        } else {
            error = absolute(with: subtraction(prediction, target, name: nil), name: nil)
        }
        return pixelMean(error, tile: tile)
    }
    /// Soft-target BCE evaluated from logits. Its derivative is sigmoid(z)-y,
    /// so an incorrectly saturated white/black scalar map can still recover.
    /// The positive/negative parts cancel |z|'s derivative at z=0 and avoid
    /// subtracting large products near target endpoints. The exponential cannot
    /// overflow. Targets are used without normalization.
    func scalarLogitCrossEntropy(logits: MPSGraphTensor, target: MPSGraphTensor,
                                 tile: NativeTileLoss?) -> MPSGraphTensor {
        let absolute = absolute(with: logits, name: nil)
        let positive = addition(scaled(absolute, 0.5), scaled(logits, 0.5), name: nil)
        let negative = subtraction(scaled(absolute, 0.5), scaled(logits, 0.5), name: nil)
        let linear = addition(multiplication(subtraction(scalar(1), target, name: nil), positive, name: nil),
            multiplication(target, negative, name: nil), name: nil)
        let softplusTail = logarithm(with: addition(scalar(1),
            exponent(with: scaled(absolute, -1), name: nil), name: nil), name: nil)
        return pixelMean(addition(linear, softplusTail, name: nil), tile: tile)
    }

    /// Match signed native pixel differences at 1, 2 and 4 pixels in both axes.
    /// No resized targets, edge enhancement, absolute-gradient ambiguity, or
    /// image smoothing: every term compares the same original pixel positions.
    /// Averaging directions/offsets keeps the contract independent of image size.
    /// Combined with logit BCE, saturated wrong predictions still have a
    /// corrective level gradient even when sigmoid's detail gradient vanishes.
    func nativeDetailLoss(prediction: MPSGraphTensor, target: MPSGraphTensor,
                          tile: NativeTileLoss?) -> MPSGraphTensor {
        let shape = prediction.shape!.map(\.intValue)
        let residual = subtraction(prediction, target, name: nil)
        var terms: [MPSGraphTensor] = []
        for offset in [1, 2, 4] {
            for axis in [2, 3] where shape[axis] > offset {
                var starts = [0, 0, 0, 0], ends = shape
                starts[axis] = offset
                let right = sliceTensor(residual, starts: starts.map(NSNumber.init(value:)),
                    ends: shape.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                ends[axis] -= offset
                let left = sliceTensor(residual, starts: [0, 0, 0, 0],
                    ends: ends.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                let error = absolute(with: subtraction(right, left, name: nil), name: nil)
                if let tile {
                    // A pair belongs to its left/top pixel, even when the
                    // other end is in the halo. Normalize by valid pairs on
                    // the whole image, excluding the final offset positions.
                    let mask = sliceTensor(tile.mask, starts: [0, 0, 0, 0],
                        ends: ends.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                    let length = axis == 2 ? tile.grid.height : tile.grid.width
                    let sum = reductionSum(with: multiplication(error, mask, name: nil), axes: nil, name: nil)
                    terms.append(scaled(sum, Double(length) / Double(length - offset)))
                } else {
                    terms.append(mean(of: error, axes: [0, 1, 2, 3], name: nil))
                }
            }
        }
        guard let first = terms.first else { return scalar(0) }
        return scaled(terms.dropFirst().reduce(first) { addition($0, $1, name: nil) }, 1 / Double(terms.count))
    }
}
