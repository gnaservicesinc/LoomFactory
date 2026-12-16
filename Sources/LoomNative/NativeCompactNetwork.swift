import Foundation
import MetalPerformanceShadersGraph

// NAF-style block design adapted from megvii-research/NAFNet (MIT).
// Copyright (c) 2022 megvii-model. See the retained NAFNet license notice.
// The native task-specific topology uses no upstream pretrained weights.

enum NativeCompactNetwork {
    static let blockNames = (0..<3).map { "encoder.\($0)" } + ["middle"]
        + (0..<3).reversed().map { "decoder.\($0)" }
    static let blockConvolutions = ["expand", "depthwise", "attention", "project", "ffn_expand", "ffn_project"]
    static let blockConvolutionsWithoutAttention = ["expand", "depthwise", "project", "ffn_expand", "ffn_project"]
    static var convolutionNames: [String] {
        ["input"] + (0..<3).flatMap { level in
            blockConvolutions.map { "encoder.\(level)." + $0 } + ["down.\(level)"]
        } + blockConvolutions.map { "middle." + $0 }
            + (0..<3).reversed().flatMap { level in
                ["up.\(level)"] + blockConvolutions.map { "decoder.\(level)." + $0 }
            } + ["output"]
    }

    static let v2BlockNames = (0..<3).map { "encoder.\($0)" }
        + (0..<4).map { "middle.\($0)" }
        + (0..<3).reversed().map { "decoder.\($0)" }
    static let v2MiddleDilations = [1, 2, 2, 1]

    static func v2UsesLSCA(_ blockName: String) -> Bool {
        blockName == "encoder.2" || blockName == "decoder.2" || blockName.hasPrefix("middle.")
    }

    static func v2Dilation(forConvolution name: String) -> Int {
        guard name.hasSuffix(".depthwise") else { return 1 }
        if name == "middle.1.depthwise" || name == "middle.2.depthwise" { return 2 }
        return 1
    }

    static var v2ConvolutionNames: [String] {
        func appendConvs(for block: String, into names: inout [String]) {
            let list = v2UsesLSCA(block) ? blockConvolutions : blockConvolutionsWithoutAttention
            for item in list {
                names.append(block + "." + item)
            }
        }
        var names: [String] = ["input"]
        for level in 0..<3 {
            appendConvs(for: "encoder.\(level)", into: &names)
            names.append("down.\(level)")
        }
        for index in 0..<4 {
            appendConvs(for: "middle.\(index)", into: &names)
        }
        for level in (0..<3).reversed() {
            names.append("up.\(level)")
            appendConvs(for: "decoder.\(level)", into: &names)
        }
        names.append("output")
        return names
    }

    static func parameterShapes(width: Int, outputChannels: Int) -> [String: [Int]] {
        var shapes: [String: [Int]] = [:]
        func convolution(_ name: String, _ incoming: Int, _ outgoing: Int, kernel: Int = 1, groups: Int = 1) {
            shapes[name + ".weight"] = [outgoing, incoming / groups, kernel, kernel]
            shapes[name + ".bias"] = [1, outgoing, 1, 1]
        }
        func block(_ name: String, _ channels: Int) {
            for index in 1...2 {
                shapes[name + ".norm\(index).weight"] = [1, channels, 1, 1]
                shapes[name + ".norm\(index).bias"] = [1, channels, 1, 1]
            }
            convolution(name + ".expand", channels, channels * 2)
            convolution(name + ".depthwise", channels * 2, channels * 2, kernel: 3, groups: channels * 2)
            convolution(name + ".attention", channels, channels)
            convolution(name + ".project", channels, channels)
            convolution(name + ".ffn_expand", channels, channels * 2)
            convolution(name + ".ffn_project", channels, channels)
            shapes[name + ".beta"] = [1, channels, 1, 1]
            shapes[name + ".gamma"] = [1, channels, 1, 1]
        }
        convolution("input", 3, width, kernel: 3)
        for level in 0..<3 {
            let channels = width << level
            block("encoder.\(level)", channels)
            convolution("down.\(level)", channels, channels * 2, kernel: 2)
            convolution("up.\(level)", channels * 2, channels)
            block("decoder.\(level)", channels)
        }
        block("middle", width * 8)
        convolution("output", width, outputChannels, kernel: 3)
        return shapes
    }

    /// Compact NAF v2: 10 NAF blocks (4 dilated middle blocks), local 5x5
    /// spatial context attention at scales 2-3 and a scaled stem skip.
    /// v2.1 shares a single projection across each 2x2 output neighborhood.
    static func v2ParameterShapes(width: Int, inputChannels: Int = 3, outputChannels: Int, sharedUpsampling: Bool) -> [String: [Int]] {
        var shapes: [String: [Int]] = [:]
        func convolution(_ name: String, _ incoming: Int, _ outgoing: Int, kernel: Int = 1, groups: Int = 1) {
            shapes[name + ".weight"] = [outgoing, incoming / groups, kernel, kernel]
            shapes[name + ".bias"] = [1, outgoing, 1, 1]
        }
        func block(_ name: String, _ channels: Int) {
            for index in 1...2 {
                shapes[name + ".norm\(index).weight"] = [1, channels, 1, 1]
                shapes[name + ".norm\(index).bias"] = [1, channels, 1, 1]
            }
            convolution(name + ".expand", channels, channels * 2)
            convolution(name + ".depthwise", channels * 2, channels * 2, kernel: 3, groups: channels * 2)
            if v2UsesLSCA(name) {
                convolution(name + ".attention", channels, channels)
            }
            convolution(name + ".project", channels, channels)
            convolution(name + ".ffn_expand", channels, channels * 2)
            convolution(name + ".ffn_project", channels, channels)
            shapes[name + ".beta"] = [1, channels, 1, 1]
            shapes[name + ".gamma"] = [1, channels, 1, 1]
        }
        convolution("input", inputChannels, width, kernel: 3)
        shapes["stem_scale"] = [1, width, 1, 1]
        for level in 0..<3 {
            let channels = width << level
            block("encoder.\(level)", channels)
            convolution("down.\(level)", channels, channels * 2, kernel: 2)
            convolution("up.\(level)", channels * 2, sharedUpsampling ? channels : channels * 4)
            block("decoder.\(level)", channels)
        }
        for index in 0..<4 {
            block("middle.\(index)", width * 8)
        }
        convolution("output", width, outputChannels, kernel: 3)
        return shapes
    }

    /// Exact historical SplitMix64/24-bit uniform initialization for v1, plus
    /// ICNR sub-pixel and identity-centered LSCA initialization for v2.
    static func initialWeights(architecture: NativeArchitecture, seed: UInt64) -> [String: NativeTensor] {
        var random = NativeRandom(state: seed), result: [String: NativeTensor] = [:]
        let shapes = architecture.parameterShapes
        for name in shapes.keys.sorted() {
            let shape = shapes[name]!
            result[name] = NativeTensor(shape: shape, values: initialValues(name: name, shape: shape, random: &random, architecture: architecture))
        }
        return result
    }

    static func initialValues(name: String, shape: [Int], random: inout NativeRandom, architecture: NativeArchitecture) -> [Float] {
        if architecture.isCompactV2 {
            return initialValuesV2(name: name, shape: shape, random: &random, architecture: architecture)
        }
        return initialValues(name: name, shape: shape, random: &random, photo: architecture.isPhoto)
    }

    static func initialValues(name: String, shape: [Int], random: inout NativeRandom, photo: Bool = false) -> [Float] {
        let count = shape.reduce(1, *)
        if photo && name.hasPrefix("output.") { return Array(repeating: 0, count: count) }
        if name.contains(".norm"), name.hasSuffix(".weight") { return Array(repeating: 1, count: count) }
        if name.hasSuffix(".beta") || name.hasSuffix(".gamma") { return Array(repeating: 0.1, count: count) }
        if name == "output.bias" { return count == 3 ? [0.5, 0.5, 1] : [0.5] }
        if name.hasSuffix(".bias") { return Array(repeating: 0, count: count) }
        let incoming = shape[1] * shape[2] * shape[3]
        let outgoing = (name.contains("depthwise") ? 1 : shape[0]) * shape[2] * shape[3]
        let limit = sqrt(Float(6) / Float(incoming + outgoing))
        return (0..<count).map { _ in
            let unit = Float(random.next() >> 40) / Float(1 << 24)
            return (unit * 2 - 1) * limit
        }
    }

    /// Compact v2 initialization: ICNR repeats base Xavier kernels across the
    /// 4 contiguous sub-pixel slots of `up.{0,1,2}.weight` (preventing step-0
    /// checkerboard), and LSCA `attention.bias = 1` keeps identity gating at step 0.
    static func initialValuesV2(name: String, shape: [Int], random: inout NativeRandom, architecture: NativeArchitecture) -> [Float] {
        let sharedUpsampling = architecture.usesSharedUpsampling
        let count = shape.reduce(1, *)
        if name.contains(".norm"), name.hasSuffix(".weight") { return Array(repeating: 1, count: count) }
        if name == "stem_scale" { return Array(repeating: 0, count: count) }
        if name.hasSuffix(".beta") || name.hasSuffix(".gamma") { return Array(repeating: 0.1, count: count) }
        if name.hasSuffix(".attention.bias") { return Array(repeating: 1, count: count) }
        if name == "output.bias" {
            if architecture.isGenerator { return Array(repeating: 0, count: count) }
            if architecture.isMissingMaps { return [0.5, 0.5, 0.5, 0.5, 0.5, 1, 0.5, 0.5] }
            return count == 3 ? [0.5, 0.5, 1] : [0.5]
        }
        if name.hasSuffix(".bias") { return Array(repeating: 0, count: count) }
        if !sharedUpsampling, name.hasPrefix("up."), name.hasSuffix(".weight") {
            let subpixelFactor = 4
            let baseOut = shape[0] / subpixelFactor
            let rowCount = shape[1] * shape[2] * shape[3]
            let limit = sqrt(Float(6) / Float(rowCount + baseOut))
            var values = [Float](repeating: 0, count: count)
            for outIndex in 0..<baseOut {
                var row = [Float](repeating: 0, count: rowCount)
                for col in 0..<rowCount {
                    let unit = Float(random.next() >> 40) / Float(1 << 24)
                    row[col] = (unit * 2 - 1) * limit
                }
                for slot in 0..<subpixelFactor {
                    let dstOffset = (outIndex * subpixelFactor + slot) * rowCount
                    for col in 0..<rowCount { values[dstOffset + col] = row[col] }
                }
            }
            return values
        }
        let incoming = shape[1] * shape[2] * shape[3]
        let outgoing = (name.contains("depthwise") ? 1 : shape[0]) * shape[2] * shape[3]
        let limit = sqrt(Float(6) / Float(incoming + outgoing))
        return (0..<count).map { _ in
            let unit = Float(random.next() >> 40) / Float(1 << 24)
            return (unit * 2 - 1) * limit
        }
    }
}

extension NativeArchitecture {
    /// Convert an existing v2 model without changing the source weights. PixelShuffle
    /// uses four consecutive rows per output channel. Their mean is the least-squares
    /// shared projection, including the bias, for each coarse feature vector.
    package func sharingCompactUpsampling(_ weights: [String: NativeTensor]) throws
        -> (architecture: NativeArchitecture, weights: [String: NativeTensor]) {
        guard identifier == Self.compactV2Identifier, weights.mapValues(\.shape) == parameterShapes else {
            throw NativeIOError.invalid("Choose original Compact NAF v2 weights for conversion.")
        }
        let shared = try NativeArchitecture(mapKind: mapKind, width: width, blocks: blocks,
                                            identifier: Self.compactV2SharedIdentifier)
        let shapes = shared.parameterShapes
        var result = weights
        for level in 0..<3 {
            for field in ["weight", "bias"] {
                let name = "up.\(level).\(field)"
                let shape = shapes[name]!
                let stride = field == "bias" ? 1 : shape[1]
                let old = weights[name]!.values
                let count = shape.reduce(1, *)
                guard old.count == 4 * count else { throw NativeIOError.invalid("Invalid weight count for \(name).") }
                var values = [Float](repeating: 0, count: count)
                for index in values.indices {
                    let base = (index / stride) * 4 * stride + (index % stride)
                    let sum = Double(old[base]) + Double(old[base + stride])
                            + Double(old[base + 2 * stride]) + Double(old[base + 3 * stride])
                    values[index] = Float(sum / 4)
                }
                result[name] = NativeTensor(shape: shape, values: values)
            }
        }
        return (shared, result)
    }
}

extension MPSGraph {
    /// Compact NAF (v1 and v2) with original-resolution encoder skips. Every
    /// learned weight, intermediate and prediction remains Float32. The head
    /// is linear for scalar and normal components; no output transform follows.
    func compactMaterialNetwork(input: MPSGraphTensor, architecture: NativeArchitecture,
                                parameters: [String: MPSGraphTensor], adapter: NativeAdapterConfiguration?,
                                channelsLast: Bool) -> MPSGraphTensor {
        let channelAxis = channelsLast ? 3 : 1
        func affine(_ name: String) -> MPSGraphTensor {
            let tensor = parameters[name]!
            return channelsLast ? reshape(tensor, shape: [1, 1, 1, -1], name: nil) : tensor
        }
        func reflectPad(_ tensor: MPSGraphTensor, amount: Int) -> MPSGraphTensor {
            guard amount > 0 else { return tensor }
            let edges = channelsLast ? [0, amount, amount, 0] : [0, 0, amount, amount]
            return padTensor(tensor, with: .reflect, leftPadding: edges.map(NSNumber.init(value:)),
                rightPadding: edges.map(NSNumber.init(value:)), constantValue: 0, name: nil)
        }
        func rawConvolution(_ input: MPSGraphTensor, _ weight: MPSGraphTensor,
                            kernel: Int, stride: Int, groups: Int, dilation: Int = 1) -> MPSGraphTensor {
            var source = input
            if stride == 1 && kernel > 1 {
                source = reflectPad(source, amount: (kernel / 2) * dilation)
            }
            if groups > 1 {
                // Dedicated depthwiseConvolution2D is ~3.25x faster than grouped
                // convolution2D on Apple M2 Max while keeping exact Float32 math.
                let dwWeights = channelsLast
                    ? transpose(weight, permutation: [2, 3, 0, 1], name: nil)
                    : reshape(weight, shape: [1, NSNumber(value: groups), NSNumber(value: kernel), NSNumber(value: kernel)], name: nil)
                let descriptor = MPSGraphDepthwiseConvolution2DOpDescriptor(
                    strideInX: stride, strideInY: stride,
                    dilationRateInX: dilation, dilationRateInY: dilation,
                    paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
                    paddingStyle: .explicit,
                    dataLayout: channelsLast ? .NHWC : .NCHW,
                    weightsLayout: channelsLast ? .HWIO : .OIHW)!
                return depthwiseConvolution2D(source, weights: dwWeights, descriptor: descriptor, name: nil)
            }
            let descriptor = MPSGraphConvolution2DOpDescriptor(strideInX: stride, strideInY: stride,
                dilationRateInX: dilation, dilationRateInY: dilation, groups: 1,
                paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
                paddingStyle: .explicit, dataLayout: channelsLast ? .NHWC : .NCHW,
                weightsLayout: channelsLast ? .HWIO : .OIHW)!
            let kernelWeights = channelsLast ? transpose(weight, permutation: [2, 3, 1, 0], name: nil) : weight
            return convolution2D(source, weights: kernelWeights, descriptor: descriptor, name: nil)
        }
        func conv(_ input: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let kernel = architecture.convolutionKernelSize(name), stride = architecture.convolutionStride(name)
            let groups = architecture.convolutionGroups(name), dilation = architecture.convolutionDilation(name)
            var value = addition(rawConvolution(input, parameters[name + ".weight"]!, kernel: kernel,
                stride: stride, groups: groups, dilation: dilation), affine(name + ".bias"), name: nil)
            if let adapter, groups == 1, let downWeight = parameters[name + ".down.weight"],
               let upWeight = parameters[name + ".up.weight"] {
                let down = rawConvolution(input, downWeight, kernel: kernel, stride: stride, groups: 1, dilation: dilation)
                let up = rawConvolution(down, upWeight, kernel: 1, stride: 1, groups: 1)
                value = addition(value, scaled(up, adapter.alpha / Double(adapter.rank)), name: nil)
            }
            return value
        }
        func normalize(_ input: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let mean = self.mean(of: input, axes: [NSNumber(value: channelAxis)], name: nil)
            let centered = subtraction(input, mean, name: nil)
            let variance = self.mean(of: square(with: centered, name: nil),
                axes: [NSNumber(value: channelAxis)], name: nil)
            let invStd = reciprocalSquareRoot(addition(variance, scalar(1e-6), name: nil), name: nil)
            let normalized = multiplication(centered, invStd, name: nil)
            return addition(multiplication(normalized, affine(name + ".weight"), name: nil), affine(name + ".bias"), name: nil)
        }
        func gate(_ input: MPSGraphTensor) -> MPSGraphTensor {
            // Split avoids two separate slice backward zero-pad allocations,
            // saving ~4.1 GB of Metal memory and ~79 ms/step bit-identically.
            let parts = split(input, numSplits: 2, axis: channelAxis, name: nil)
            return multiplication(parts[0], parts[1], name: nil)
        }
        func localSpatialAttention(_ input: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let padded = reflectPad(input, amount: 2)
            let descriptor = MPSGraphPooling2DOpDescriptor(kernelWidth: 5, kernelHeight: 5,
                strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1,
                paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
                paddingStyle: .explicit, dataLayout: channelsLast ? .NHWC : .NCHW)!
            descriptor.includeZeroPadToAverage = false
            let pooled = avgPooling2D(withSourceTensor: padded, descriptor: descriptor, name: nil)
            return conv(pooled, name + ".attention")
        }
        func block(_ input: MPSGraphTensor, _ name: String, attentionMode: Int) -> MPSGraphTensor {
            var value = conv(normalize(input, name + ".norm1"), name + ".expand")
            value = gate(conv(value, name + ".depthwise"))
            if attentionMode == 1 {
                let attention = conv(mean(of: value, axes: channelsLast ? [1, 2] : [2, 3], name: nil), name + ".attention")
                value = multiplication(value, attention, name: nil)
            } else if attentionMode == 2 {
                let attention = localSpatialAttention(value, name)
                value = multiplication(value, attention, name: nil)
            }
            value = conv(value, name + ".project")
            let residual = addition(input, multiplication(value, affine(name + ".beta"), name: nil), name: nil)
            value = conv(normalize(residual, name + ".norm2"), name + ".ffn_expand")
            value = conv(gate(value), name + ".ffn_project")
            return addition(residual, multiplication(value, affine(name + ".gamma"), name: nil), name: nil)
        }
        func nearestRepeat(_ source: MPSGraphTensor) -> MPSGraphTensor {
            let shape = source.shape!.map(\.intValue)
            if !channelsLast {
                return resize(source, size: [NSNumber(value: shape[2] * 2), NSNumber(value: shape[3] * 2)],
                    mode: .nearest, centerResult: true, alignCorners: false, layout: .NCHW, name: nil)
            }
            // Native NHWC fallback (Metal NHWC resize gradient rejects some channel counts).
            let expanded = reshape(source, shape: [shape[0], shape[1], 1, shape[2], 1, shape[3]].map(NSNumber.init(value:)), name: nil)
            let rows = concatTensors([expanded, expanded], dimension: 2, name: nil)
            let samples = concatTensors([rows, rows], dimension: 4, name: nil)
            return reshape(samples, shape: [shape[0], shape[1] * 2, shape[2] * 2, shape[3]].map(NSNumber.init(value:)), name: nil)
        }
        func pixelShuffle2x(_ source: MPSGraphTensor, outChannels: Int) -> MPSGraphTensor {
            // Exact CRD (Channel-Row-Column) sub-pixel shuffle matching PyTorch
            // PixelShuffle(2) and Core ML ReorganizeData(PIXEL_SHUFFLE, 2).
            let shape = source.shape!.map(\.intValue)
            if !channelsLast {
                let batch = shape[0], height = shape[2], width = shape[3]
                let unstacked = reshape(source, shape: [batch, outChannels, 2, 2, height, width].map(NSNumber.init(value:)), name: nil)
                let permuted = transpose(unstacked, permutation: [0, 1, 4, 2, 5, 3], name: nil)
                return reshape(permuted, shape: [batch, outChannels, height * 2, width * 2].map(NSNumber.init(value:)), name: nil)
            }
            let batch = shape[0], height = shape[1], width = shape[2]
            let unstacked = reshape(source, shape: [batch, height, width, outChannels, 2, 2].map(NSNumber.init(value:)), name: nil)
            let permuted = transpose(unstacked, permutation: [0, 1, 4, 2, 5, 3], name: nil)
            return reshape(permuted, shape: [batch, height * 2, width * 2, outChannels].map(NSNumber.init(value:)), name: nil)
        }

        let source = channelsLast ? transpose(input, permutation: [0, 2, 3, 1], name: nil) : input
        if architecture.isCompactV2 {
            let stem = conv(source, "input")
            var value = stem, skips: [MPSGraphTensor] = []
            for level in 0..<3 {
                let name = "encoder.\(level)"
                value = block(value, name, attentionMode: NativeCompactNetwork.v2UsesLSCA(name) ? 2 : 0)
                skips.append(value)
                value = conv(value, "down.\(level)")
            }
            for index in 0..<4 {
                value = block(value, "middle.\(index)", attentionMode: 2)
            }
            for level in (0..<3).reversed() {
                // ICNR ties the four shuffle slots only at initialization. In
                // v2.1 no slot can learn a separate gain or offset after training.
                let projected = conv(value, "up.\(level)")
                let upsampled = architecture.usesSharedUpsampling
                    ? nearestRepeat(projected)
                    : pixelShuffle2x(projected, outChannels: architecture.width << level)
                value = addition(upsampled, skips[level], name: nil)
                let name = "decoder.\(level)"
                value = block(value, name, attentionMode: NativeCompactNetwork.v2UsesLSCA(name) ? 2 : 0)
            }
            value = addition(value, multiplication(stem, affine("stem_scale"), name: nil), name: nil)
            value = conv(value, "output")
            return channelsLast ? transpose(value, permutation: [0, 3, 1, 2], name: nil) : value
        }

        var value = conv(source, "input"), skips: [MPSGraphTensor] = []
        for level in 0..<3 {
            value = block(value, "encoder.\(level)", attentionMode: 1)
            skips.append(value)
            value = conv(value, "down.\(level)")
        }
        value = block(value, "middle", attentionMode: 1)
        for level in (0..<3).reversed() {
            value = addition(nearestRepeat(conv(value, "up.\(level)")), skips[level], name: nil)
            value = block(value, "decoder.\(level)", attentionMode: 1)
        }
        value = conv(value, "output")
        return channelsLast ? transpose(value, permutation: [0, 3, 1, 2], name: nil) : value
    }
}
