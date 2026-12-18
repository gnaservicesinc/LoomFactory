import CoreML
import Foundation

/// Exports the versioned native products using Core ML's public protobuf
/// specification. The generated model contains actual learned Float32 weights.
/// Specification fields are documented in Apple's mlmodel/format/{Model,
/// FeatureTypes,NeuralNetwork}.proto; no converter subprocess is involved.
public enum NativeCoreML {
    @discardableResult
    public static func export(weights: [String: NativeTensor], architecture: NativeArchitecture,
                              imageSize: Int, to url: URL) throws -> URL {
        let bytes = try modelData(weights: weights, mapKind: architecture.mapKind,
                                  width: architecture.width, blocks: architecture.blocks,
                                  imageSize: imageSize, identifier: architecture.identifier)
        try bytes.write(to: url, options: .atomic)
        let compiled = try MLModel.compileModel(at: url)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: configuration)
        guard model.modelDescription.inputDescriptionsByName[architecture.product.inputName]?.multiArrayConstraint?.shape.count == 4,
              model.modelDescription.outputDescriptionsByName[architecture.outputName] != nil else {
            throw NativeIOError.invalid("The compiled Core ML model does not retain the native NCHW tensor interface.")
        }
        return compiled
    }

    static func modelData(weights: [String: NativeTensor], mapKind: String,
                          width: Int, blocks: Int, imageSize: Int,
                          identifier: String = NativeArchitecture.identifier) throws -> Data {
        guard (32...8192).contains(imageSize) else {
            throw NativeIOError.invalid("Invalid Core ML default image size.")
        }
        let architecture = try NativeArchitecture(mapKind: mapKind, width: width, blocks: blocks, identifier: identifier)
        let channels = architecture.outputChannels
        let expected = architecture.parameterShapes
        guard Set(expected.keys) == Set(weights.keys) else {
            throw NativeIOError.invalid("Core ML export requires exactly the \(identifier) parameter names.")
        }
        for (name, shape) in expected {
            guard let tensor = weights[name], tensor.shape == shape else {
                throw NativeIOError.invalid("Core ML export weight \(name) has an incompatible shape.")
            }
            try NativeWeights.validate(tensor, name: name)
        }
        if architecture.isFlowV2 {
            guard let spec = architecture.flowSpec,
                  imageSize >= spec.minimumGridSize,
                  imageSize.isMultiple(of: spec.gridMultiple) else {
                throw NativeIOError.invalid("Flow U-Net v2 Core ML export requires dimensions at least \(architecture.flowSpec?.minimumGridSize ?? 32) and divisible by \(architecture.flowSpec?.gridMultiple ?? 16).")
            }
            return flowV2ModelData(weights: weights, architecture: architecture, imageSize: imageSize)
        }
        if architecture.isCompact {
            guard imageSize.isMultiple(of: 8) else {
                throw NativeIOError.invalid("Compact Core ML export requires dimensions divisible by eight without resizing or padding.")
            }
            if architecture.isCompactV2 {
                return compactV2ModelData(weights: weights, architecture: architecture, imageSize: imageSize)
            }
            return compactModelData(weights: weights, architecture: architecture, imageSize: imageSize)
        }

        var network = CoreMLWire()
        network.integer(5, 1) // EXACT_ARRAY_MAPPING retains NCHW rank 4.
        network.integer(6, 1) // RANK4_IMAGE_MAPPING disables legacy rank-5 mapping.
        func layer(_ name: String, _ inputs: [String], _ output: String, _ field: Int, _ params: CoreMLWire,
                   inputRanks: [Int]? = nil, outputRank: Int = 4) {
            var node = CoreMLWire()
            node.string(1, name)
            for input in inputs { node.string(2, input) }
            node.string(3, output)
            for (index, _) in inputs.enumerated() {
                var tensor = CoreMLWire(); tensor.integer(1, inputRanks?[index] ?? 4)
                node.message(4, tensor)
            }
            var outputTensor = CoreMLWire(); outputTensor.integer(1, outputRank)
            node.message(5, outputTensor)
            node.message(field, params)
            network.message(1, node)
        }
        func convolution(_ name: String, _ input: String, _ output: String) {
            let weight = weights[name + ".weight"]!
            let bias = weights[name + ".bias"]!
            var params = CoreMLWire()
            params.integer(1, weight.shape[0])
            params.integer(2, weight.shape[1])
            params.integer(10, 1)
            params.integers(20, [3, 3])
            let stride = architecture.convolutionStride(name)
            params.integers(30, [stride, stride])
            let dilation = architecture.convolutionDilation(name)
            params.integers(40, [dilation, dilation])
            if stride == 2 {
                // Explicit symmetric pad 1 preserves the native sampling origin
                // for even as well as odd dimensions. SAME can shift it.
                var edge = CoreMLWire(); edge.integer(1, 1); edge.integer(2, 1)
                var borders = CoreMLWire(); borders.message(10, edge); borders.message(10, edge)
                var padding = CoreMLWire(); padding.message(1, borders)
                params.message(50, padding)
            } else {
                params.message(51, CoreMLWire()) // SAME 3x3 stride 1: symmetric zero pad 1.
            }
            params.integer(70, 1)
            var kernel = CoreMLWire(); kernel.floats(1, weight.values)
            var offset = CoreMLWire(); offset.floats(1, bias.values)
            params.message(90, kernel); params.message(91, offset)
            layer(name, [input], output, 100, params)
        }
        func activation(_ name: String, _ input: String, _ output: String, _ kind: Int) {
            var params = CoreMLWire(); params.message(kind, CoreMLWire())
            layer(name, [input], output, 130, params)
        }
        func hiddenActivation(_ name: String, _ input: String, _ output: String) {
            guard architecture.usesLeakyActivation else { activation(name, input, output, 10); return }
            // ActivationParams.leakyReLU = 15, ActivationLeakyReLU.alpha = 1.
            // The separate model identity preserves existing exported graphs.
            var slope = CoreMLWire(); slope.float(1, Float(architecture.hiddenNegativeSlope))
            var params = CoreMLWire(); params.message(15, slope)
            layer(name, [input], output, 130, params)
        }
        func scalar(_ name: String, _ input: String, _ output: String, field: Int, value: Float) {
            var params = CoreMLWire(); params.float(1, value)
            layer(name, [input], output, field, params)
        }
        func nearestDouble(_ name: String, _ input: String, matching reference: String) -> String {
            var upsample = CoreMLWire(); upsample.integers(1, [2, 2]); upsample.integer(5, 0)
            layer(name + ".nearest", [input], name + ".nearest", 210, upsample)
            // Derive spatial ends at inference. The legacy Crop layer requires
            // static reference dimensions, while ND slice supports flexible sizes.
            layer(name + ".shape", [reference], name + ".shape", 1065, CoreMLWire(), outputRank: 1)
            var zeros = CoreMLWire(); zeros.integers(1, [4])
            var values = CoreMLWire(); values.floats(1, [0, 0, 0, 0]); zeros.message(2, values)
            layer(name + ".begin", [], name + ".begin", 1070, zeros, outputRank: 1)
            var crop = CoreMLWire(); crop.integers(2, [1, 1, 1, 1]); crop.integers(4, [1, 1, 0, 0])
            crop.integers(5, [1, 1, 1, 1]); crop.integers(6, [0, 0, 0, 0])
            layer(name + ".trim", [name + ".nearest", name + ".begin", name + ".shape"],
                name + ".trim", 1000, crop, inputRanks: [4, 1, 1])
            return name + ".trim"
        }

        convolution("input", architecture.product.inputName, "input_conv")
        hiddenActivation("input_relu", "input_conv", "input_relu")
        var value = "input_relu"
        if architecture.isPyramid {
            convolution("encoder.half", value, "encoder.half.conv")
            hiddenActivation("encoder.half.relu", "encoder.half.conv", "encoder.half.relu")
            convolution("encoder.quarter", "encoder.half.relu", "encoder.quarter.conv")
            hiddenActivation("encoder.quarter.relu", "encoder.quarter.conv", "encoder.quarter.relu")
            value = "encoder.quarter.relu"
        }
        for index in 0..<blocks {
            let prefix = "body.\(index)"
            convolution(prefix + ".conv1", value, prefix + ".conv1")
            hiddenActivation(prefix + ".relu1", prefix + ".conv1", prefix + ".relu1")
            convolution(prefix + ".conv2", prefix + ".relu1", prefix + ".conv2")
            layer(prefix + ".residual", [value, prefix + ".conv2"], prefix + ".residual", 230, CoreMLWire())
            hiddenActivation(prefix + ".relu2", prefix + ".residual", prefix + ".relu2")
            value = prefix + ".relu2"
        }
        if architecture.isPyramid {
            value = nearestDouble("decoder.half", value, matching: "encoder.half.relu")
            convolution("decoder.half", value, "decoder.half.conv")
            layer("decoder.half.skip", ["decoder.half.conv", "encoder.half.relu"], "decoder.half.skip", 230, CoreMLWire())
            hiddenActivation("decoder.half.relu", "decoder.half.skip", "decoder.half.relu")
            value = nearestDouble("decoder.full", "decoder.half.relu", matching: "input_relu")
            convolution("decoder.full", value, "decoder.full.conv")
            layer("decoder.full.skip", ["decoder.full.conv", "input_relu"], "decoder.full.skip", 230, CoreMLWire())
            hiddenActivation("decoder.full.relu", "decoder.full.skip", "decoder.full.relu")
            value = "decoder.full.relu"
        }
        convolution("output", value, "logits")
        if mapKind != "normal" || !architecture.isPyramidV2 {
            activation("output_sigmoid", "logits", mapKind == "normal" ? "sigmoid" : "material_value", 40)
        }
        if mapKind == "normal" {
            // Match torch.normalize(v, dim=1, eps=1e-6): denominator is
            // max(sqrt(sum(v*v)), eps), not sqrt(sum(v*v) + eps).
            let vector: String
            if architecture.isPyramidV2 { vector = "logits" }
            else {
                scalar("normal_scale", "sigmoid", "normal_scaled", field: 231, value: 2)
                scalar("normal_center", "normal_scaled", "normal_vector", field: 230, value: -1)
                vector = "normal_vector"
            }
            var reduce = CoreMLWire(); reduce.integers(1, [1]); reduce.integer(2, 1)
            layer("normal_length", [vector], "normal_length", 1255, reduce)
            var clamp = CoreMLWire(); clamp.float(1, 1e-6); clamp.float(2, Float.greatestFiniteMagnitude)
            layer("normal_denominator", ["normal_length"], "normal_denominator", 660, clamp)
            layer("normal_unit", [vector, "normal_denominator"], "normal_unit", 890, CoreMLWire())
            scalar("normal_half", "normal_unit", "normal_half", field: 231, value: 0.5)
            scalar("normal_output", "normal_half", "material_value", field: 230, value: 0.5)
        }
        var outputShape = CoreMLWire(); outputShape.integers(1, [1, channels, 0, 0])
        layer("output_nchw", ["material_value"], architecture.outputName, 1150, outputShape)

        var description = CoreMLWire()
        description.message(1, feature(name: architecture.product.inputName, channels: architecture.product.inputChannels, size: imageSize, flexible: true))
        description.message(10, feature(name: architecture.outputName, channels: channels, size: imageSize, flexible: true))
        var metadata = CoreMLWire()
        metadata.string(1, "Texture Loom model trained natively in Loom Factory")
        for (key, value) in ["loom.schema": "loom-factory-model-v1", "loom.architecture": identifier] {
            var pair = CoreMLWire(); pair.string(1, key); pair.string(2, value)
            metadata.message(100, pair)
        }
        description.message(100, metadata)
        var model = CoreMLWire()
        // macOS 13 matches the original deployed minimum. Older specification
        // versions return legacy rank-5 arrays when spatial output sizes vary.
        model.integer(1, 7)
        model.message(2, description)
        model.message(500, network)
        return model.data
    }

    /// The compact model's linear output, reflection borders, channel-wise
    /// normalization and exact nearest replication are inference contracts.
    /// Keep this constructor separate so older exported graphs remain unchanged.
    private static func compactModelData(weights: [String: NativeTensor], architecture: NativeArchitecture,
                                         imageSize: Int) -> Data {
        var network = CoreMLWire()
        network.integer(5, 1) // EXACT_ARRAY_MAPPING
        network.integer(6, 1) // RANK4_IMAGE_MAPPING
        func layer(_ name: String, _ inputs: [String], _ outputs: [String], _ field: Int, _ params: CoreMLWire) {
            var node = CoreMLWire()
            node.string(1, name)
            for input in inputs { node.string(2, input) }
            for output in outputs { node.string(3, output) }
            for _ in inputs {
                var tensor = CoreMLWire(); tensor.integer(1, 4); node.message(4, tensor)
            }
            for _ in outputs {
                var tensor = CoreMLWire(); tensor.integer(1, 4); node.message(5, tensor)
            }
            node.message(field, params); network.message(1, node)
        }
        func operation(_ name: String, _ inputs: [String], _ field: Int, _ params: CoreMLWire = CoreMLWire()) -> String {
            layer(name, inputs, [name], field, params); return name
        }
        func constant(_ name: String, _ values: [Float], shape: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, shape)
            var data = CoreMLWire(); data.floats(1, values); params.message(2, data)
            return operation(name, [], 1070, params)
        }
        func parameter(_ name: String) -> String {
            let tensor = weights[name]!
            return constant(name, tensor.values, shape: tensor.shape)
        }
        let epsilon = constant("normalization_epsilon", [1e-6], shape: [1, 1, 1, 1])
        func mean(_ name: String, _ input: String, axes: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, axes); params.integer(2, 1)
            return operation(name, [input], 1280, params)
        }
        func convolution(_ name: String, _ input: String, stride: Int = 1, groups: Int = 1) -> String {
            let weight = weights[name + ".weight"]!, bias = weights[name + ".bias"]!
            let kernel = weight.shape[2]
            var source = input
            if stride == 1, kernel > 1 {
                var edge = CoreMLWire(); edge.integer(1, kernel / 2); edge.integer(2, kernel / 2)
                var borders = CoreMLWire(); borders.message(10, edge); borders.message(10, edge)
                var padding = CoreMLWire(); padding.message(2, CoreMLWire()); padding.message(10, borders)
                source = operation(name + ".reflect", [input], 200, padding)
            }
            var params = CoreMLWire()
            params.integer(1, weight.shape[0]); params.integer(2, weight.shape[1]); params.integer(10, groups)
            params.integers(20, [kernel, kernel]); params.integers(30, [stride, stride]); params.integers(40, [1, 1])
            params.message(50, CoreMLWire()) // VALID: reflection, if needed, is explicit above.
            params.integer(70, 1)
            var values = CoreMLWire(); values.floats(1, weight.values); params.message(90, values)
            var offsets = CoreMLWire(); offsets.floats(1, bias.values); params.message(91, offsets)
            return operation(name, [source], 100, params)
        }
        func normalize(_ name: String, _ input: String) -> String {
            let average = mean(name + ".mean", input, axes: [1])
            let centered = operation(name + ".centered", [input, average], 905)
            let squares = operation(name + ".squares", [centered, centered], 900)
            let variance = mean(name + ".variance", squares, axes: [1])
            let adjusted = operation(name + ".adjusted_variance", [variance, epsilon], 880)
            var squareRoot = CoreMLWire(); squareRoot.integer(1, 0)
            let denominator = operation(name + ".denominator", [adjusted], 220, squareRoot)
            let normalized = operation(name + ".normalized", [centered, denominator], 890)
            let gain = parameter(name + ".weight"), bias = parameter(name + ".bias")
            let scaled = operation(name + ".scaled", [normalized, gain], 900)
            return operation(name + ".output", [scaled, bias], 880)
        }
        func gate(_ name: String, _ input: String) -> String {
            var split = CoreMLWire(); split.integer(1, 1); split.integer(2, 2)
            let first = name + ".first", second = name + ".second"
            layer(name + ".split", [input], [first, second], 975, split)
            return operation(name, [first, second], 900)
        }
        func block(_ name: String, _ input: String, channels: Int) -> String {
            var value = convolution(name + ".expand", normalize(name + ".norm1", input))
            value = convolution(name + ".depthwise", value, groups: channels * 2)
            value = gate(name + ".gate1", value)
            let pooled = mean(name + ".pooled", value, axes: [2, 3])
            let attention = convolution(name + ".attention", pooled)
            value = operation(name + ".attended", [value, attention], 900)
            value = convolution(name + ".project", value)
            let beta = parameter(name + ".beta")
            let scaled = operation(name + ".scaled_residual", [value, beta], 900)
            let residual = operation(name + ".residual", [input, scaled], 880)
            value = convolution(name + ".ffn_expand", normalize(name + ".norm2", residual))
            value = convolution(name + ".ffn_project", gate(name + ".gate2", value))
            let gamma = parameter(name + ".gamma")
            value = operation(name + ".scaled_ffn", [value, gamma], 900)
            return operation(name + ".output", [residual, value], 880)
        }
        var value = convolution("input", "rgb"), skips: [String] = []
        for level in 0..<3 {
            value = block("encoder.\(level)", value, channels: architecture.width << level)
            skips.append(value)
            value = convolution("down.\(level)", value, stride: 2)
        }
        value = block("middle", value, channels: architecture.width * 8)
        for level in (0..<3).reversed() {
            value = convolution("up.\(level)", value)
            var upsample = CoreMLWire(); upsample.integers(1, [2, 2]); upsample.integer(5, 0)
            value = operation("up.\(level).nearest", [value], 210, upsample)
            value = operation("up.\(level).skip", [value, skips[level]], 880)
            value = block("decoder.\(level)", value, channels: architecture.width << level)
        }
        value = convolution("output", value)
        if architecture.isPhoto { value = operation("photo_rgb_residual", ["rgb", value], 880) }
        var outputShape = CoreMLWire(); outputShape.integers(1, [1, architecture.outputChannels, 0, 0])
        layer("output_nchw", [value], [architecture.outputName], 1150, outputShape)

        var description = CoreMLWire()
        description.message(1, feature(name: architecture.product.inputName, channels: architecture.product.inputChannels, size: imageSize, flexible: true))
        description.message(10, feature(name: architecture.outputName, channels: architecture.outputChannels, size: imageSize, flexible: true))
        var metadata = CoreMLWire(); metadata.string(1, "Texture Loom model trained natively in Loom Factory")
        var attributes = ["loom.schema": "loom-factory-model-v1", "loom.architecture": architecture.identifier]
        if architecture.isPhoto { attributes["loom.schema"] = "loom-factory-photo-model-v1"; attributes["loom.product"] = architecture.mapKind; attributes["loom.width"] = String(architecture.width) }
        for (key, value) in attributes {
            var pair = CoreMLWire(); pair.string(1, key); pair.string(2, value); metadata.message(100, pair)
        }
        description.message(100, metadata)
        var model = CoreMLWire(); model.integer(1, 7); model.message(2, description); model.message(500, network)
        return model.data
    }

    /// Compact NAF v2 Core ML export: 4 dilated middle blocks, local 5x5
    /// spatial context attention at scales 2-3, versioned 2x
    /// upsampling, and scaled full-resolution stem skip.
    private static func compactV2ModelData(weights: [String: NativeTensor], architecture: NativeArchitecture,
                                           imageSize: Int) -> Data {
        var network = CoreMLWire()
        network.integer(5, 1) // EXACT_ARRAY_MAPPING
        network.integer(6, 1) // RANK4_IMAGE_MAPPING
        func layer(_ name: String, _ inputs: [String], _ outputs: [String], _ field: Int, _ params: CoreMLWire) {
            var node = CoreMLWire()
            node.string(1, name)
            for input in inputs { node.string(2, input) }
            for output in outputs { node.string(3, output) }
            for _ in inputs {
                var tensor = CoreMLWire(); tensor.integer(1, 4); node.message(4, tensor)
            }
            for _ in outputs {
                var tensor = CoreMLWire(); tensor.integer(1, 4); node.message(5, tensor)
            }
            node.message(field, params); network.message(1, node)
        }
        func operation(_ name: String, _ inputs: [String], _ field: Int, _ params: CoreMLWire = CoreMLWire()) -> String {
            layer(name, inputs, [name], field, params); return name
        }
        func constant(_ name: String, _ values: [Float], shape: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, shape)
            var data = CoreMLWire(); data.floats(1, values); params.message(2, data)
            return operation(name, [], 1070, params)
        }
        func parameter(_ name: String) -> String {
            let tensor = weights[name]!
            return constant(name, tensor.values, shape: tensor.shape)
        }
        let epsilon = constant("normalization_epsilon", [1e-6], shape: [1, 1, 1, 1])
        func reflectPad(_ name: String, _ input: String, amount: Int) -> String {
            var edge = CoreMLWire(); edge.integer(1, amount); edge.integer(2, amount)
            var borders = CoreMLWire(); borders.message(10, edge); borders.message(10, edge)
            var padding = CoreMLWire(); padding.message(2, CoreMLWire()); padding.message(10, borders)
            return operation(name, [input], 200, padding)
        }
        func mean(_ name: String, _ input: String, axes: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, axes); params.integer(2, 1)
            return operation(name, [input], 1280, params)
        }
        func convolution(_ name: String, _ input: String, stride: Int = 1, groups: Int = 1, dilation: Int = 1) -> String {
            let weight = weights[name + ".weight"]!, bias = weights[name + ".bias"]!
            let kernel = weight.shape[2]
            var source = input
            if stride == 1, kernel > 1 {
                source = reflectPad(name + ".reflect", input, amount: (kernel / 2) * dilation)
            }
            var params = CoreMLWire()
            params.integer(1, weight.shape[0]); params.integer(2, weight.shape[1]); params.integer(10, groups)
            params.integers(20, [kernel, kernel]); params.integers(30, [stride, stride]); params.integers(40, [dilation, dilation])
            params.message(50, CoreMLWire()) // VALID: reflection, if needed, is explicit above.
            params.integer(70, 1)
            var values = CoreMLWire(); values.floats(1, weight.values); params.message(90, values)
            var offsets = CoreMLWire(); offsets.floats(1, bias.values); params.message(91, offsets)
            return operation(name, [source], 100, params)
        }
        func normalize(_ name: String, _ input: String) -> String {
            let average = mean(name + ".mean", input, axes: [1])
            let centered = operation(name + ".centered", [input, average], 905)
            let squares = operation(name + ".squares", [centered, centered], 900)
            let variance = mean(name + ".variance", squares, axes: [1])
            let adjusted = operation(name + ".adjusted_variance", [variance, epsilon], 880)
            var squareRoot = CoreMLWire(); squareRoot.integer(1, 0)
            let denominator = operation(name + ".denominator", [adjusted], 220, squareRoot)
            let normalized = operation(name + ".normalized", [centered, denominator], 890)
            let gain = parameter(name + ".weight"), bias = parameter(name + ".bias")
            let scaled = operation(name + ".scaled", [normalized, gain], 900)
            return operation(name + ".output", [scaled, bias], 880)
        }
        func gate(_ name: String, _ input: String) -> String {
            var split = CoreMLWire(); split.integer(1, 1); split.integer(2, 2)
            let first = name + ".first", second = name + ".second"
            layer(name + ".split", [input], [first, second], 975, split)
            return operation(name, [first, second], 900)
        }
        func localSpatialAttention(_ name: String, _ input: String) -> String {
            let padded = reflectPad(name + ".lsca_reflect", input, amount: 2)
            var pool = CoreMLWire()
            pool.integer(1, 1) // AVERAGE
            pool.integers(10, [5, 5])
            pool.integers(20, [1, 1])
            pool.message(30, CoreMLWire()) // ValidPadding
            pool.integer(50, 1) // avgPoolExcludePadding
            let pooled = operation(name + ".lsca_pool", [padded], 120, pool)
            return convolution(name + ".attention", pooled)
        }
        func block(_ name: String, _ input: String, channels: Int) -> String {
            let dilation = architecture.convolutionDilation(name + ".depthwise")
            var value = convolution(name + ".expand", normalize(name + ".norm1", input))
            value = convolution(name + ".depthwise", value, groups: channels * 2, dilation: dilation)
            value = gate(name + ".gate1", value)
            if NativeCompactNetwork.v2UsesLSCA(name) {
                let attention = localSpatialAttention(name, value)
                value = operation(name + ".attended", [value, attention], 900)
            }
            value = convolution(name + ".project", value)
            let beta = parameter(name + ".beta")
            let scaled = operation(name + ".scaled_residual", [value, beta], 900)
            let residual = operation(name + ".residual", [input, scaled], 880)
            value = convolution(name + ".ffn_expand", normalize(name + ".norm2", residual))
            value = convolution(name + ".ffn_project", gate(name + ".gate2", value))
            let gamma = parameter(name + ".gamma")
            value = operation(name + ".scaled_ffn", [value, gamma], 900)
            return operation(name + ".output", [residual, value], 880)
        }

        let stem = convolution("input", architecture.product.inputName)
        var value = stem, skips: [String] = []
        for level in 0..<3 {
            value = block("encoder.\(level)", value, channels: architecture.width << level)
            skips.append(value)
            value = convolution("down.\(level)", value, stride: 2)
        }
        for index in 0..<4 {
            value = block("middle.\(index)", value, channels: architecture.width * 8)
        }
        for level in (0..<3).reversed() {
            value = convolution("up.\(level)", value)
            if architecture.usesSharedUpsampling {
                var upsample = CoreMLWire(); upsample.integers(1, [2, 2]); upsample.integer(5, 0)
                value = operation("up.\(level).nearest", [value], 210, upsample)
            } else {
                var shuffle = CoreMLWire()
                shuffle.integer(1, 2) // blockSize = 2
                shuffle.integer(2, 2) // mode = PIXEL_SHUFFLE
                value = operation("up.\(level).pixel_shuffle", [value], 345, shuffle)
            }
            value = operation("up.\(level).skip", [value, skips[level]], 880)
            value = block("decoder.\(level)", value, channels: architecture.width << level)
        }
        let stemScale = parameter("stem_scale")
        let scaledStem = operation("stem_skip.scaled", [stem, stemScale], 900)
        value = operation("stem_skip.output", [value, scaledStem], 880)
        value = convolution("output", value)
        var outputShape = CoreMLWire(); outputShape.integers(1, [1, architecture.outputChannels, 0, 0])
        layer("output_nchw", [value], [architecture.outputName], 1150, outputShape)

        var description = CoreMLWire()
        description.message(1, feature(name: architecture.product.inputName, channels: architecture.product.inputChannels, size: imageSize, flexible: true))
        description.message(10, feature(name: architecture.outputName, channels: architecture.outputChannels, size: imageSize, flexible: true))
        var metadata = CoreMLWire(); metadata.string(1, "Texture Loom model trained natively in Loom Factory")
        let attributes = ["loom.schema": "loom-factory-model-v1", "loom.architecture": architecture.identifier]
        for (key, value) in attributes {
            var pair = CoreMLWire(); pair.string(1, key); pair.string(2, value); metadata.message(100, pair)
        }
        description.message(100, metadata)
        var model = CoreMLWire(); model.integer(1, 7); model.message(2, description); model.message(500, network)
        return model.data
    }

    /// Flow U-Net v2 Core ML export: sinusoidal time embeddings, AdaGN,
    /// circular wrap padding, lossless DCR space-to-depth/depth-to-space stems,
    /// and bottleneck multi-head self-attention.
    private static func flowV2ModelData(weights: [String: NativeTensor], architecture: NativeArchitecture,
                                        imageSize: Int) -> Data {
        let spec = architecture.flowSpec!
        var network = CoreMLWire()
        network.integer(5, 1) // EXACT_ARRAY_MAPPING
        network.integer(6, 1) // RANK4_IMAGE_MAPPING
        func layer(_ name: String, _ inputs: [String], _ outputs: [String], _ field: Int, _ params: CoreMLWire,
                   inputRanks: [Int]? = nil, outputRank: Int = 4) {
            var node = CoreMLWire()
            node.string(1, name)
            for input in inputs { node.string(2, input) }
            for output in outputs { node.string(3, output) }
            for (index, _) in inputs.enumerated() {
                var tensor = CoreMLWire(); tensor.integer(1, inputRanks?[index] ?? 4); node.message(4, tensor)
            }
            for _ in outputs {
                var tensor = CoreMLWire(); tensor.integer(1, outputRank); node.message(5, tensor)
            }
            node.message(field, params); network.message(1, node)
        }
        func operation(_ name: String, _ inputs: [String], _ field: Int, _ params: CoreMLWire = CoreMLWire()) -> String {
            layer(name, inputs, [name], field, params); return name
        }
        func constant(_ name: String, _ values: [Float], shape: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, shape)
            var data = CoreMLWire(); data.floats(1, values); params.message(2, data)
            return operation(name, [], 1070, params)
        }
        func parameter(_ name: String) -> String {
            let tensor = weights[name]!
            return constant(name, tensor.values, shape: tensor.shape)
        }
        let epsilon = constant("normalization_epsilon", [1e-5], shape: [1, 1, 1, 1])
        let oneScalar = constant("adagn_one", [1.0], shape: [1, 1, 1, 1])
        let invSqrt2Scalar = spec.usesVarianceScaling
            ? constant("res_inv_sqrt2", [Float(1.0 / sqrt(2.0))], shape: [1, 1, 1, 1])
            : nil
        let timeFreqs = constant("time.freqs", NativeFlowNetwork.sinusoidalFrequencies, shape: [1, 32, 1, 1])

        func mean(_ name: String, _ input: String, axes: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, axes); params.integer(2, 1)
            return operation(name, [input], 1280, params)
        }
        func concat(_ name: String, _ inputs: [String], axis: Int) -> String {
            var params = CoreMLWire(); params.integer(1, axis); params.integer(2, 0)
            return operation(name, inputs, 980, params)
        }
        func sliceStatic(_ name: String, _ input: String, beginIds: [Int], beginMasks: [Int],
                         endIds: [Int], endMasks: [Int]) -> String {
            var params = CoreMLWire()
            params.integers(1, beginIds)
            params.integers(2, beginMasks)
            params.integers(3, endIds)
            params.integers(4, endMasks)
            params.integers(5, [1, 1, 1, 1])
            params.integers(6, [0, 0, 0, 0])
            return operation(name, [input], 995, params)
        }
        func sliceStatic1D(_ name: String, _ input: String, start: Int, end: Int) -> String {
            var params = CoreMLWire()
            params.integers(1, [start])
            params.integers(2, [0])
            params.integers(3, [end])
            params.integers(4, [0])
            params.integers(5, [1])
            params.integers(6, [0])
            layer(name, [input], [name], 995, params, inputRanks: [1], outputRank: 1)
            return name
        }
        enum CircularPadMode {
            case none, both, heightOnly, widthOnly, top1Left1
            case heightPad(Int), widthPad(Int)
        }
        func circularPadH(_ name: String, _ input: String, pad: Int) -> String {
            let top = sliceStatic(name + ".top", input,
                                  beginIds: [0, 0, -pad, 0], beginMasks: [1, 1, 0, 1],
                                  endIds: [0, 0, 0, 0], endMasks: [1, 1, 1, 1])
            let bottom = sliceStatic(name + ".bottom", input,
                                     beginIds: [0, 0, 0, 0], beginMasks: [1, 1, 0, 1],
                                     endIds: [0, 0, pad, 0], endMasks: [1, 1, 0, 1])
            return concat(name + ".pad_h", [top, input, bottom], axis: 2)
        }
        func circularPadW(_ name: String, _ input: String, pad: Int) -> String {
            let left = sliceStatic(name + ".left", input,
                                   beginIds: [0, 0, 0, -pad], beginMasks: [1, 1, 1, 0],
                                   endIds: [0, 0, 0, 0], endMasks: [1, 1, 1, 1])
            let right = sliceStatic(name + ".right", input,
                                    beginIds: [0, 0, 0, 0], beginMasks: [1, 1, 1, 0],
                                    endIds: [0, 0, 0, pad], endMasks: [1, 1, 1, 0])
            return concat(name + ".pad_w", [left, input, right], axis: 3)
        }
        func circularPadH1(_ name: String, _ input: String) -> String { circularPadH(name, input, pad: 1) }
        func circularPadW1(_ name: String, _ input: String) -> String { circularPadW(name, input, pad: 1) }
        func circularPadTop1Left1(_ name: String, _ input: String) -> String {
            let top = sliceStatic(name + ".top", input,
                                  beginIds: [0, 0, -1, 0], beginMasks: [1, 1, 0, 1],
                                  endIds: [0, 0, 0, 0], endMasks: [1, 1, 1, 1])
            let padH = concat(name + ".pad_h", [top, input], axis: 2)
            let left = sliceStatic(name + ".left", padH,
                                   beginIds: [0, 0, 0, -1], beginMasks: [1, 1, 1, 0],
                                   endIds: [0, 0, 0, 0], endMasks: [1, 1, 1, 1])
            return concat(name + ".pad_w", [left, padH], axis: 3)
        }
        func circularPad1(_ name: String, _ input: String) -> String {
            circularPadW1(name + ".w", circularPadH1(name + ".h", input))
        }
        func conv(_ name: String, _ input: String, stride: Int = 1, groups: Int = 1,
                  circularPad: Bool = false, pad: CircularPadMode? = nil) -> String {
            let weight = weights[name + ".weight"]!, bias = weights[name + ".bias"]!
            let kernelH = weight.shape[2], kernelW = weight.shape[3]
            let padMode = pad ?? (circularPad ? .both : .none)
            let source = switch padMode {
            case .none: input
            case .both: circularPad1(name + ".circ", input)
            case .heightOnly: circularPadH1(name + ".circh", input)
            case .widthOnly: circularPadW1(name + ".circw", input)
            case .top1Left1: circularPadTop1Left1(name + ".circtl", input)
            case .heightPad(let p): circularPadH(name + ".circh", input, pad: p)
            case .widthPad(let p): circularPadW(name + ".circw", input, pad: p)
            }
            var params = CoreMLWire()
            params.integer(1, weight.shape[0]); params.integer(2, weight.shape[1]); params.integer(10, groups)
            params.integers(20, [kernelH, kernelW]); params.integers(30, [stride, stride]); params.integers(40, [1, 1])
            params.message(50, CoreMLWire()) // VALID
            params.integer(70, 1)
            var values = CoreMLWire(); values.floats(1, weight.values); params.message(90, values)
            var offsets = CoreMLWire(); offsets.floats(1, bias.values); params.message(91, offsets)
            return operation(name, [source], 100, params)
        }
        func silu(_ name: String, _ input: String) -> String {
            var act = CoreMLWire(); act.message(40, CoreMLWire())
            let sig = operation(name + ".sigmoid", [input], 130, act)
            return operation(name, [input, sig], 900)
        }
        func expandDimsToRank4(_ name: String, _ input: String, axes: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, axes)
            layer(name, [input], [name], 1125, params, inputRanks: [1], outputRank: 4)
            return name
        }
        func reshapeRank4(_ name: String, _ input: String, shape: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, shape)
            return operation(name, [input], 1150, params)
        }
        func transpose(_ name: String, _ input: String, axes: [Int]) -> String {
            var params = CoreMLWire(); params.integers(1, axes)
            return operation(name, [input], 985, params)
        }
        func groupNorm(_ name: String, _ input: String, channels: Int) -> String {
            let grouped = reshapeRank4(name + ".group", input, shape: [spec.groups, channels / spec.groups, 0, 0])
            let average = mean(name + ".mean", grouped, axes: [1, 2, 3])
            let centered = operation(name + ".centered", [grouped, average], 905)
            let squares = operation(name + ".squares", [centered, centered], 900)
            let variance = mean(name + ".variance", squares, axes: [1, 2, 3])
            let adjusted = operation(name + ".adjusted_variance", [variance, epsilon], 880)
            var squareRoot = CoreMLWire(); squareRoot.integer(1, 0)
            let denominator = operation(name + ".denominator", [adjusted], 220, squareRoot)
            let normedGrouped = operation(name + ".normed_grouped", [centered, denominator], 890)
            let normed = reshapeRank4(name + ".ungroup", normedGrouped, shape: [1, channels, 0, 0])
            let gain = parameter(name + ".weight"), bias = parameter(name + ".bias")
            let scaled = operation(name + ".scaled", [normed, gain], 900)
            return operation(name + ".output", [scaled, bias], 880)
        }
        func reorganize(_ name: String, _ input: String, mode: Int, blockSize: Int) -> String {
            guard blockSize > 1 else { return input }
            var params = CoreMLWire()
            params.integer(1, mode) // 0 = SPACE_TO_DEPTH, 1 = DEPTH_TO_SPACE
            params.integer(2, blockSize)
            return operation(name, [input], 345, params)
        }
        func resBlock(_ name: String, _ input: String, timeEmbed: String, inC: Int, outC: Int) -> String {
            let norm1 = groupNorm(name + ".norm1", input, channels: inC)
            var h = silu(name + ".act1", norm1)
            h = conv(name + ".conv1", h, circularPad: true)
            let mod = conv(name + ".time", timeEmbed)
            var split = CoreMLWire(); split.integer(1, 1); split.integer(2, 2)
            let rawScale = name + ".raw_scale", shift = name + ".shift"
            layer(name + ".time_split", [mod], [rawScale, shift], 975, split)
            let scale = operation(name + ".scale", [oneScalar, rawScale], 880)
            let norm2 = groupNorm(name + ".norm2", h, channels: outC)
            let modulated = operation(name + ".modulated", [norm2, scale], 900)
            let shifted = operation(name + ".shifted", [modulated, shift], 880)
            h = conv(name + ".conv2", silu(name + ".act2", shifted), circularPad: true)
            let skip = (inC == outC) ? input : conv(name + ".skip", spec.usesVarianceScaling ? norm1 : input)
            let residual = operation(name + ".residual", [skip, h], 880)
            if let invSqrt2Scalar {
                return operation(name + ".res_scale", [residual, invSqrt2Scalar], 900)
            }
            return residual
        }
        func axialContext(_ name: String, _ input: String, channels: Int) -> String {
            let normed = groupNorm(name + ".norm", input, channels: channels)
            let rowAvg = mean(name + ".row_avg", normed, axes: [3])
            let rowFeat = conv(name + ".row", rowAvg, pad: .heightOnly)
            let colAvg = mean(name + ".col_avg", normed, axes: [2])
            let colFeat = conv(name + ".col", colAvg, pad: .widthOnly)
            let globalAvg = mean(name + ".global_avg", normed, axes: [2, 3])
            let globalFeat = conv(name + ".global", globalAvg)
            let rowCol = operation(name + ".row_col", [rowFeat, colFeat], 880)
            let combined = operation(name + ".combined", [rowCol, globalFeat], 880)
            let activated = silu(name + ".act", combined)
            let proj = conv(name + ".out", activated)
            return operation(name + ".output", [input, proj], 880)
        }
        func directionalStrip(_ name: String, _ input: String, channels: Int) -> String {
            let normed = groupNorm(name + ".norm", input, channels: channels)
            let horiz = conv(name + ".horiz.depthwise", normed, groups: channels, pad: .widthPad(3))
            let vert = conv(name + ".vert.depthwise", normed, groups: channels, pad: .heightPad(3))
            let stacked = concat(name + ".stack", [normed, horiz, vert], axis: 1)
            let mixed = conv(name + ".mix", stacked)
            var split = CoreMLWire(); split.integer(1, 1); split.integer(2, 2)
            let val = name + ".val", gate = name + ".gate"
            layer(name + ".mix_split", [mixed], [val, gate], 975, split)
            let gated = operation(name + ".gated", [val, silu(name + ".gate_act", gate)], 900)
            let proj = conv(name + ".out", gated)
            return operation(name + ".output", [input, proj], 880)
        }
        func toroidalRoPECosSin(_ name: String, refInput: String, axis: Int, pairCount: Int,
                                expandAxes: [Int], freqShape: [Int]) -> (cos: String, sin: String) {
            layer(name + ".shape", [refInput], [name + ".shape"], 1065, CoreMLWire(), inputRanks: [4], outputRank: 1)
            let dim1d = sliceStatic1D(name + ".dim1d", name + ".shape", start: axis, end: axis + 1)
            var rangeParams = CoreMLWire(); rangeParams.float(2, 0.0); rangeParams.float(3, 1.0)
            layer(name + ".pos1d", [dim1d], [name + ".pos1d"], 640, rangeParams, inputRanks: [1], outputRank: 1)
            let pos4d = expandDimsToRank4(name + ".pos4d", name + ".pos1d", axes: expandAxes)
            let dim4d = expandDimsToRank4(name + ".dim4d", dim1d, axes: [0, 1, 2])
            let frac = operation(name + ".frac", [pos4d, dim4d], 890)
            let harmonics = constant(name + ".harmonics",
                                     NativeFlowNetwork.toroidalRoPEAngles(pairCount: pairCount), shape: freqShape)
            let angles = operation(name + ".angles", [frac, harmonics], 900)
            let cosVal = operation(name + ".cos", [angles], 715)
            let sinVal = operation(name + ".sin", [angles], 710)
            return (cosVal, sinVal)
        }
        func applyRoPEPair(_ name: String, x0: String, x1: String, cos: String, sin: String) -> (String, String) {
            let x0Cos = operation(name + ".x0_cos", [x0, cos], 900)
            let x1Sin = operation(name + ".x1_sin", [x1, sin], 900)
            let x0Sin = operation(name + ".x0_sin", [x0, sin], 900)
            let x1Cos = operation(name + ".x1_cos", [x1, cos], 900)
            let rot0 = operation(name + ".rot0", [x0Cos, x1Sin], 905)
            let rot1 = operation(name + ".rot1", [x0Sin, x1Cos], 880)
            return (rot0, rot1)
        }
        func apply1DToroidalRoPE(_ name: String, _ input: String, cos: String, sin: String) -> String {
            var split = CoreMLWire(); split.integer(1, 2); split.integer(2, 2)
            let x0 = name + ".x0", x1 = name + ".x1"
            layer(name + ".split", [input], [x0, x1], 975, split)
            let (rot0, rot1) = applyRoPEPair(name, x0: x0, x1: x1, cos: cos, sin: sin)
            return concat(name + ".concat", [rot0, rot1], axis: 2)
        }
        func axialAttention(_ name: String, _ input: String, channels: Int) -> String {
            let heads = spec.attentionHeads
            let headDim = channels / heads
            let pairCount = headDim / 2
            var qTk = CoreMLWire(); qTk.integer(1, 1); qTk.integer(2, 0)
            var vAttnT = CoreMLWire(); vAttnT.integer(1, 0); vAttnT.integer(2, 1)
            var sm = CoreMLWire(); sm.integer(1, -1)

            func attendLastAxis(_ attnName: String, _ x: String) -> String {
                let qkv = conv(attnName + ".qkv", groupNorm(attnName + ".norm", x, channels: channels))
                var qkvSplit = CoreMLWire(); qkvSplit.integer(1, 1); qkvSplit.integer(2, 3)
                let qFlat = attnName + ".q_flat", kFlat = attnName + ".k_flat", vFlat = attnName + ".v_flat"
                layer(attnName + ".qkv_split", [qkv], [qFlat, kFlat, vFlat], 975, qkvSplit)
                func toTokens(_ tag: String, _ t: String) -> String {
                    let r = reshapeRank4(attnName + "." + tag + "_grid", t, shape: [heads, headDim, 0, 0])
                    return transpose(attnName + "." + tag + "_tokens", r, axes: [0, 2, 1, 3])
                }
                let rope = toroidalRoPECosSin(attnName + ".rope", refInput: x, axis: 3, pairCount: pairCount,
                                              expandAxes: [0, 1, 2], freqShape: [1, 1, pairCount, 1])
                let q = apply1DToroidalRoPE(attnName + ".q_rope", toTokens("q", qFlat), cos: rope.cos, sin: rope.sin)
                let k = apply1DToroidalRoPE(attnName + ".k_rope", toTokens("k", kFlat), cos: rope.cos, sin: rope.sin)
                let v = toTokens("v", vFlat)
                let rawScores = operation(attnName + ".scores", [q, k], 1045, qTk)
                let attnScale = constant(attnName + ".attn_scale", [1.0 / sqrt(Float(headDim))], shape: [1, 1, 1, 1])
                let scaledScores = operation(attnName + ".scaled_scores", [rawScores, attnScale], 900)
                let attn = operation(attnName + ".softmax", [scaledScores], 950, sm)
                let attended = operation(attnName + ".attended", [v, attn], 1045, vAttnT)
                let untransposed = transpose(attnName + ".untranspose", attended, axes: [0, 2, 1, 3])
                let restored = reshapeRank4(attnName + ".restored", untransposed, shape: [1, channels, 0, 0])
                return conv(attnName + ".proj", restored)
            }

            let rowDelta = attendLastAxis(name + ".row_attn", input)
            let afterRow = operation(name + ".row_attn.output", [input, rowDelta], 880)
            let afterRowT = transpose(name + ".col_attn.transpose_in", afterRow, axes: [0, 1, 3, 2])
            let colDeltaT = attendLastAxis(name + ".col_attn", afterRowT)
            let colDelta = transpose(name + ".col_attn.transpose_out", colDeltaT, axes: [0, 1, 3, 2])
            return operation(name + ".col_attn.output", [afterRow, colDelta], 880)
        }
        func selfAttention(_ name: String, _ input: String, channels: Int) -> String {
            let heads = spec.attentionHeads
            let headDim = channels / heads
            let h = groupNorm(name + ".norm", input, channels: channels)
            let qkv = conv(name + ".qkv", h)
            var split = CoreMLWire(); split.integer(1, 1); split.integer(2, 3)
            let qFlat = name + ".q_flat", kFlat = name + ".k_flat", vFlat = name + ".v_flat"
            layer(name + ".qkv_split", [qkv], [qFlat, kFlat, vFlat], 975, split)
            let qSource: String
            let kSource: String
            if spec.usesBottleneck2DRoPE {
                let quarterDim = headDim / 4
                let ropeY = toroidalRoPECosSin(name + ".rope_y", refInput: input, axis: 2, pairCount: quarterDim,
                                               expandAxes: [0, 1, 3], freqShape: [1, quarterDim, 1, 1])
                let ropeX = toroidalRoPECosSin(name + ".rope_x", refInput: input, axis: 3, pairCount: quarterDim,
                                               expandAxes: [0, 1, 2], freqShape: [1, quarterDim, 1, 1])
                func rotate2D(_ tag: String, _ t: String) -> String {
                    let grid = reshapeRank4(name + "." + tag + "_grid", t, shape: [heads, headDim, 0, 0])
                    var qSplit = CoreMLWire(); qSplit.integer(1, 1); qSplit.integer(2, 4)
                    let y0 = name + "." + tag + "_y0", y1 = name + "." + tag + "_y1"
                    let x0 = name + "." + tag + "_x0", x1 = name + "." + tag + "_x1"
                    layer(name + "." + tag + "_qsplit", [grid], [y0, y1, x0, x1], 975, qSplit)
                    let (ry0, ry1) = applyRoPEPair(name + "." + tag + "_ry", x0: y0, x1: y1, cos: ropeY.cos, sin: ropeY.sin)
                    let (rx0, rx1) = applyRoPEPair(name + "." + tag + "_rx", x0: x0, x1: x1, cos: ropeX.cos, sin: ropeX.sin)
                    return concat(name + "." + tag + "_rot2d", [ry0, ry1, rx0, rx1], axis: 1)
                }
                qSource = rotate2D("q", qFlat)
                kSource = rotate2D("k", kFlat)
            } else {
                qSource = qFlat
                kSource = kFlat
            }
            let q = reshapeRank4(name + ".q", qSource, shape: [1, heads, headDim, -1])
            let k = reshapeRank4(name + ".k", kSource, shape: [1, heads, headDim, -1])
            let v = reshapeRank4(name + ".v", vFlat, shape: [1, heads, headDim, -1])
            var qTk = CoreMLWire(); qTk.integer(1, 1); qTk.integer(2, 0)
            let rawScores = operation(name + ".scores", [q, k], 1045, qTk)
            let attnScale = constant(name + ".attn_scale", [1.0 / sqrt(Float(headDim))], shape: [1, 1, 1, 1])
            let scaledScores = operation(name + ".scaled_scores", [rawScores, attnScale], 900)
            var sm = CoreMLWire(); sm.integer(1, -1)
            let attn = operation(name + ".softmax", [scaledScores], 950, sm)
            var vAttnT = CoreMLWire(); vAttnT.integer(1, 0); vAttnT.integer(2, 1)
            let attended = operation(name + ".attended", [v, attn], 1045, vAttnT)
            let restored = operation(name + ".restored", [attended, input], 1135)
            let proj = conv(name + ".proj", restored)
            return operation(name + ".output", [input, proj], 880)
        }

        let inputName = architecture.product.inputName
        let spatialChannels = spec.spatialInputChannels
        let spatial = sliceStatic("input.spatial", inputName,
                                  beginIds: [0, 0, 0, 0], beginMasks: [1, 0, 1, 1],
                                  endIds: [0, spatialChannels, 0, 0], endMasks: [1, 0, 1, 1])
        let timePlane = sliceStatic("input.time", inputName,
                                    beginIds: [0, spatialChannels, 0, 0], beginMasks: [1, 0, 1, 1],
                                    endIds: [0, spatialChannels + 1, 0, 0], endMasks: [1, 0, 1, 1])
        let tScalar = mean("time.scalar", timePlane, axes: [2, 3])
        let angles = operation("time.angles", [tScalar, timeFreqs], 900)
        let sinVal = operation("time.sin", [angles], 710)
        let cosVal = operation("time.cos", [angles], 715)
        let sinCos = concat("time.sincos", [sinVal, cosVal], axis: 1)
        let timeEmbed = silu("time.fc2.act", conv("time.fc2", silu("time.fc1.act", conv("time.fc1", sinCos))))

        struct CoreMLEDMState {
            let residual: String
            let condData: String?
            let oneMinusT: String
            let sigmaScalar: String
            let sigmaSqScalar: String
            let denomSq: String
            let denom: String
        }
        let edmState: CoreMLEDMState?
        let unetSpatialInput: String
        if spec.usesEDMPreconditioning {
            let noisyData: String
            let condData: String?
            if spec.conditioningChannels > 0 {
                noisyData = sliceStatic("edm.noisy_data", spatial,
                                        beginIds: [0, 0, 0, 0], beginMasks: [1, 0, 1, 1],
                                        endIds: [0, spec.dataChannels, 0, 0], endMasks: [1, 0, 1, 1])
                condData = sliceStatic("edm.cond_data", spatial,
                                       beginIds: [0, spec.dataChannels, 0, 0], beginMasks: [1, 0, 1, 1],
                                       endIds: [0, spec.spatialInputChannels, 0, 0], endMasks: [1, 0, 1, 1])
            } else {
                noisyData = spatial
                condData = nil
            }
            let residualState: String = if spec.usesConditioningResidual, let condData {
                operation("edm.residual_state", [noisyData, operation("edm.t_cond", [tScalar, condData], 900)], 905)
            } else {
                noisyData
            }
            let sigmaScalar = constant("edm.sigma", [spec.edmSigmaData], shape: [1, 1, 1, 1])
            let sigmaSqScalar = constant("edm.sigma_sq", [spec.edmSigmaData * spec.edmSigmaData], shape: [1, 1, 1, 1])
            let oneMinusT = operation("edm.one_minus_t", [oneScalar, tScalar], 905)
            let oneMinusTSq = operation("edm.one_minus_t_sq", [oneMinusT, oneMinusT], 900)
            let tSq = operation("edm.t_sq", [tScalar, tScalar], 900)
            let tSqSigmaSq = operation("edm.t_sq_sigma_sq", [tSq, sigmaSqScalar], 900)
            let denomSq = operation("edm.denom_sq", [oneMinusTSq, tSqSigmaSq], 880)
            var squareRoot = CoreMLWire(); squareRoot.integer(1, 0)
            let denom = operation("edm.denom", [denomSq], 220, squareRoot)
            let scaledNoisy = operation("edm.x_in", [residualState, denom], 890)
            unetSpatialInput = condData.map { concat("edm.spatial_in", [scaledNoisy, $0], axis: 1) } ?? scaledNoisy
            edmState = CoreMLEDMState(residual: residualState, condData: condData, oneMinusT: oneMinusT,
                                      sigmaScalar: sigmaScalar, sigmaSqScalar: sigmaSqScalar,
                                      denomSq: denomSq, denom: denom)
        } else {
            unetSpatialInput = spatial
            edmState = nil
        }

        let patched = reorganize("stem.s2d", unetSpatialInput, mode: 0, blockSize: spec.patchSize)
        var h = conv("input", patched, circularPad: true)
        var currentC = architecture.width
        var skips: [String] = []
        let levelCount = spec.channelMultipliers.count

        for level in 0..<levelCount {
            let outC = architecture.width * spec.channelMultipliers[level]
            h = resBlock("encoder.\(level)", h, timeEmbed: timeEmbed, inC: currentC, outC: outC)
            if spec.hasAxialContext(atLevel: level) {
                h = axialContext("encoder.\(level).axial", h, channels: outC)
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                h = directionalStrip("encoder.\(level).strip", h, channels: outC)
            }
            if spec.hasAxialAttention(atLevel: level) {
                h = axialAttention("encoder.\(level)", h, channels: outC)
            }
            currentC = outC
            skips.append(h)
            if level < levelCount - 1 {
                h = conv("down.\(level)", h, stride: 2, pad: spec.usesAntiAliasedDownsample ? .top1Left1 : CircularPadMode.none)
            }
        }

        h = resBlock("middle.0", h, timeEmbed: timeEmbed, inC: currentC, outC: currentC)
        if spec.hasBottleneckAxialContext {
            h = axialContext("middle.0.axial", h, channels: currentC)
        }
        if spec.useBottleneckAttention {
            h = selfAttention("middle.attn", h, channels: currentC)
        } else if spec.usesBottleneckAxialAttention {
            h = axialAttention("middle", h, channels: currentC)
        }
        h = resBlock("middle.1", h, timeEmbed: timeEmbed, inC: currentC, outC: currentC)
        if spec.hasBottleneckAxialContext {
            h = axialContext("middle.1.axial", h, channels: currentC)
        }

        for level in (0..<levelCount).reversed() {
            let levelC = architecture.width * spec.channelMultipliers[level]
            if level < levelCount - 1 {
                var upsample = CoreMLWire(); upsample.integers(1, [2, 2]); upsample.integer(5, 0)
                let up = operation("up.\(level).nearest", [h], 210, upsample)
                h = conv("up.\(level)", up, circularPad: true)
            }
            let skipInput = invSqrt2Scalar.map { operation("decoder.\(level).skip_scale", [skips[level], $0], 900) } ?? skips[level]
            h = concat("decoder.\(level).concat", [h, skipInput], axis: 1)
            h = resBlock("decoder.\(level)", h, timeEmbed: timeEmbed, inC: 2 * levelC, outC: levelC)
            if spec.hasAxialContext(atLevel: level) {
                h = axialContext("decoder.\(level).axial", h, channels: levelC)
            }
            if spec.hasDirectionalStrip(atLevel: level) {
                h = directionalStrip("decoder.\(level).strip", h, channels: levelC)
            }
            if spec.hasAxialAttention(atLevel: level) {
                h = axialAttention("decoder.\(level)", h, channels: levelC)
            }
        }

        h = silu("output.act", groupNorm("output.norm", h, channels: architecture.width))
        h = conv("output", h, circularPad: true)
        h = reorganize("output.d2s", h, mode: 1, blockSize: spec.patchSize)
        if let edmState {
            let tSigmaSq = operation("edm.t_sigma_sq", [tScalar, edmState.sigmaSqScalar], 900)
            let cSkipNum = operation("edm.c_skip_num", [tSigmaSq, edmState.oneMinusT], 905)
            let cSkipR = operation("edm.c_skip_r", [cSkipNum, edmState.denomSq], 890)
            let skipTerm = operation("edm.skip_term", [cSkipR, edmState.residual], 900)
            let cOut = operation("edm.c_out", [edmState.sigmaScalar, edmState.denom], 890)
            let outTerm = operation("edm.out_term", [cOut, h], 900)
            h = operation("edm.velocity", [skipTerm, outTerm], 880)
            if spec.usesConditioningResidual, let condData = edmState.condData {
                h = operation("edm.velocity_cond_residual", [condData, h], 880)
            }
        } else if spec.usesXPrediction {
            let noisyData: String
            if spec.conditioningChannels > 0 {
                noisyData = sliceStatic("output.noisy_data", spatial,
                                        beginIds: [0, 0, 0, 0], beginMasks: [1, 0, 1, 1],
                                        endIds: [0, spec.dataChannels, 0, 0], endMasks: [1, 0, 1, 1])
                if spec.usesConditioningResidual {
                    let condData = sliceStatic("output.cond_data", spatial,
                                               beginIds: [0, spec.dataChannels, 0, 0], beginMasks: [1, 0, 1, 1],
                                               endIds: [0, spec.spatialInputChannels, 0, 0], endMasks: [1, 0, 1, 1])
                    h = operation("output.x1_cond_residual", [h, condData], 880)
                }
            } else {
                noisyData = spatial
            }
            let oneMinusT = operation("output.one_minus_t", [oneScalar, tScalar], 905)
            var clamp = CoreMLWire()
            clamp.float(1, spec.velocityDenomMin)
            clamp.float(2, Float.greatestFiniteMagnitude)
            let denom = operation("output.velocity_denom", [oneMinusT], 660, clamp)
            let diff = operation("output.x1_minus_xt", [h, noisyData], 905)
            h = operation("output.velocity", [diff, denom], 890)
        }
        var outputShape = CoreMLWire(); outputShape.integers(1, [1, architecture.outputChannels, 0, 0])
        layer("output_nchw", [h], [architecture.outputName], 1150, outputShape)

        var description = CoreMLWire()
        description.message(1, feature(name: inputName, channels: architecture.product.inputChannels,
                                       size: imageSize, flexible: true, minSize: spec.minimumGridSize))
        description.message(10, feature(name: architecture.outputName, channels: architecture.outputChannels,
                                        size: imageSize, flexible: true, minSize: spec.minimumGridSize))
        var metadata = CoreMLWire(); metadata.string(1, "Texture Loom model trained natively in Loom Factory")
        let attributes = [
            "loom.schema": "loom-factory-model-v1",
            "loom.architecture": architecture.identifier,
            "loom.product": architecture.mapKind
        ]
        for (key, value) in attributes {
            var pair = CoreMLWire(); pair.string(1, key); pair.string(2, value); metadata.message(100, pair)
        }
        description.message(100, metadata)
        var model = CoreMLWire(); model.integer(1, 7); model.message(2, description); model.message(500, network)
        return model.data
    }

    private static func feature(name: String, channels: Int, size: Int, flexible: Bool, minSize: Int = 32) -> CoreMLWire {
        var array = CoreMLWire()
        array.integers(1, [1, channels, size, size])
        array.integer(2, 65568) // FLOAT32
        if flexible {
            var ranges = CoreMLWire()
            for limits in [(1, 1), (channels, channels), (minSize, 8192), (minSize, 8192)] {
                var range = CoreMLWire(); range.integer(1, limits.0); range.integer(2, limits.1)
                ranges.message(1, range)
            }
            array.message(31, ranges)
        }
        var type = CoreMLWire(); type.message(5, array)
        var feature = CoreMLWire(); feature.string(1, name); feature.message(3, type)
        return feature
    }
}

/// Minimal protobuf writer for the exported public messages. Numeric arrays
/// use packed encoding and learned float bit patterns are preserved exactly.
struct CoreMLWire {
    var data = Data()
    mutating func varint(_ value: UInt64) {
        var remainder = value
        while remainder >= 0x80 {
            data.append(UInt8(remainder & 0x7f) | 0x80)
            remainder >>= 7
        }
        data.append(UInt8(remainder))
    }
    mutating func integer(_ field: Int, _ value: Int) {
        varint(UInt64(field << 3)); varint(UInt64(bitPattern: Int64(value)))
    }
    mutating func bytes(_ field: Int, _ value: Data) {
        varint(UInt64(field << 3 | 2)); varint(UInt64(value.count)); data.append(value)
    }
    mutating func message(_ field: Int, _ value: CoreMLWire) { bytes(field, value.data) }
    mutating func string(_ field: Int, _ value: String) { bytes(field, Data(value.utf8)) }
    mutating func float(_ field: Int, _ value: Float) {
        varint(UInt64(field << 3 | 5))
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }
    mutating func floats(_ field: Int, _ values: [Float]) {
        let packed = values.withUnsafeBytes { Data($0) }
        bytes(field, packed)
    }
    mutating func integers(_ field: Int, _ values: [Int]) {
        var packed = CoreMLWire()
        for value in values { packed.varint(UInt64(bitPattern: Int64(value))) }
        bytes(field, packed.data)
    }
}
