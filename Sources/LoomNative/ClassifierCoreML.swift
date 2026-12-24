import Foundation

extension NativeClassifier {
    /// The trainer and the published classifier use the same feature graph.
    public func exportStatistics(to url: URL) throws {
        guard network.usesFixedFeatures else { throw NativeIOError.invalid("Choose a V3 or V4 classifier.") }
        try writeGraph(weights: [:], featuresOnly: true, to: url)
    }

    public func export(weights: [String: NativeTensor], to url: URL) throws {
        guard weights.mapValues(\.shape) == shapes else {
            throw NativeIOError.invalid("The classifier weights have incompatible shapes.")
        }
        for (key, tensor) in weights { try NativeWeights.validate(tensor, name: key) }
        try writeGraph(weights: weights, featuresOnly: false, to: url)
    }

    private func writeGraph(weights: [String: NativeTensor], featuresOnly: Bool, to url: URL) throws {
        var network = CoreMLWire()
        network.integer(5, 1)
        network.integer(6, 1)
        func layer(_ name: String, _ sources: [String], _ field: Int, _ params: CoreMLWire) {
            network.classifierLayer(name, sources, [name], field, params)
        }
        func operation(_ name: String, _ sources: [String], _ field: Int, _ params: CoreMLWire = CoreMLWire()) -> String {
            layer(name, sources, field, params)
            return name
        }
        func constant(_ name: String, _ values: [Float], shape: [Int]) -> String {
            var params = CoreMLWire()
            params.integers(1, shape)
            var data = CoreMLWire()
            data.floats(1, values)
            params.message(2, data)
            return operation(name, [], 1070, params)
        }
        func mean(_ name: String, _ input: String, axes: [Int]) -> String {
            var pool = CoreMLWire()
            pool.integers(1, axes)
            pool.integer(2, 1)
            return operation(name, [input], 1280, pool)
        }
        func convolution(_ name: String, _ input: String, dilation: Int = 1, fixed: NativeTensor? = nil, stride: Int = 1) {
            let tensor = fixed ?? weights[name + ".weight"]!
            let kernel = tensor.values
            let bias = fixed == nil ? weights[name + ".bias"]!.values : [Float](repeating: 0, count: tensor.shape[0])
            let size = tensor.shape[2]
            var params = CoreMLWire()
            params.integer(1, tensor.shape[0])
            params.integer(2, tensor.shape[1])
            params.integer(10, 1)
            params.integers(20, [size, size])
            params.integers(30, [stride, stride])
            params.integers(40, [dilation, dilation])
            var edge = CoreMLWire()
            let pad = fixed == nil ? size / 2 * dilation : 0
            edge.integer(1, pad)
            edge.integer(2, pad)
            var borders = CoreMLWire()
            borders.message(10, edge)
            borders.message(10, edge)
            var padding = CoreMLWire()
            padding.message(1, borders)
            params.message(50, padding)
            params.integer(70, 1)
            var values = CoreMLWire()
            values.floats(1, kernel)
            var offset = CoreMLWire()
            offset.floats(1, bias)
            params.message(90, values)
            params.message(91, offset)
            layer(name, [input], 100, params)
        }

        func localFeatures() -> String {
            var linear = CoreMLWire()
            linear.float(1, 2)
            linear.float(2, -1)
            var scaling = CoreMLWire()
            scaling.message(5, linear)
            var source = "centered"
            layer(source, ["native_rgb"], 130, scaling)
            let rgbMean = mean("rgb.mean", source, axes: [2, 3])
            let rgbSqPixels = operation("rgb.sq_pixels", [source, source], 900)
            let rgbSq = mean("rgb.sq", rgbSqPixels, axes: [2, 3])
            var pooled = [rgbMean, rgbSq]
            if self.network == .textureStatistics {
                convolution("luma", source, fixed: NativeTensor(shape: [1, 3, 1, 1], values: [0.299, 0.587, 0.114]))
                source = "luma"
                // Haar detail bands and the two diagonal differences. A second
                // moment and soft edge occupancy distinguish isolated seams from
                // dense grain even when their mean contrast is identical.
                let filters = NativeTensor(shape: [5, 1, 2, 2], values: [
                    -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, -1, 1, -2, 0, 0, 2, 0, -2, 2, 0
                ].map { Float($0) * 0.25 })
                for i in 0..<Self.scales {
                    let name = "detail\(i)"
                    convolution(name, source, fixed: filters, stride: 2)
                    var abs = CoreMLWire()
                    abs.integer(1, 6)
                    let magnitudes = operation(name + ".abs", [name], 220, abs)
                    let energy = operation(name + ".square", [name, name], 900)
                    var scale = CoreMLWire(), activation = CoreMLWire(), bounded = CoreMLWire()
                    scale.float(1, 16)
                    activation.message(5, scale)
                    bounded.message(30, CoreMLWire())
                    let strong = operation(name + ".strong", [magnitudes], 130, activation)
                    let occupancy = operation(name + ".occupancy", [strong], 130, bounded)
                    for band in [magnitudes, energy, occupancy] {
                        pooled.append(mean(band + ".mean", band, axes: [2, 3]))
                    }
                    if i + 1 < Self.scales {
                        var pool = CoreMLWire()
                        pool.integer(1, 1)
                        pool.integers(10, [2, 2])
                        pool.integers(20, [2, 2])
                        pool.message(31, CoreMLWire()) // SAME, including odd edge pixels
                        pool.integer(50, 1)
                        source = operation("average\(i)", [source], 120, pool)
                    }
                }
            } else {
                for (i, d) in Self.dilations.enumerated() {
                    let name = "stage\(i)"
                    convolution(name, source, dilation: d)
                    var tanhActivation = CoreMLWire()
                    tanhActivation.message(30, CoreMLWire())
                    let activated = name + ".activated"
                    layer(activated, [name], 130, tanhActivation)
                    source = activated
                    pooled.append(mean(name + ".mean", activated, axes: [2, 3]))
                    var absParams = CoreMLWire()
                    absParams.integer(1, 6)
                    let absPixels = operation(name + ".abs", [activated], 220, absParams)
                    pooled.append(mean(name + ".abs_mean", absPixels, axes: [2, 3]))
                }
            }
            return operation("features", pooled, 320)
        }
        var features: String
        if let patchEncoder {
            network.data.append(patchEncoder.layers)
            features = "features"
        } else {
            features = localFeatures()
        }
        if featuresOnly {
            var array = CoreMLWire(), description = CoreMLWire(), model = CoreMLWire()
            array.integers(1, [1, featureCount, 1, 1])
            array.integer(2, 65568)
            description.message(1, inputImage)
            description.message(10, feature(features, 5, array))
            model.integer(1, 8)
            model.message(2, description)
            model.message(500, network)
            try model.data.write(to: url, options: .atomic)
            return
        }
        if self.network.usesFixedFeatures {
            let shape = [1, featureCount, 1, 1]
            let center = constant("offset", weights["center"]!.values.map { -$0 }, shape: shape)
            let scale = constant("scale", weights["scale"]!.values, shape: shape)
            let shifted = operation("shifted", [features, center], 880)
            let scaled = operation("scaled", [shifted, scale], 900)
            var tanh = CoreMLWire()
            tanh.message(30, CoreMLWire())
            features = operation("normalized", [scaled], 130, tanh)
        }
        convolution("head", features, dilation: 1)
        layer("predictions", ["head"], 175, CoreMLWire())
        var classes = CoreMLWire()
        for label in labels { classes.string(1, label) }
        network.message(100, classes)
        network.string(200, "predictions")

        var classifier = CoreMLWire()
        classifier.integer(1, 8)
        classifier.message(2, description())
        classifier.message(403, network)
        try classifier.data.write(to: url, options: .atomic)
    }

    private func description() -> CoreMLWire {
        var dictionary = CoreMLWire()
        dictionary.message(2, CoreMLWire())
        var description = CoreMLWire()
        description.message(1, inputImage)
        description.message(10, feature("category", 3, CoreMLWire()))
        description.message(10, feature("probabilities", 6, dictionary))
        description.string(11, "category")
        description.string(12, "probabilities")
        if let patchEncoder {
            var metadata = CoreMLWire()
            metadata.string(1, "Loom V4. Adapted from Meta DINOv2 Small (facebook/dinov2-small). Converted to Core ML with full-field patch pooling and a Loom-trained material readout.")
            metadata.string(4, patchEncoder.license)
            description.message(100, metadata)
        }
        return description
    }

    private func feature(_ name: String, _ field: Int, _ value: CoreMLWire) -> CoreMLWire {
        var type = CoreMLWire()
        type.message(field, value)
        var feature = CoreMLWire()
        feature.string(1, name)
        feature.message(3, type)
        return feature
    }

    private var inputImage: CoreMLWire {
        var array = CoreMLWire()
        array.integers(1, [1, 3, size, size])
        array.integer(2, 65568)
        var ranges = CoreMLWire()
        for (minimum, maximum) in [(1, 1), (3, 3), (size, 8192), (size, 8192)] {
            var range = CoreMLWire()
            range.integer(1, minimum)
            range.integer(2, maximum)
            ranges.message(1, range)
        }
        array.message(31, ranges)
        return feature("native_rgb", 5, array)
    }
}

extension CoreMLWire {
    mutating func classifierLayer(_ name: String, _ inputs: [String], _ outputs: [String],
                                  _ field: Int, _ params: CoreMLWire) {
        var node = CoreMLWire(), rank = CoreMLWire()
        rank.integer(1, 4)
        node.string(1, name)
        for input in inputs { node.string(2, input); node.message(4, rank) }
        for output in outputs { node.string(3, output); node.message(5, rank) }
        node.message(field, params)
        message(1, node)
    }
}
