import Foundation

extension NativeClassifier {
    /// Variable native NCHW input. Preserve every feature grid until the
    /// final per-channel texture statistics are collected.
    public func export(weights: [String: NativeTensor], to url: URL) throws {
        guard weights.mapValues(\.shape) == shapes else {
            throw NativeIOError.invalid("The classifier weights have incompatible shapes.")
        }
        for (key, tensor) in weights { try NativeWeights.validate(tensor, name: key) }

        var network = CoreMLWire()
        network.integer(5, 1)
        network.integer(6, 1)
        func layer(_ name: String, _ sources: [String], _ field: Int, _ params: CoreMLWire) {
            var node = CoreMLWire()
            node.string(1, name)
            for source in sources { node.string(2, source) }
            node.string(3, name)
            var rank = CoreMLWire()
            rank.integer(1, 4)
            for _ in sources { node.message(4, rank) }
            node.message(5, rank)
            node.message(field, params)
            network.message(1, node)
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
        func convolution(_ name: String, _ input: String, dilation: Int) {
            let tensor = weights[name + ".weight"]!
            let kernel = tensor.values
            let bias = weights[name + ".bias"]!.values
            let size = tensor.shape[2]
            var params = CoreMLWire()
            params.integer(1, tensor.shape[0])
            params.integer(2, tensor.shape[1])
            params.integer(10, 1)
            params.integers(20, [size, size])
            params.integers(30, [1, 1])
            params.integers(40, [dilation, dilation])
            var edge = CoreMLWire()
            edge.integer(1, size / 2 * dilation)
            edge.integer(2, size / 2 * dilation)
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
        let features = operation("features", pooled, 320)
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
