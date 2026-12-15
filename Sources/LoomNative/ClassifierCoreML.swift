import Foundation

extension NativeClassifier {
    /// NeuralNetworkClassifier with fixed RGB input and a string-keyed
    /// probability dictionary. Fold the frozen batch statistics into each
    /// convolution so inference has no dependency on other examples.
    public func export(weights: [String: NativeTensor], to url: URL) throws {
        guard weights.mapValues(\.shape) == shapes else {
            throw NativeIOError.invalid("The classifier weights have incompatible shapes.")
        }
        for (key, tensor) in weights { try NativeWeights.validate(tensor, name: key) }

        var network = CoreMLWire()
        func layer(_ name: String, _ sources: [String], _ field: Int, _ params: CoreMLWire) {
            var node = CoreMLWire()
            node.string(1, name)
            for source in sources { node.string(2, source) }
            node.string(3, name)
            node.message(field, params)
            network.message(1, node)
        }
        func convolution(_ name: String, _ input: String, stride: Int) throws {
            let tensor = weights[name + ".weight"]!
            var kernel = tensor.values
            var bias = weights[name + ".bias"]!.values
            let size = tensor.shape[2]
            let row = kernel.count / bias.count
            if let mean = weights[name + ".mean"], let variance = weights[name + ".variance"] {
                for i in bias.indices {
                    guard variance.values[i] >= 0 else { throw NativeIOError.invalid("Invalid classifier variance.") }
                    let scale = 1 / sqrt(variance.values[i] + Float(Self.epsilon))
                    for j in i * row..<(i + 1) * row { kernel[j] *= scale }
                    bias[i] -= mean.values[i] * scale
                }
            }
            var params = CoreMLWire()
            params.integer(1, tensor.shape[0])
            params.integer(2, tensor.shape[1])
            params.integer(10, 1)
            params.integers(20, [size, size])
            params.integers(30, [stride, stride])
            params.integers(40, [1, 1])
            var edge = CoreMLWire()
            edge.integer(1, size / 2)
            edge.integer(2, size / 2)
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

        var scaler = CoreMLWire()
        scaler.float(10, 2 / 255)
        for field in [20, 21, 22] { scaler.float(field, -1) }
        var preprocessing = CoreMLWire()
        preprocessing.string(1, "image")
        preprocessing.message(10, scaler)
        network.message(2, preprocessing)
        var source = "image"
        var features = [String]()
        for i in channels.indices {
            let name = "stage\(i)"
            try convolution(name, source, stride: 2)
            var slope = CoreMLWire()
            slope.float(1, 0.1)
            var activation = CoreMLWire()
            activation.message(15, slope)
            source = name + ".activated"
            layer(source, [name], 130, activation)
            var pool = CoreMLWire()
            pool.integer(1, 1) // global average
            pool.message(30, CoreMLWire())
            pool.integer(60, 1)
            features.append(name + ".pooled")
            layer(name + ".pooled", [source], 120, pool)
        }
        layer("features", features, 320, CoreMLWire())
        try convolution("head", "features", stride: 1)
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
        var image = CoreMLWire()
        image.integer(1, size)
        image.integer(2, size)
        image.integer(3, 20) // RGB
        return feature("image", 4, image)
    }
}
