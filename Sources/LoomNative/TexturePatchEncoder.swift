import Foundation

/// Frozen DINOv2 ViT-S/14 weights from Meta (Apache 2.0). The exported Core ML
/// model embeds this entire graph. Only training needs the original checkpoint.
public struct TexturePatchEncoder: Sendable {
    public static let revision = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
    public static let sha256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
    public static let grid = 24
    public static let channels = 384
    public static let featureCount = 3 * channels
    let layers: Data
    let license: String

    public init(checkpoint: URL, checkCancellation: () throws -> Void = {}) throws {
        try checkCancellation()
        guard try NativeFileHash.sha256(checkpoint, checkCancellation: checkCancellation) == Self.sha256 else {
            throw NativeIOError.invalid("The DINOv2 Small weights do not match the V4 encoder checksum.")
        }
        guard let licenseFile = Bundle.main.url(forResource: "DINOv2_LICENSE", withExtension: nil, subdirectory: "ModelLicenses")
                ?? Bundle.module.url(forResource: "DINOv2_LICENSE", withExtension: nil) else {
            throw NativeIOError.invalid("The DINOv2 license is missing from Loom Factory.")
        }
        license = try String(contentsOf: licenseFile, encoding: .utf8)
        let weights = try NativeWeights.read(from: checkpoint)
        let grid = Self.grid, channels = Self.channels, tokens = grid * grid + 1
        var network = CoreMLWire()

        func tensor(_ key: String, _ shape: [Int]) throws -> [Float] {
            guard let value = weights[key], value.shape == shape else {
                throw NativeIOError.invalid("Incompatible DINOv2 tensor \(key).")
            }
            return value.values
        }
        func params(_ values: [Float]) -> CoreMLWire {
            var p = CoreMLWire()
            p.floats(1, values)
            return p
        }
        @discardableResult
        func op(_ name: String, _ inputs: [String], _ type: Int, _ p: CoreMLWire = CoreMLWire()) -> String {
            network.classifierLayer(name, inputs, [name], type, p)
            return name
        }
        func constant(_ name: String, _ values: [Float], _ shape: [Int]) -> String {
            var p = CoreMLWire()
            p.integers(1, shape)
            p.message(2, params(values))
            return op(name, [], 1070, p)
        }
        func reshape(_ name: String, _ x: String, _ shape: [Int]) -> String {
            var p = CoreMLWire()
            p.integers(1, shape)
            return op(name, [x], 1140, p)
        }
        func transpose(_ name: String, _ x: String, _ axes: [Int]) -> String {
            var p = CoreMLWire()
            p.integers(1, axes)
            return op(name, [x], 985, p)
        }
        func concat(_ name: String, _ xs: [String], _ axis: Int) -> String {
            var p = CoreMLWire()
            p.integer(1, axis)
            return op(name, xs, 980, p)
        }
        func norm(_ key: String, _ x: String) throws -> String {
            var p = CoreMLWire()
            p.integers(1, [channels])
            p.float(2, 1e-6)
            p.message(3, params(try tensor(key + ".weight", [channels])))
            p.message(4, params(try tensor(key + ".bias", [channels])))
            return op(key, [x], 1350, p)
        }
        func linear(_ key: String, _ x: String, input: Int = 384, output: Int = 384) throws -> String {
            var p = CoreMLWire()
            p.integer(5, input)
            p.integer(6, output)
            p.integer(7, 1)
            // Core ML stores the [in, out] projection in column-major order.
            p.message(8, params(try tensor(key + ".weight", [output, input])))
            p.message(9, params(try tensor(key + ".bias", [output])))
            return op(key, [x], 1045, p)
        }
        func scaledResidual(_ key: String, _ x: String, _ update: String) throws -> String {
            let gamma = constant(key + ".gain", try tensor(key + ".lambda1", [channels]), [1, 1, 1, channels])
            return op(key, [x, op(key + ".scaled", [update, gamma], 900)], 880)
        }

        // Low-pass before forming a fixed grid from the entire image, including
        // both ends of a rectangular material. No center crop or object proposals.
        var pool = CoreMLWire()
        pool.integer(1, 1)
        pool.integers(10, [2, 2])
        pool.integers(20, [2, 2])
        pool.message(31, CoreMLWire())
        pool.integer(50, 1)
        let averaged = op("average", ["native_rgb"], 120, pool)
        var resize = CoreMLWire(), mode = CoreMLWire()
        mode.integer(1, 3)
        resize.integers(1, [grid * 14, grid * 14])
        resize.message(2, mode)
        let image = op("field", [averaged], 211, resize)
        let center = constant("rgb.center", [0.485, 0.456, 0.406], [1, 3, 1, 1])
        let scale = constant("rgb.scale", [0.229, 0.224, 0.225].map { 1 / $0 }, [1, 3, 1, 1])
        let rgb = op("rgb", [op("centered", [image, center], 905), scale], 900)
        var patch = CoreMLWire()
        patch.integer(1, channels)
        patch.integer(2, 3)
        patch.integer(10, 1)
        patch.integers(20, [14, 14])
        patch.integers(30, [14, 14])
        patch.integers(40, [1, 1])
        patch.message(50, CoreMLWire())
        patch.integer(70, 1)
        let projection = "embeddings.patch_embeddings.projection."
        patch.message(90, params(try tensor(projection + "weight", [channels, 3, 14, 14])))
        patch.message(91, params(try tensor(projection + "bias", [channels])))
        let patches = op("patches", [rgb], 100, patch)
        let field = transpose("tileOrder", patches, [0, 2, 3, 1])
        let sequence = reshape("patchSequence", field, [1, 1, tokens - 1, channels])
        let cls = constant("classToken", try tensor("embeddings.cls_token", [1, 1, channels]), [1, 1, 1, channels])
        let position = try tensor("embeddings.position_embeddings", [1, 1370, channels])
        let gridPosition = constant("position", Self.positions(position), [1, 1, tokens, channels])
        var x = op("inputTokens", [concat("sequence", [cls, sequence], 2), gridPosition], 880)

        for i in 0..<12 {
            try checkCancellation()
            let prefix = "encoder.layer.\(i)."
            let z = try norm(prefix + "norm1", x)
            func heads(_ part: String) throws -> String {
                let y = try linear(prefix + "attention.attention." + part, z)
                let heads = reshape(y + ".split", y, [1, tokens, 6, 64])
                return transpose(y + ".heads", heads, [0, 2, 1, 3])
            }
            let q = try heads("query"), k = try heads("key"), v = try heads("value")
            var dot = CoreMLWire(), softmax = CoreMLWire()
            dot.integer(2, 1)
            softmax.integer(1, 3)
            let scores = op(prefix + "scores", [q, k], 1045, dot)
            let temperature = constant(prefix + "temperature", [0.125], [1, 1, 1, 1])
            let logits = op(prefix + "logits", [scores, temperature], 900)
            let attention = op(prefix + "softmax", [logits], 950, softmax)
            let context = op(prefix + "context", [attention, v], 1045)
            let merged = transpose(prefix + "merge", context, [0, 2, 1, 3])
            let y = reshape(prefix + "attended", merged, [1, 1, tokens, channels])
            let projected = try linear(prefix + "attention.output.dense", y)
            x = try scaledResidual(prefix + "layer_scale1", x, projected)
            let hidden = try linear(prefix + "mlp.fc1", norm(prefix + "norm2", x), output: 1536)
            let update = try linear(prefix + "mlp.fc2", op(prefix + "gelu", [hidden], 795), input: 1536)
            x = try scaledResidual(prefix + "layer_scale2", x, update)
        }

        // Combine field context with the distribution of patch responses.
        // Patch means capture prevalent patterns, deviations capture variation.
        let output = try norm("layernorm", x)
        var split = CoreMLWire(), reduce = CoreMLWire(), abs = CoreMLWire()
        split.integer(1, 2)
        split.integer(2, 2)
        split.integers(3, [1, tokens - 1])
        network.classifierLayer("partition", [output], ["global", "local"], 975, split)
        reduce.integers(1, [2])
        reduce.integer(2, 1)
        abs.integer(1, 6)
        let mean = op("patchMean", ["local"], 1280, reduce)
        let delta = op("patchDelta", ["local", mean], 905)
        let magnitude = op("patchAbs", [delta], 220, abs)
        let mad = op("patchMAD", [magnitude], 1280, reduce)
        let pooled = concat("pooled", ["global", mean, mad], 3)
        _ = reshape("features", pooled, [1, Self.featureCount, 1, 1])
        layers = network.data
    }

    /// Bilinearly resample the 37 × 37 learned positions once at export.
    /// Position zero belongs to the global token and is never interpolated.
    private static func positions(_ original: [Float]) -> [Float] {
        var result = Array(original.prefix(channels))
        for y in 0..<grid {
            let v = (Float(y) + 0.5) * 37 / Float(grid) - 0.5
            let dy = v - floor(v)
            for x in 0..<grid {
                let u = (Float(x) + 0.5) * 37 / Float(grid) - 0.5
                let dx = u - floor(u)
                let offset = (1 + Int(v) * 37 + Int(u)) * channels
                for c in 0..<channels {
                    let top = offset + c, bottom = top + 37 * channels
                    let a = original[top] * (1 - dx) + original[top + channels] * dx
                    let b = original[bottom] * (1 - dx) + original[bottom + channels] * dx
                    result.append(a * (1 - dy) + b * dy)
                }
            }
        }
        return result
    }
}
