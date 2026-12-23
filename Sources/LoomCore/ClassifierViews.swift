import CoreML
import Foundation
import LoomNative

/// Complete native field, in Float32 NCHW order. The eight orientations
/// permute pixel addresses exactly, including on non-square materials.
struct ClassifierField: Sendable {
    let width: Int
    let height: Int
    let orientation: Int
    let rgb: [Float]

    init(file: URL, minimum: Int, orientation: Int = 0, cancellation: NativeCancellation? = nil) throws {
        let image = try NativeImages.classifierRGB(from: file, cancellation: cancellation)
        guard (minimum...8192).contains(image.width), (minimum...8192).contains(image.height) else {
            throw LoomError("\(file.lastPathComponent) needs at least \(minimum) native pixels on each side for this classifier and at most 8192.")
        }
        let swap = orientation & 4 != 0
        self.orientation = orientation
        width = swap ? image.height : image.width
        height = swap ? image.width : image.height
        let dx = (swap ? image.width : 1) * (orientation & 1 == 0 ? 1 : -1)
        let dy = (swap ? 1 : image.width) * (orientation & 2 == 0 ? 1 : -1)
        let origin = -(min(0, dx) * (width - 1) + min(0, dy) * (height - 1))
        let area = width * height
        var values = [Float](repeating: 0, count: 3 * area)
        for y in 0..<height {
            if y % 32 == 0 { try cancellation?.check() }
            for x in 0..<width {
                let index = (origin + y * dy + x * dx) * 3
                let output = y * width + x
                values[output] = image.values[index]
                values[area + output] = image.values[index + 1]
                values[2 * area + output] = image.values[index + 2]
            }
        }
        rgb = values
    }

    func tensor() throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: .float32)
        rgb.withUnsafeBytes { array.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return array
    }
}

struct ClassifierView: Sendable {
    let orientation: Int
    let field: ClassifierField?
}

struct ClassifierViews {
    let size: Int

    /// Stream one material at a time regardless of logical batch size.
    /// All random decisions are made before dispatch for repeatable training.
    func forEach(_ examples: [ClassifierExample], transform: Bool,
                 random: inout FactoryRandom, cancellation: NativeCancellation,
                 cached: (URL, Int) -> Bool,
                 consume: (Int, ClassifierExample, ClassifierView) throws -> Void) throws {
        guard !examples.isEmpty else { return }
        let largest = examples.reduce(1) { max($0, $1.sample.width * $1.sample.height) }
        let depth = min(4, max(1, (128 * 1024 * 1024) / (largest * 3 * MemoryLayout<Float>.stride)))
        let pipeline = NativePreparationPipeline<ClassifierView>(cancellation: cancellation, capacity: depth)
        defer { pipeline.close() }
        var orientations = [URL: [Int]]()
        var next = 0
        func submit() throws {
            guard next < examples.count else { return }
            let sample = examples[next].sample
            // Draw without replacement so eight views always cover all
            // eight symmetries, even after the epoch order is shuffled.
            if transform && orientations[sample.file, default: []].isEmpty {
                orientations[sample.file] = Array(0..<8).shuffled(using: &random)
            }
            let orientation = transform ? orientations[sample.file]!.removeLast() : 0
            let reuse = cached(sample.file, orientation)
            next += 1
            try pipeline.submit { token in
                try autoreleasepool {
                    if reuse { return ClassifierView(orientation: orientation, field: nil) }
                    let field = try ClassifierField(file: sample.file, minimum: size, orientation: orientation, cancellation: token)
                    guard field.width == (orientation & 4 == 0 ? sample.width : sample.height),
                          field.height == (orientation & 4 == 0 ? sample.height : sample.width) else {
                        throw LoomError("A classifier source changed dimensions. Refresh the project.")
                    }
                    return ClassifierView(orientation: orientation, field: field)
                }
            }
        }
        for _ in 0..<depth { try submit() }
        for (index, example) in examples.enumerated() {
            let field = try pipeline.take()
            try submit()
            try cancellation.check()
            try consume(index, example, field)
        }
    }
}
