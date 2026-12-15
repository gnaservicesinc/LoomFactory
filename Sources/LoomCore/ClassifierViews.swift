import CoreVideo
import Foundation
import LoomNative

/// Resolve every random choice on the training thread. Workers may finish
/// out of order without changing the crops or the next epoch's shuffle.
private struct ClassifierView: Sendable {
    let file: URL
    let side: Int
    let origin: Int
    let dx: Int
    let dy: Int

    init(_ example: ClassifierExample, size: Int, transform: Bool, random: inout FactoryRandom) {
        file = example.sample.file
        let crop = example.view > 0
        side = crop ? 2 * size : size
        let x = crop ? Int.random(in: 0...size, using: &random) : 0
        let y = crop ? Int.random(in: 0...size, using: &random) : 0
        let orientation = transform ? Int.random(in: 0..<8, using: &random) : 0
        let swap = orientation & 4 != 0
        dx = (swap ? side : 1) * (orientation & 1 == 0 ? 1 : -1)
        dy = (swap ? 1 : side) * (orientation & 2 == 0 ? 1 : -1)
        origin = y * side + x - (min(0, dx) + min(0, dy)) * (size - 1)
    }
}

/// Immutable packed BGRA from the same oriented sRGB preview as Categorize.
/// Expand only the chosen pixels to planar Float32 when filling a batch.
private final class ClassifierThumbnail: Sendable {
    let pixels: [UInt32]

    init(file: URL, side: Int) throws {
        let buffer = try classifierPixelBuffer(file, width: side, height: side, format: kCVPixelFormatType_32BGRA)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw LoomError("Could not read the classifier preview.") }
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var packed = [UInt32]()
        packed.reserveCapacity(side * side)
        for row in 0..<side {
            let start = base.advanced(by: row * stride).assumingMemoryBound(to: UInt32.self)
            packed.append(contentsOf: UnsafeBufferPointer(start: start, count: side))
        }
        pixels = packed
    }

    func write(_ view: ClassifierView, size: Int, into output: UnsafeMutableBufferPointer<Float>, at offset: Int) {
        let plane = size * size
        for row in 0..<size {
            let source = view.origin + row * view.dy
            let start = offset + row * size
            for col in 0..<size {
                let bgra = pixels[source + col * view.dx]
                output[start + col] = Float((bgra >> 16) & 255) / 255
                output[start + plane + col] = Float((bgra >> 8) & 255) / 255
                output[start + 2 * plane + col] = Float(bgra & 255) / 255
            }
        }
    }
}

/// NSCache handles concurrent access. No worker mutates a shared thumbnail
/// or batch, and the GPU owner consumes only completed batches in order.
final class ClassifierViews: @unchecked Sendable {
    let size: Int
    private let cache = NSCache<NSString, ClassifierThumbnail>()

    init(size: Int) {
        self.size = size
        cache.totalCostLimit = 512 * 1024 * 1024
    }

    private func prepare(_ views: [ClassifierView], cancellation: NativeCancellation) throws -> [Float] {
        let stride = 3 * size * size
        var inputs = [Float](repeating: 0, count: stride * views.count)
        try inputs.withUnsafeMutableBufferPointer { output in
            for (i, view) in views.enumerated() {
                try cancellation.check()
                let key = "\(view.side):\(view.file.path)" as NSString
                let thumbnail: ClassifierThumbnail
                if let cached = cache.object(forKey: key) {
                    thumbnail = cached
                } else {
                    thumbnail = try autoreleasepool { try ClassifierThumbnail(file: view.file, side: view.side) }
                    cache.setObject(thumbnail, forKey: key, cost: thumbnail.pixels.count * MemoryLayout<UInt32>.stride)
                }
                thumbnail.write(view, size: size, into: output, at: i * stride)
            }
        }
        return inputs
    }

    func forEachBatch(_ examples: [ClassifierExample], batchSize: Int, transform: Bool,
                      random: inout FactoryRandom, cancellation: NativeCancellation,
                      consume: (ArraySlice<ClassifierExample>, [Float]) throws -> Void) throws {
        guard !examples.isEmpty else { return }
        // At most 128 MiB of pending RGB inputs in addition to the current batch.
        let bytes = batchSize * 3 * size * size * MemoryLayout<Float>.stride
        let depth = min(8, max(1, (128 * 1024 * 1024) / bytes))
        let pipeline = NativePreparationPipeline<[Float]>(cancellation: cancellation, capacity: depth)
        defer { pipeline.close() }
        var next = 0
        func submit() throws {
            guard next < examples.count else { return }
            let end = min(next + batchSize, examples.count)
            let views = examples[next..<end].map { ClassifierView($0, size: size, transform: transform, random: &random) }
            try pipeline.submit { token in try self.prepare(views, cancellation: token) }
            next = end
        }
        for _ in 0..<depth { try submit() }
        for start in stride(from: 0, to: examples.count, by: batchSize) {
            let inputs = try pipeline.take()
            try submit()
            try cancellation.check()
            try consume(examples[start..<min(start + batchSize, examples.count)], inputs)
        }
    }
}
