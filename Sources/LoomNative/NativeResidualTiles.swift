import Foundation

/// Large full-resolution residual graphs have produced different convolution
/// gradients from identical inputs and weights. Bound the *backward* working
/// set by completing one overlapping tile at a time. This is valid only for
/// the stride-one residual networks with local, per-pixel activations.
struct NativeResidualTiles: Hashable {
    let height: Int
    let width: Int
    let batch: Int
    let coreHeight: Int
    let coreWidth: Int
    let margin: Int
    var tileHeight: Int { min(height, coreHeight + 2 * margin) }
    var tileWidth: Int { min(width, coreWidth + 2 * margin) }

    init?(architecture: NativeArchitecture, scalarLoss: NativeScalarLoss, batch: Int, height: Int, width: Int) {
        // Keep narrow and small regressions on the original graph. At 1K
        // with 164 features even one Float32 activation takes 656 MiB.
        guard architecture.isFullResolutionResidual, batch * height * width * architecture.width > 32 * 1024 * 1024 else {
            return nil
        }
        self.batch = batch
        self.height = height
        self.width = width
        coreHeight = 128
        coreWidth = architecture.width <= 192 ? 1024 : 512
        // Input and output each add one 3x3 convolution, every block adds
        // two. The signed detail objective also looks up to four pixels ahead.
        margin = 2 + 2 * architecture.blocks + (scalarLoss == .nativeDetailV3 ? 4 : 0)
    }

    /// Each output pixel owns exactly one loss contribution. Slide the
    /// fixed-size window at the borders so padding occurs at the real edges.
    func forEach(input: [Float], target: [Float], outputChannels: Int,
                 body: ([Float], [Float], [Float]) throws -> Void) rethrows {
        let h = tileHeight, w = tileWidth
        let scale = 1 / Float(batch * height * width)
        for sample in 0..<batch {
            for y in stride(from: 0, to: height, by: coreHeight) {
                for x in stride(from: 0, to: width, by: coreWidth) {
                    let top = max(0, min(y - margin, height - h))
                    let left = max(0, min(x - margin, width - w))
                    func crop(_ values: [Float], channels: Int) -> [Float] {
                        var result = [Float]()
                        result.reserveCapacity(channels * h * w)
                        for channel in 0..<channels {
                            let plane = (sample * channels + channel) * height
                            for row in top..<(top + h) {
                                let start = (plane + row) * width + left
                                result.append(contentsOf: values[start..<(start + w)])
                            }
                        }
                        return result
                    }
                    var mask = [Float](repeating: 0, count: h * w)
                    for row in y..<min(height, y + coreHeight) {
                        let start = (row - top) * w + x - left
                        for index in start..<(start + min(coreWidth, width - x)) { mask[index] = scale }
                    }
                    try body(crop(input, channels: 3), crop(target, channels: outputChannels), mask)
                }
            }
        }
    }
}
