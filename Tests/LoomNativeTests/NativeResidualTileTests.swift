import Metal
import XCTest
@testable import LoomNative

final class NativeResidualTileTests: XCTestCase {
    // One sample fits the direct graph. The pair crosses the activation
    // threshold and both spatial dimensions leave partial edge tiles.
    private let height = 259, width = 1041

    func testTilingExcludesNonlocalArchitectures() throws {
        for id in [NativeArchitecture.pyramidIdentifier, NativeArchitecture.pyramidV2Identifier,
                   NativeArchitecture.compactIdentifier, NativeArchitecture.compactV2SharedIdentifier] {
            let arch = try NativeArchitecture(mapKind: "depth", width: 64, blocks: 1, identifier: id)
            XCTAssertNil(NativeResidualTiles(architecture: arch, scalarLoss: arch.isCompact ? .linearDetailV1 : .absoluteV1,
                batch: 1, height: 1024, width: 1024))
        }
    }

    func testSingleStepClipsAndUpdatesEMAOnceForAllTiles() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        let arch = try NativeArchitecture(mapKind: "depth", width: 64, blocks: 1)
        let options = try NativeTrainingOptions(gradientClipNorm: 0.01, emaDecay: 0.99)
        let single = try NativeTrainingSession(architecture: arch, options: options, seed: 91)
        let accumulated = try NativeTrainingSession(architecture: arch, options: options, seed: 91)
        let inputs = [Float](repeating: 0.35, count: 6 * height * width)
        let targets = [Float](repeating: 0.85, count: 2 * height * width)
        let loss = try accumulated.train(input: inputs, target: targets, batchSize: 2, height: height, width: width)
        let norm = try accumulated.applyGradients(learningRate: 0.001)
        XCTAssertGreaterThan(norm, 0.01)
        let result = try single.trainStep(input: inputs, target: targets,
            batchSize: 2, height: height, width: width, learningRate: 0.001)
        XCTAssertEqual(result.loss, loss)
        XCTAssertEqual(result.gradientNorm, norm)
        XCTAssertEqual(single.updateCount, 1)
        XCTAssertTrue(try single.weights() == accumulated.weights())
        XCTAssertTrue(try single.emaWeights() == accumulated.emaWeights())
        XCTAssertTrue(try single.optimizerState() == accumulated.optimizerState())
        XCTAssertThrowsError(try single.applyGradients(learningRate: 0.001))
    }

    func testTiledGradientMatchesTwoIndependentWholeImages() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal GPU") }
        for (map, loss) in [("depth", NativeScalarLoss.nativeDetailV3), ("roughness", .logitCrossEntropyV2),
                            ("normal", .absoluteV1), ("depth", .absoluteV1)] {
            try autoreleasepool {
                let arch = try NativeArchitecture(mapKind: map, width: 64, blocks: 1,
                    identifier: NativeArchitecture.residualV2Identifier)
                XCTAssertNil(NativeResidualTiles(architecture: arch, scalarLoss: loss, batch: 1, height: height, width: width))
                XCTAssertNotNil(NativeResidualTiles(architecture: arch, scalarLoss: loss, batch: 2, height: height, width: width))
                let options = try NativeTrainingOptions(scalarLoss: loss)
                let whole = try NativeTrainingSession(architecture: arch, options: options, seed: 42)
                let tiled = try NativeTrainingSession(architecture: arch, options: options, seed: 42)
                let area = height * width
                let inputs = (0..<(6 * area)).map { Float(($0 * 13) % 101) / 100 }
                let targets = (0..<(2 * arch.outputChannels * area)).map { Float(($0 * 19) % 113) / 112 }
                var reference = 0.0
                for sample in 0..<2 {
                    let start = sample * 3 * area, label = sample * arch.outputChannels * area
                    reference += try whole.train(input: Array(inputs[start..<(start + 3 * area)]),
                        target: Array(targets[label..<(label + arch.outputChannels * area)]),
                        batchSize: 1, height: height, width: width, weight: 0.375) / 2
                }
                let actual = try tiled.train(input: inputs, target: targets,
                    batchSize: 2, height: height, width: width, weight: 0.75)
                XCTAssertEqual(actual, reference, accuracy: 2e-6, map)
                let gradients = try tiled.accumulatedGradients()
                for (key, expected) in try whole.accumulatedGradients() {
                    let values = try XCTUnwrap(gradients[key]?.values)
                    XCTAssertEqual(values.count, expected.values.count)
                    let error = zip(values, expected.values).map { abs($0 - $1) }.max()!
                    XCTAssertLessThan(error, 2e-5, "\(map) \(loss) \(key)")
                }
                XCTAssertEqual(tiled.updateCount, 0)
                XCTAssertThrowsError(try tiled.trainStep(input: inputs, target: targets,
                    batchSize: 2, height: height, width: width, learningRate: 0.001))
                XCTAssertEqual(try tiled.applyGradients(learningRate: 0.001),
                               try whole.applyGradients(learningRate: 0.001), accuracy: 2e-5)
                XCTAssertEqual(tiled.updateCount, 1)
            }
        }
    }
}
