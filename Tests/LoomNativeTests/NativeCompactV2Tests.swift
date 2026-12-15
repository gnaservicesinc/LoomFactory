import CoreML
import Metal
import XCTest
@testable import LoomNative

final class NativeCompactV2Tests: XCTestCase {
    private func available() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Apple GPU") }
    }

    func testV2ArchitectureDescriptorAndExactParameterCount() throws {
        let depth40 = try NativeArchitecture(mapKind: "depth", width: 40, blocks: 1,
                                             identifier: NativeArchitecture.compactV2Identifier)
        XCTAssertTrue(depth40.isCompact)
        XCTAssertTrue(depth40.isCompactV2)
        XCTAssertTrue(depth40.usesLinearOutput)
        XCTAssertEqual(depth40.parameterShapes.count, 189)
        XCTAssertEqual(depth40.parameterCount, 3_922_881)
        XCTAssertEqual(depth40.parameterShapes["stem_scale"], [1, 40, 1, 1])
        XCTAssertEqual(depth40.parameterShapes["up.0.weight"], [160, 80, 1, 1])
        XCTAssertEqual(depth40.parameterShapes["up.1.weight"], [320, 160, 1, 1])
        XCTAssertEqual(depth40.parameterShapes["up.2.weight"], [640, 320, 1, 1])
        XCTAssertNil(depth40.parameterShapes["encoder.0.attention.weight"])
        XCTAssertNotNil(depth40.parameterShapes["encoder.2.attention.weight"])
        XCTAssertNotNil(depth40.parameterShapes["middle.1.attention.weight"])
        XCTAssertNotNil(depth40.parameterShapes["decoder.2.attention.weight"])
        XCTAssertNil(depth40.parameterShapes["decoder.0.attention.weight"])
        XCTAssertEqual(depth40.convolutionDilation("middle.0.depthwise"), 1)
        XCTAssertEqual(depth40.convolutionDilation("middle.1.depthwise"), 2)
        XCTAssertEqual(depth40.convolutionDilation("middle.2.depthwise"), 2)
        XCTAssertEqual(depth40.convolutionDilation("middle.3.depthwise"), 1)
        XCTAssertEqual(depth40.convolutionDilation("encoder.2.depthwise"), 1)
        XCTAssertEqual(depth40.descriptor["upsampling"] as? String, "pixel-shuffle-2x-v1")
        XCTAssertEqual(depth40.descriptor["context_halo"] as? Int, 144)
        XCTAssertEqual(depth40.descriptor["middle_dilations"] as? [Int], [1, 2, 2, 1])
        XCTAssertEqual(depth40.descriptor["local_attention_kernels"] as? [Int], [0, 0, 5, 5, 5, 0, 0])
        XCTAssertTrue(depth40.supportsGrid(height: 32, width: 40))
        XCTAssertFalse(depth40.supportsGrid(height: 30, width: 40))

        let normal40 = try NativeArchitecture(mapKind: "normal", width: 40, blocks: 1,
                                              identifier: NativeArchitecture.compactV2Identifier)
        XCTAssertEqual(normal40.parameterCount, 3_923_603)
        XCTAssertEqual(normal40.outputChannels, 3)

        XCTAssertThrowsError(try NativeArchitecture(mapKind: "depth", width: 32, blocks: 2,
                                                  identifier: NativeArchitecture.compactV2Identifier))
    }

    func testV2ICNRAndInitializationContract() throws {
        let architecture = try NativeArchitecture(mapKind: "depth", width: 16, blocks: 1,
                                                  identifier: NativeArchitecture.compactV2Identifier)
        let weights = NativeCompactNetwork.initialWeights(architecture: architecture, seed: 23)
        XCTAssertEqual(weights.mapValues(\.shape), architecture.parameterShapes)
        XCTAssertEqual(weights, NativeCompactNetwork.initialWeights(architecture: architecture, seed: 23))
        XCTAssertNotEqual(weights, NativeCompactNetwork.initialWeights(architecture: architecture, seed: 24))
        XCTAssertEqual(weights["stem_scale"]!.values, Array(repeating: Float(0), count: 16))
        XCTAssertEqual(weights["output.bias"]!.values, [0.5])
        XCTAssertEqual(weights["encoder.2.attention.bias"]!.values, Array(repeating: Float(1), count: 64))
        XCTAssertEqual(weights["middle.2.attention.bias"]!.values, Array(repeating: Float(1), count: 128))
        for level in 0...2 {
            let up = weights["up.\(level).weight"]!
            let rowCount = up.shape[1] * up.shape[2] * up.shape[3]
            let baseOut = up.shape[0] / 4
            for out in 0..<baseOut {
                let first = Array(up.values[(out * 4) * rowCount..<((out * 4 + 1) * rowCount)])
                for slot in 1..<4 {
                    let slice = Array(up.values[(out * 4 + slot) * rowCount..<((out * 4 + slot + 1) * rowCount)])
                    XCTAssertEqual(slice, first, "ICNR slot \(slot) at up.\(level) out \(out)")
                }
            }
        }
        let normal = try NativeArchitecture(mapKind: "normal", width: 8, blocks: 1,
                                            identifier: NativeArchitecture.compactV2Identifier)
        XCTAssertEqual(NativeCompactNetwork.initialWeights(architecture: normal, seed: 23)["output.bias"]!.values, [0.5, 0.5, 1])
    }

    func testV2ReflectionPaddingPreservesConstantFieldAtBorders() throws {
        try available()
        let architecture = try NativeArchitecture(mapKind: "depth", width: 8, blocks: 1,
                                                  identifier: NativeArchitecture.compactV2Identifier)
        var weights = architecture.parameterShapes.mapValues {
            NativeTensor(shape: $0, values: Array(repeating: Float(0), count: $0.reduce(1, *)))
        }
        weights["input.weight"]!.values[4] = 1
        weights["stem_scale"]!.values = Array(repeating: Float(0.5), count: 8)
        for idx in 0..<9 { weights["output.weight"]!.values[idx] = 1.0 / 9.0 }
        // Nonzero middle dilated path to ensure reflection padding preserves constant signals across dilated stages too.
        weights["encoder.2.norm1.bias"]!.values = Array(repeating: Float(1), count: 32)
        for i in 0..<weights["encoder.2.attention.bias"]!.values.count {
            weights["encoder.2.attention.bias"]!.values[i] = 1
        }
        weights["middle.1.norm1.bias"]!.values = Array(repeating: Float(1), count: 64)
        let session = try NativeTrainingSession(architecture: architecture,
            options: NativeTrainingOptions(scalarLoss: .sharpDetailV2), seed: 1, weights: weights)
        let size = 48
        let input = Array(repeating: Float(0.6), count: size * size)
            + Array(repeating: Float(0.2), count: 2 * size * size)
        let actual = try session.predict(input: input, batchSize: 1, height: size, width: size)
        XCTAssertEqual(actual.count, size * size)
        // stem (0.6) passes both via encoder.0 -> skip[0] -> decoder.0 (0.6) and stem * stem_scale (0.3) = 0.9.
        for value in actual {
            XCTAssertEqual(value, 0.9, accuracy: 1e-5)
        }
    }

    func testV2FiniteDifferenceGradientsMatchBackprop() throws {
        try available()
        let architecture = try NativeArchitecture(mapKind: "depth", width: 8, blocks: 1,
                                                  identifier: NativeArchitecture.compactV2Identifier)
        let options = try NativeTrainingOptions(weightDecay: 0, gradientClipNorm: 0, gradientClipPolicy: "off", scalarLoss: .sharpDetailV2)
        let height = 32, width = 32, pixels = height * width
        let input = (0..<(3 * pixels)).map { Float(($0 * 13 + 5) % 97) / 96 }
        let target = (0..<pixels).map { Float(($0 * 11 + 19) % 89) / 88 }
        let baseSession = try NativeTrainingSession(architecture: architecture, options: options, seed: 7)
        let baseWeights = try baseSession.weights()
        _ = try baseSession.train(input: input, target: target, batchSize: 1, height: height, width: width)
        let gradients = try baseSession.accumulatedGradients()
        let epsilon: Float = 1e-3
        for (name, index) in [
            ("input.weight", 0),
            ("stem_scale", 0),
            ("encoder.2.attention.weight", 0),
            ("middle.1.depthwise.weight", 4),
            ("up.0.weight", 0),
            ("output.weight", 4)
        ] {
            var plus = baseWeights, minus = baseWeights
            plus[name]!.values[index] += epsilon
            minus[name]!.values[index] -= epsilon
            let plusSession = try NativeTrainingSession(architecture: architecture, options: options, seed: 7, weights: plus)
            let minusSession = try NativeTrainingSession(architecture: architecture, options: options, seed: 7, weights: minus)
            let plusLoss = try plusSession.evaluate(input: input, target: target, batchSize: 1, height: height, width: width)
            let minusLoss = try minusSession.evaluate(input: input, target: target, batchSize: 1, height: height, width: width)
            let fd = (plusLoss - minusLoss) / Double(2 * epsilon)
            let bp = Double(gradients[name]!.values[index])
            XCTAssertEqual(bp, fd, accuracy: max(5e-4, abs(fd) * 0.05), "FD mismatch on \(name)[\(index)]")
        }
    }

    func testSharedDecoderMatchesICNRAndMergesAllFourWeightsAndBiases() throws {
        let legacy = try NativeArchitecture(mapKind: "normal", width: 8, blocks: 1,
                                            identifier: NativeArchitecture.compactV2Identifier)
        var weights = NativeCompactNetwork.initialWeights(architecture: legacy, seed: 19)
        let converted = try legacy.sharingCompactUpsampling(weights)
        let shared = converted.architecture
        XCTAssertEqual(shared.identifier, NativeArchitecture.compactV2SharedIdentifier)
        XCTAssertEqual(shared.descriptor["upsampling"] as? String, "nearest-2x-exact-repeat")
        XCTAssertEqual(converted.weights, NativeCompactNetwork.initialWeights(architecture: shared, seed: 19))
        XCTAssertThrowsError(try shared.sharingCompactUpsampling(converted.weights))
        for level in 0..<3 {
            let channels = 8 << level
            XCTAssertEqual(shared.parameterShapes["up.\(level).weight"], [channels, channels * 2, 1, 1])
            for slot in 0..<4 {
                weights["up.\(level).weight"]!.values[(4 + slot) * channels * 2 + 3] = Float(slot)
                weights["up.\(level).bias"]!.values[4 + slot] = Float(slot + 1)
            }
        }
        let merged = try legacy.sharingCompactUpsampling(weights).weights
        for level in 0..<3 {
            XCTAssertEqual(merged["up.\(level).weight"]?.values[(16 << level) + 3], 1.5)
            XCTAssertEqual(merged["up.\(level).bias"]?.values[1], 2.5)
        }
        XCTAssertEqual(merged["output.weight"], weights["output.weight"])
    }

    func testFlatInputsStayFlatAfterUpdatesOnDirectionalTargets() throws {
        try available()
        let width = 48, height = 40, plane = width * height
        let flat = [Float](repeating: 0.4, count: 3 * plane)
        let striped = (0..<(3 * plane)).map { Float($0 % 8) / 7 }
        for identifier in [NativeArchitecture.compactV2Identifier, NativeArchitecture.compactV2SharedIdentifier] {
            let architecture = try NativeArchitecture(mapKind: "normal", width: 8, blocks: 1, identifier: identifier)
            let session = try NativeTrainingSession(architecture: architecture,
                options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 7)
            for _ in 0..<3 {
                _ = try session.trainStep(input: flat, target: striped, batchSize: 1, height: height, width: width, learningRate: 0.0005)
            }
            let saved = try session.weights()
            let reopened = try NativeTrainingSession(architecture: architecture,
                options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 7, weights: saved)
            let output = try reopened.predict(input: flat, batchSize: 1, height: height, width: width)
            let spread = (0..<3).map { channel -> Float in
                let values = output[channel * plane..<(channel + 1) * plane]
                return values.max()! - values.min()!
            }.max()!
            if identifier == NativeArchitecture.compactV2Identifier {
                XCTAssertGreaterThan(spread, 1e-4, "The control must reproduce phase drift")
            } else {
                XCTAssertLessThan(spread, 1e-5, "Training must not produce position-dependent values on a constant field")
            }
        }
    }

    func testV2LoRAFusionAndCoreMLCPUParityForAllMapKinds() throws {
        try checkExportAndFusion(identifier: NativeArchitecture.compactV2Identifier)
    }

    func testSharedDecoderLoRAFusionAndCoreMLCPUParityForAllMapKinds() throws {
        try checkExportAndFusion(identifier: NativeArchitecture.compactV2SharedIdentifier)
    }

    private func checkExportAndFusion(identifier: String) throws {
        try available()
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("compact-v2-coreml-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for kind in ["depth", "roughness", "normal"] {
            let architecture = try NativeArchitecture(mapKind: kind, width: 16, blocks: 1,
                                                      identifier: identifier)
            let options = try NativeTrainingOptions(weightDecay: 0, gradientClipNorm: 0, gradientClipPolicy: "off", scalarLoss: .sharpDetailV2)
            let session = try NativeTrainingSession(architecture: architecture, options: options, seed: 11)
            let w = 64, h = 64
            let input = (0..<(3 * w * h)).map { Float(($0 * 17 + 9) % 103) / 102 }
            let target = (0..<(architecture.outputChannels * w * h)).map { Float(($0 * 7 + 3) % 83) / 82 }
            _ = try session.trainStep(input: input, target: target, batchSize: 1, height: h, width: w, learningRate: 0.0005)
            let weights = try session.weights()

            // LoRA fusion check on the same base weights.
            let adapter = try NativeAdapterConfiguration(rank: 4, alpha: 8)
            let loraSession = try NativeTrainingSession(architecture: architecture, options: options, seed: 5,
                weights: weights, adapter: adapter)
            _ = try loraSession.trainStep(input: input, target: target, batchSize: 1, height: h, width: w, learningRate: 0.001)
            let fused = try loraSession.fusedWeights()
            let fusedSession = try NativeTrainingSession(architecture: architecture, options: options, seed: 5, weights: fused)
            let loraPred = try loraSession.predict(input: input, batchSize: 1, height: h, width: w)
            let fusedPred = try fusedSession.predict(input: input, batchSize: 1, height: h, width: w)
            var loraErr: Float = 0
            for (a, b) in zip(loraPred, fusedPred) { loraErr = max(loraErr, abs(a - b)) }
            XCTAssertLessThan(loraErr, 1e-4, "LoRA fusion parity on \(kind)")

            // Core ML CPU vs MPSGraph GPU Float32 parity check.
            let modelURL = folder.appendingPathComponent("\(kind).mlmodel")
            let compiled = try NativeCoreML.export(weights: weights, architecture: architecture, imageSize: 64, to: modelURL)
            defer { try? FileManager.default.removeItem(at: compiled) }
            let config = MLModelConfiguration(); config.computeUnits = .cpuOnly
            let mlModel = try MLModel(contentsOf: compiled, configuration: config)
            let array = try MLMultiArray(shape: [1, 3, NSNumber(value: h), NSNumber(value: w)], dataType: .float32)
            array.dataPointer.assumingMemoryBound(to: Float.self).update(from: input, count: input.count)
            let provider = try MLDictionaryFeatureProvider(dictionary: ["rgb": MLFeatureValue(multiArray: array)])
            let prediction = try mlModel.prediction(from: provider)
            let outArray = try XCTUnwrap(prediction.featureValue(for: "material_map")?.multiArrayValue)
            XCTAssertEqual(outArray.shape.map(\.intValue), [1, architecture.outputChannels, h, w])
            let gpuPred = try session.predict(input: input, batchSize: 1, height: h, width: w)
            let cpuPred = (0..<outArray.count).map { outArray[$0].floatValue }
            var maxDiff: Float = 0
            for (a, b) in zip(gpuPred, cpuPred) { maxDiff = max(maxDiff, abs(a - b)) }
            XCTAssertLessThan(maxDiff, 1e-4, "Core ML CPU vs GPU parity for v2 \(kind)")
        }
    }
}
