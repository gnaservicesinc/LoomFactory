import CoreML
import Foundation
import Metal
import XCTest
@testable import LoomNative

final class NativeFlowNetworkTests: XCTestCase {
    private func requireGPU() throws {
        if MTLCreateSystemDefaultDevice() == nil {
            throw XCTSkip("Apple GPU is unavailable for Metal tests.")
        }
    }

    private func perturbedWeights(architecture: NativeArchitecture, seed: UInt64 = 123) -> [String: NativeTensor] {
        var rng = NativeRandom(state: seed)
        var weights = NativeFlowNetwork.initialWeights(architecture: architecture, seed: seed)
        for name in weights.keys.sorted() {
            let shape = weights[name]!.shape
            let count = shape.reduce(1, *)
            if name.contains(".norm"), name.hasSuffix(".weight") {
                weights[name] = NativeTensor(shape: shape, values: (0..<count).map { _ in
                    1.0 + Float(rng.next() >> 40) / Float(1 << 24) * 0.2 - 0.1
                })
            } else {
                let bound: Float = shape[2] == 1 && shape[3] == 1 ? 0.12 : 0.08
                weights[name] = NativeTensor(shape: shape, values: rng.values(count: count, bound: bound))
            }
        }
        return weights
    }

    func testAllSixFlowV2ContractsShapesZeroInitAndRejections() throws {
        let validPairs: [(NativeModelProduct, String, Int, Int)] = [
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV2Identifier, 4, 64),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV2Identifier, 4, 32),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV2Identifier, 7, 32),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV2Identifier, 9, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV2Identifier, 9, 32),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV2Identifier, 17, 32)
        ]

        for (product, id, expectedInputCh, expectedMinGrid) in validPairs {
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 16, blocks: 1, identifier: id)
            XCTAssertTrue(arch.isGenerator)
            XCTAssertTrue(arch.isFlowV2)
            XCTAssertTrue(arch.usesLinearOutput)
            XCTAssertEqual(arch.product.inputChannels, expectedInputCh)
            XCTAssertEqual(arch.outputChannels, product.isPBRGenerator ? 8 : 3)
            XCTAssertEqual(arch.outputName, "velocity")
            XCTAssertEqual(arch.adaptableConvolutionNames, [])
            XCTAssertTrue(arch.supportsGrid(height: expectedMinGrid, width: expectedMinGrid))
            XCTAssertFalse(arch.supportsGrid(height: expectedMinGrid - 8, width: expectedMinGrid))
            XCTAssertFalse(arch.supportsGrid(height: expectedMinGrid + 4, width: expectedMinGrid + 4))

            let weights = NativeFlowNetwork.initialWeights(architecture: arch, seed: 42)
            XCTAssertEqual(weights.mapValues(\.shape), arch.parameterShapes)
            XCTAssertTrue(weights["output.weight"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["output.bias"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["middle.0.conv2.bias"]!.values.allSatisfy { $0 == 0 })
            XCTAssertFalse(weights["middle.0.conv2.weight"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["middle.0.time.bias"]!.values.allSatisfy { $0 == 0 })
            XCTAssertFalse(weights["middle.0.time.weight"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["encoder.0.norm1.weight"]!.values.allSatisfy { $0 == 1 })
            XCTAssertTrue(weights["encoder.0.norm1.bias"]!.values.allSatisfy { $0 == 0 })
            if arch.flowSpec?.useBottleneckAttention == true {
                XCTAssertTrue(weights["middle.attn.proj.weight"]!.values.allSatisfy { $0 == 0 })
            } else {
                XCTAssertNil(weights["middle.attn.proj.weight"])
            }

            // Width must be a multiple of 8 and blocks must be 1
            XCTAssertThrowsError(try NativeArchitecture(mapKind: product.rawValue, width: 12, blocks: 1, identifier: id))
            XCTAssertThrowsError(try NativeArchitecture(mapKind: product.rawValue, width: 16, blocks: 2, identifier: id))
            // Cross-product / wrong-objective rejections
            XCTAssertThrowsError(try NativeArchitecture(mapKind: "depth", width: 16, blocks: 1, identifier: id))
            XCTAssertThrowsError(try NativeTrainingSession(architecture: arch,
                options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 1))
        }

        // Non-FlowV2 rejects flowVelocityMSEV2
        let legacyGen = try NativeArchitecture(mapKind: NativeModelProduct.diffuseGenerator.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowIdentifier)
        XCTAssertThrowsError(try NativeTrainingSession(architecture: legacyGen,
            options: NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2), seed: 1))
        XCTAssertThrowsError(try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.pbrFlowUNetV2Identifier))
    }

    func testMPSGraphAndCoreMLParityAcrossAllSixFlowV2Architectures() throws {
        try requireGPU()
        let cases: [(NativeModelProduct, String, Int, Int)] = [
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV2Identifier, 64, 128),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV2Identifier, 32, 64),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV2Identifier, 32, 64),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV2Identifier, 64, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV2Identifier, 32, 64),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV2Identifier, 32, 64)
        ]

        let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
        for (idx, entry) in cases.enumerated() {
            let (product, identifier, side, exportDefaultSize) = entry
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 8, blocks: 1, identifier: identifier)
            let weights = perturbedWeights(architecture: arch, seed: UInt64(100 + idx))
            let session = try NativeTrainingSession(architecture: arch, options: options, seed: 1, weights: weights)

            let inChannels = arch.product.inputChannels
            let area = side * side
            var input = [Float](repeating: 0, count: inChannels * area)
            for c in 0..<(inChannels - 1) {
                for p in 0..<area {
                    input[c * area + p] = Float(((c * 37 + p * 13) % 199)) / 100.0 - 1.0
                }
            }
            for p in 0..<area {
                input[(inChannels - 1) * area + p] = 0.37
            }

            let expected = try session.predict(input: input, batchSize: 1, height: side, width: side)
            XCTAssertEqual(expected.count, arch.outputChannels * area)
            XCTAssertTrue(expected.allSatisfy(\.isFinite))

            let modelURL = FileManager.default.temporaryDirectory.appendingPathComponent("flowv2-\(idx)-\(UUID().uuidString).mlmodel")
            defer { try? FileManager.default.removeItem(at: modelURL) }
            let compiled = try NativeCoreML.export(weights: weights, architecture: arch, imageSize: exportDefaultSize, to: modelURL)
            defer { try? FileManager.default.removeItem(at: compiled) }

            let config = MLModelConfiguration()
            config.computeUnits = .cpuOnly
            let mlModel = try MLModel(contentsOf: compiled, configuration: config)
            let array = try MLMultiArray(shape: [1, NSNumber(value: inChannels), NSNumber(value: side), NSNumber(value: side)], dataType: .float32)
            input.withUnsafeBytes { array.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let response = try mlModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                arch.product.inputName: MLFeatureValue(multiArray: array)
            ]))
            let velocity = try XCTUnwrap(response.featureValue(for: "velocity")?.multiArrayValue)
            XCTAssertEqual(velocity.count, expected.count)
            let ptr = velocity.dataPointer.assumingMemoryBound(to: Float.self)
            let strides = velocity.strides.map(\.intValue)
            var maxDiff: Float = 0
            for c in 0..<arch.outputChannels {
                for y in 0..<side {
                    for x in 0..<side {
                        let actual = ptr[c * strides[1] + y * strides[2] + x * strides[3]]
                        let expVal = expected[c * area + y * side + x]
                        maxDiff = max(maxDiff, abs(actual - expVal))
                    }
                }
            }
            XCTAssertLessThan(maxDiff, 5e-4, "Core ML parity failed for \(identifier) (maxDiff=\(maxDiff))")
        }
    }

    func testCircularWrapEquivarianceForBaseAndRefiner() throws {
        try requireGPU()
        let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
        let baseArch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseCascadeBaseV2Identifier)
        let refinerArch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseCascadeRefinerV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseCascadeRefinerV2Identifier)
        let singleArch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV2Identifier)

        for (arch, side, shiftY, shiftX) in [(baseArch, 32, 16, 16), (refinerArch, 32, 16, 16), (singleArch, 128, 64, 64)] {
            let weights = perturbedWeights(architecture: arch, seed: 55)
            let session = try NativeTrainingSession(architecture: arch, options: options, seed: 1, weights: weights)
            let inCh = arch.product.inputChannels
            let area = side * side
            var input = [Float](repeating: 0, count: inCh * area)
            for c in 0..<(inCh - 1) {
                for p in 0..<area {
                    input[c * area + p] = sin(Float(p % side) * 0.2 + Float(c)) * cos(Float(p / side) * 0.3)
                }
            }
            for p in 0..<area { input[(inCh - 1) * area + p] = 0.42 }

            var rolledInput = [Float](repeating: 0, count: inCh * area)
            for c in 0..<inCh {
                for y in 0..<side {
                    let sy = (y - shiftY + side) % side
                    for x in 0..<side {
                        let sx = (x - shiftX + side) % side
                        rolledInput[c * area + y * side + x] = input[c * area + sy * side + sx]
                    }
                }
            }

            let outOrig = try session.predict(input: input, batchSize: 1, height: side, width: side)
            let outRolled = try session.predict(input: rolledInput, batchSize: 1, height: side, width: side)
            var maxDiff: Float = 0
            for c in 0..<arch.outputChannels {
                for y in 0..<side {
                    let sy = (y - shiftY + side) % side
                    for x in 0..<side {
                        let sx = (x - shiftX + side) % side
                        let expected = outOrig[c * area + sy * side + sx]
                        let actual = outRolled[c * area + y * side + x]
                        maxDiff = max(maxDiff, abs(actual - expected))
                    }
                }
            }
            XCTAssertLessThan(maxDiff, 1e-4, "Circular wrap equivariance failed for \(arch.identifier) (maxDiff=\(maxDiff))")
        }
    }

    func testTimestepConditioningReceivesGradientsAndSeparatesTimePlanes() throws {
        try requireGPU()
        let arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV2Identifier)
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 1.0,
            gradientClipPolicy: "fixed", scalarLoss: .flowVelocityMSEV2)
        let session = try NativeTrainingSession(architecture: arch, options: options, seed: 11)
        let side = 64, area = side * side

        var noisy = [Float](repeating: 0, count: 3 * area)
        for i in 0..<(3 * area) { noisy[i] = Float((i * 29) % 101) / 50.0 - 1.0 }
        let target0 = [Float](repeating: 0.6, count: 3 * area)
        let target1 = [Float](repeating: -0.6, count: 3 * area)

        func makeInput(_ t: Float) -> [Float] { noisy + [Float](repeating: t, count: area) }
        let batchInput = makeInput(0.1) + makeInput(0.9)
        let batchTarget = target0 + target1

        // Step 1 wakes output.weight from zero; step 2 verifies nonzero gradients reach time embeddings
        _ = try session.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        _ = try session.train(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side)
        let grads = try session.accumulatedGradients()
        let timeGradMax = max(
            grads["time.fc1.weight"]!.values.map(abs).max() ?? 0,
            grads["decoder.0.time.weight"]!.values.map(abs).max() ?? 0
        )
        XCTAssertGreaterThan(timeGradMax, 1e-5, "Time MLP and AdaGN projection must receive non-trivial gradients (got \(timeGradMax))")
        _ = try session.applyGradients(learningRate: 5e-3)

        for _ in 0..<25 {
            _ = try session.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        }

        let predLow = try session.predict(input: makeInput(0.1), batchSize: 1, height: side, width: side)
        let predHigh = try session.predict(input: makeInput(0.9), batchSize: 1, height: side, width: side)
        let maxDiff = zip(predLow, predHigh).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(maxDiff, 0.2, "Timestep embeddings must drive distinct predictions for t=0.1 vs t=0.9 (got \(maxDiff))")
    }

    func testFlowV2OverfitsSyntheticBrickGridAndDecreasesLoss() throws {
        try requireGPU()
        let arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV2Identifier)
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 1.0,
            gradientClipPolicy: "fixed", scalarLoss: .flowVelocityMSEV2, emaDecay: 0.95)
        let session = try NativeTrainingSession(architecture: arch, options: options, seed: 7)
        let side = 64, area = side * side

        // Synthetic tileable brick-grid target in [-1, 1]
        var clean = [Float](repeating: 0, count: 3 * area)
        for y in 0..<side {
            let row = y / 16
            let mortarY = (y % 16) < 3
            for x in 0..<side {
                let offset = (row % 2) * 16
                let mortarX = ((x + offset) % 32) < 3
                let isMortar = mortarY || mortarX
                clean[0 * area + y * side + x] = isMortar ? 0.2 : 0.7
                clean[1 * area + y * side + x] = isMortar ? 0.2 : -0.3
                clean[2 * area + y * side + x] = isMortar ? 0.2 : -0.5
            }
        }

        var rng = NativeRandom(state: 99)
        func gaussian(_ n: Int) -> [Float] {
            var arr = [Float](repeating: 0, count: n)
            var i = 0
            while i < n {
                let u1 = max(1e-7, Float(rng.next() >> 40) / 16_777_216.0)
                let u2 = Float(rng.next() >> 40) / 16_777_216.0
                let r = sqrt(-2 * log(u1))
                let a = 2 * Float.pi * u2
                arr[i] = r * cos(a)
                if i + 1 < n { arr[i + 1] = r * sin(a) }
                i += 2
            }
            return arr
        }

        var firstLosses: [Double] = []
        var lateLosses: [Double] = []
        for step in 0..<30 {
            let x0 = gaussian(3 * area)
            let t = Float((step % 5) + 1) / 6.0
            var input = [Float](repeating: t, count: 4 * area)
            var target = [Float](repeating: 0, count: 3 * area)
            for i in 0..<(3 * area) {
                let v = clean[i] - x0[i]
                input[i] = x0[i] + t * v
                target[i] = v
            }
            let result = try session.trainStep(input: input, target: target, batchSize: 1, height: side, width: side, learningRate: 1e-3)
            XCTAssertTrue(result.loss.isFinite && result.gradientNorm.isFinite)
            if step < 5 { firstLosses.append(result.loss) }
            if step >= 25 { lateLosses.append(result.loss) }
        }

        let initialMean = firstLosses.reduce(0, +) / Double(firstLosses.count)
        let finalMean = lateLosses.reduce(0, +) / Double(lateLosses.count)
        XCTAssertLessThan(finalMean, initialMean, "Flow v2 loss must decrease cleanly during training")

        // Verify EMA weights sample cleanly without NaNs or collapse
        var x = gaussian(3 * area)
        let steps = 8
        for i in 0..<steps {
            let t0 = Float(i) / Float(steps)
            let t1 = Float(i + 1) / Float(steps)
            let dt = t1 - t0
            let v0 = try session.predict(input: x + [Float](repeating: t0, count: area), batchSize: 1, height: side, width: side, useEMA: true)
            let xE = zip(x, v0).map { $0 + dt * $1 }
            if i + 1 < steps {
                let v1 = try session.predict(input: xE + [Float](repeating: t1, count: area), batchSize: 1, height: side, width: side, useEMA: true)
                for j in x.indices { x[j] += 0.5 * dt * (v0[j] + v1[j]) }
            } else {
                x = xE
            }
        }
        XCTAssertTrue(x.allSatisfy(\.isFinite))
        let meanVal = x.reduce(0, +) / Float(x.count)
        let variance = x.reduce(0) { $0 + ($1 - meanVal) * ($1 - meanVal) } / Float(x.count)
        XCTAssertGreaterThan(variance, 0.01, "Generated sample should preserve non-trivial variation")
    }

    func testFlowV2_1024x1024_W48_SingleStepTiming() throws {
        try requireGPU()
        let cases: [(NativeModelProduct, String, Int, Int)] = [
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV2Identifier, 4, 3),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV2Identifier, 9, 8),
        ]
        let side = 1024
        let area = side * side
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 1.0,
            gradientClipPolicy: "fixed", scalarLoss: .flowVelocityMSEV2)

        for (product, identifier, inCh, outCh) in cases {
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 48, blocks: 1, identifier: identifier)
            let session = try NativeTrainingSession(architecture: arch, options: options, seed: 5)
            let input = [Float](repeating: 0.25, count: inCh * area)
            let target = [Float](repeating: -0.15, count: outCh * area)

            // Warm up graph compilation once before measuring per-step execution
            let warmup = try session.trainStep(input: input, target: target, batchSize: 1, height: side, width: side, learningRate: 2e-4)
            XCTAssertTrue(warmup.loss.isFinite && warmup.gradientNorm.isFinite)

            let start = Date()
            for _ in 0..<2 {
                let step = try session.trainStep(input: input, target: target, batchSize: 1, height: side, width: side, learningRate: 2e-4)
                XCTAssertTrue(step.loss.isFinite && step.gradientNorm.isFinite)
            }
            let perStep = Date().timeIntervalSince(start) / 2.0
            print(String(format: "[FlowV2-1024-W48] %@: %.3f s/step", product.rawValue, perStep))
        }
    }
}
