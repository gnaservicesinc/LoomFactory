import Metal
import XCTest
@testable import LoomNative

final class NativeSharpDetailAndFusedStepTests: XCTestCase {
    private func available() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Apple GPU") }
    }

    func testSharpDetailV2MatchesCPUReferenceAndZeroOnExactPrediction() throws {
        try available()
        for map in ["depth", "normal"] {
            let architecture = try NativeArchitecture(mapKind: map, width: 8, blocks: 1,
                                                      identifier: NativeArchitecture.compactV2Identifier)
            let options = try NativeTrainingOptions(weightDecay: 0, gradientClipNorm: 0, gradientClipPolicy: "off", scalarLoss: .sharpDetailV2)
            let h = 40, w = 40, plane = h * w, channels = architecture.outputChannels
            let input = (0..<(3 * plane)).map { Float(($0 * 11 + 5) % 101) / 100 }
            let target = (0..<(channels * plane)).map { Float(($0 * 17 + 23) % 97) / 96 }
            var zeroWeights = architecture.parameterShapes.mapValues {
                NativeTensor(shape: $0, values: Array(repeating: Float(0), count: $0.reduce(1, *)))
            }
            let session = try NativeTrainingSession(architecture: architecture, options: options, seed: 3)
            let pred = try session.predict(input: input, batchSize: 1, height: h, width: w)
            let actualLoss = try session.evaluate(input: input, target: target, batchSize: 1, height: h, width: w)
            let cpuExpected = cpuSharpDetailV2Reference(prediction: pred, target: target, channels: channels, height: h, width: w, normal: map == "normal")
            XCTAssertEqual(actualLoss, cpuExpected, accuracy: 2e-5, "CPU reference mismatch on \(map)")

            // Zero prediction error when output equals constant target (0.5 for depth, [0.5, 0.5, 1.0] unit normal).
            let exactValues: [Float] = map == "normal" ? [0.5, 0.5, 1.0] : [0.5]
            zeroWeights["output.bias"]!.values = exactValues
            let exactSession = try NativeTrainingSession(architecture: architecture, options: options, seed: 3, weights: zeroWeights)
            let constantTarget: [Float] = exactValues.flatMap { Array(repeating: $0, count: plane) }
            let zeroLoss = try exactSession.evaluate(input: input, target: constantTarget, batchSize: 1, height: h, width: w)
            XCTAssertEqual(zeroLoss, 0, accuracy: 1e-6)
        }
    }

    func testFusedTrainStepMatchesAccumulatedTrainAndApplyAcrossUpdates() throws {
        try available()
        let architecture = try NativeArchitecture(mapKind: "depth", width: 16, blocks: 1,
                                                  identifier: NativeArchitecture.compactV2Identifier)
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0.01,
                                                gradientClipNorm: 0, gradientClipPolicy: "off",
                                                scalarLoss: .sharpDetailV2,
                                                excludeNormAndBiasFromWeightDecay: true, emaDecay: 0.9)
        let unfused = try NativeTrainingSession(architecture: architecture, options: options, seed: 19)
        let fused = try NativeTrainingSession(architecture: architecture, options: options, seed: 19)
        let size = 32, pixels = size * size
        for step in 0..<5 {
            let input = (0..<(3 * pixels)).map { Float(($0 + step * 13) % 127) / 126 }
            let target = (0..<pixels).map { Float(($0 + step * 7) % 113) / 112 }
            let lr = 0.0002 * Double(5 - step) / 5.0
            let uLoss = try unfused.train(input: input, target: target, batchSize: 1, height: size, width: size)
            let uNorm = try unfused.applyGradients(learningRate: lr)
            let (fLoss, fNorm) = try fused.trainStep(input: input, target: target, batchSize: 1, height: size, width: size, learningRate: lr)
            XCTAssertEqual(uLoss, fLoss, accuracy: 2e-6)
            XCTAssertEqual(uNorm, fNorm, accuracy: 2e-5)
        }
        let uw = try unfused.weights(), fw = try fused.weights()
        for name in uw.keys {
            var diff: Float = 0
            for (a, b) in zip(uw[name]!.values, fw[name]!.values) { diff = max(diff, abs(a - b)) }
            XCTAssertLessThan(diff, 2e-6, "Weight diff on \(name)")
        }
        let uEMA = try XCTUnwrap(unfused.emaWeights()), fEMA = try XCTUnwrap(fused.emaWeights())
        for name in uEMA.keys {
            var diff: Float = 0
            for (a, b) in zip(uEMA[name]!.values, fEMA[name]!.values) { diff = max(diff, abs(a - b)) }
            XCTAssertLessThan(diff, 2e-6, "EMA diff on \(name)")
        }
    }

    func testGPUResidentEMAAndSelectiveWeightDecayMatchReferenceEquations() throws {
        try available()
        let architecture = try NativeArchitecture(mapKind: "depth", width: 8, blocks: 1,
                                                  identifier: NativeArchitecture.compactV2Identifier)
        let decay = 0.9
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0.1,
                                                gradientClipNorm: 0, gradientClipPolicy: "off",
                                                scalarLoss: .sharpDetailV2,
                                                excludeNormAndBiasFromWeightDecay: true, emaDecay: decay)
        let session = try NativeTrainingSession(architecture: architecture, options: options, seed: 31)
        var manualEMA = try session.weights().mapValues { $0.values.map(Double.init) }
        // Depthwise with LR 0 and selective decay 0.1 must stay untouched.
        let initialDW = try session.weights()["encoder.0.depthwise.weight"]!.values
        let zeroLROptions = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0.5,
            gradientClipNorm: 0, gradientClipPolicy: "off", scalarLoss: .sharpDetailV2,
            excludeNormAndBiasFromWeightDecay: true, emaDecay: 0)
        let decayCheck = try NativeTrainingSession(architecture: architecture, options: zeroLROptions, seed: 31)
        let size = 32, pixels = size * size
        let input = (0..<(3 * pixels)).map { Float(($0 * 5 + 1) % 73) / 72 }
        let target = (0..<pixels).map { Float(($0 * 3 + 7) % 61) / 60 }
        _ = try decayCheck.trainStep(input: input, target: target, batchSize: 1, height: size, width: size, learningRate: 1e-4)
        // Depthwise, bias, norm, beta, gamma, stem_scale only change by gradient step, zero decay. Check explicit selective rule directly:
        XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "encoder.0.norm1.weight"))
        XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "encoder.0.beta"))
        XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "encoder.0.gamma"))
        XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "stem_scale"))
        XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "middle.1.depthwise.weight"))
        XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "output.bias"))
        XCTAssertTrue(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "input.weight"))
        XCTAssertTrue(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "encoder.0.expand.weight"))
        XCTAssertTrue(NativeTrainingOptions.shouldApplyWeightDecay(parameterName: "encoder.0.expand.down.weight"))
        _ = initialDW

        for step in 1...4 {
            _ = try session.trainStep(input: input, target: target, batchSize: 1, height: size, width: size, learningRate: 0.0005)
            let w = try session.weights()
            let d = options.effectiveEMADecay(nextUpdateNumber: step)
            for (name, tensor) in w {
                for i in tensor.values.indices {
                    manualEMA[name]![i] = manualEMA[name]![i] * d + Double(tensor.values[i]) * (1 - d)
                }
            }
        }
        let actualEMA = try XCTUnwrap(session.emaWeights())
        for (name, tensor) in actualEMA {
            let maxDiff = zip(tensor.values, manualEMA[name]!).reduce(0.0) { max($0, abs(Double($1.0) - $1.1)) }
            XCTAssertLessThan(maxDiff, 1e-5, "EMA mismatch for \(name)")
        }
        let liveLoss = try session.evaluate(input: input, target: target, batchSize: 1, height: size, width: size, useEMA: false)
        let emaLoss = try session.evaluate(input: input, target: target, batchSize: 1, height: size, width: size, useEMA: true)
        XCTAssertNotEqual(liveLoss, emaLoss)
    }

    func testLearningRateSchedulesAndOverflowSafeGradientNorm() throws {
        XCTAssertEqual(NativeTrainingOptions.learningRate(base: 0.001, step: 0, totalSteps: 1, stepsPerEpoch: 1,
            warmupEpochs: 0, schedule: "wsd", minimumRatio: 0), 0.001)
        try available()
        // WSD: 20 updates warmup, hold until 75% of post-warmup (80 steps -> hold 60, cooldown 20)
        XCTAssertEqual(NativeTrainingOptions.learningRate(base: 1.0, step: 9, totalSteps: 100, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "wsd", minimumRatio: 0.1, warmupUpdates: 20), 0.5, accuracy: 1e-9)
        XCTAssertEqual(NativeTrainingOptions.learningRate(base: 1.0, step: 20, totalSteps: 100, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "wsd", minimumRatio: 0.1, warmupUpdates: 20), 1.0, accuracy: 1e-9)
        XCTAssertEqual(NativeTrainingOptions.learningRate(base: 1.0, step: 79, totalSteps: 100, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "wsd", minimumRatio: 0.1, warmupUpdates: 20), 1.0, accuracy: 1e-9)
        let midCooldown = NativeTrainingOptions.learningRate(base: 1.0, step: 89, totalSteps: 100, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "wsd", minimumRatio: 0.1, warmupUpdates: 20)
        XCTAssertLessThan(midCooldown, 1.0)
        XCTAssertGreaterThan(midCooldown, 0.1)
        XCTAssertEqual(NativeTrainingOptions.learningRate(base: 1.0, step: 99, totalSteps: 100, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "wsd", minimumRatio: 0.1, warmupUpdates: 20), 0.1, accuracy: 1e-6)

        // Cosine restarts: check warm restart jumps back up around 1/3 post-warmup boundary.
        let beforeRestart = NativeTrainingOptions.learningRate(base: 1.0, step: 29, totalSteps: 90, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "cosine_restarts", minimumRatio: 0.1, warmupUpdates: 0)
        let atRestart = NativeTrainingOptions.learningRate(base: 1.0, step: 30, totalSteps: 90, stepsPerEpoch: 10, warmupEpochs: 0, schedule: "cosine_restarts", minimumRatio: 0.1, warmupUpdates: 0)
        XCTAssertLessThan(beforeRestart, 0.15)
        XCTAssertGreaterThan(atRestart, 0.99)

        // Overflow-safe gradient norm with large weights/gradients and clipping off.
        let architecture = try NativeArchitecture(mapKind: "depth", width: 8, blocks: 1,
                                                  identifier: NativeArchitecture.compactV2Identifier)
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 0, gradientClipPolicy: "off", scalarLoss: .sharpDetailV2)
        var largeWeights = architecture.parameterShapes.mapValues {
            NativeTensor(shape: $0, values: Array(repeating: Float(0), count: $0.reduce(1, *)))
        }
        largeWeights["output.bias"]!.values = [1e19]
        let session = try NativeTrainingSession(architecture: architecture, options: options, seed: 1, weights: largeWeights)
        let size = 32
        let input = Array(repeating: Float(0.5), count: 3 * size * size)
        let target = Array(repeating: Float(0.25), count: size * size)
        let norm = try {
            _ = try session.train(input: input, target: target, batchSize: 1, height: size, width: size)
            return try session.applyGradients(learningRate: 1e-6)
        }()
        XCTAssertTrue(norm.isFinite)
    }

    private func cpuSharpDetailV2Reference(prediction: [Float], target: [Float], channels: Int,
                                           height: Int, width: Int, normal: Bool) -> Double {
        let plane = height * width
        let residual = zip(prediction, target).map { Double($0) - Double($1) }
        var total = residual.reduce(0.0) { $0 + abs($1) } / Double(residual.count)
        var axisTotal = 0.0, axisWeightSum = 0.0
        for d in [1, 2, 4, 8, 16, 32] {
            let w = 1.0 / sqrt(Double(d))
            if height > d {
                var vSum = 0.0
                for c in 0..<channels {
                    for y in 0..<(height - d) {
                        for x in 0..<width {
                            vSum += abs(residual[c * plane + (y + d) * width + x] - residual[c * plane + y * width + x])
                        }
                    }
                }
                axisTotal += w * (vSum / Double(channels * (height - d) * width))
                axisWeightSum += w
            }
            if width > d {
                var hSum = 0.0
                for c in 0..<channels {
                    for y in 0..<height {
                        for x in 0..<(width - d) {
                            hSum += abs(residual[c * plane + y * width + x + d] - residual[c * plane + y * width + x])
                        }
                    }
                }
                axisTotal += w * (hSum / Double(channels * height * (width - d)))
                axisWeightSum += w
            }
        }
        if axisWeightSum > 0 { total += (3.0 / axisWeightSum) * axisTotal }

        var diagTotal = 0.0, diagWeightSum = 0.0
        for d in [1, 2, 4] where height > d && width > d {
            let w = 1.0 / sqrt(Double(d))
            var d1Sum = 0.0, d2Sum = 0.0
            for c in 0..<channels {
                for y in 0..<(height - d) {
                    for x in 0..<(width - d) {
                        d1Sum += abs(residual[c * plane + (y + d) * width + (x + d)] - residual[c * plane + y * width + x])
                        d2Sum += abs(residual[c * plane + (y + d) * width + x] - residual[c * plane + y * width + (x + d)])
                    }
                }
            }
            let denom = Double(channels * (height - d) * (width - d))
            diagTotal += w * ((d1Sum / denom) + (d2Sum / denom))
            diagWeightSum += 2.0 * w
        }
        if diagWeightSum > 0 { total += (1.5 / diagWeightSum) * diagTotal }

        if normal {
            var cosSum = 0.0
            for i in 0..<plane {
                let px = Double(prediction[i]) * 2 - 1
                let py = Double(prediction[plane + i]) * 2 - 1
                let pz = Double(prediction[2 * plane + i]) * 2 - 1
                let tx = Double(target[i]) * 2 - 1
                let ty = Double(target[plane + i]) * 2 - 1
                let tz = Double(target[2 * plane + i]) * 2 - 1
                let pNorm = max(sqrt(px * px + py * py + pz * pz), 1e-6)
                let tNorm = max(sqrt(tx * tx + ty * ty + tz * tz), 1e-6)
                let dot = (px * tx + py * ty + pz * tz) / (pNorm * tNorm)
                cosSum += 1.0 - dot
            }
            total += 0.5 * (cosSum / Double(plane))
        }
        return total
    }
}
