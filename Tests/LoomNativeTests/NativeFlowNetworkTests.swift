import CoreML
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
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
        let validPairs: [(NativeModelProduct, String, Int, Int, Bool, Bool, Bool, Bool)] = [
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV2Identifier, 4, 64, false, false, false, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV2Identifier, 4, 32, false, false, false, false),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV2Identifier, 7, 32, false, false, false, false),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV2Identifier, 9, 64, false, false, false, false),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV2Identifier, 9, 32, false, false, false, false),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV2Identifier, 17, 32, false, false, false, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV21Identifier, 4, 64, true, false, false, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV21Identifier, 4, 32, true, false, false, false),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV21Identifier, 7, 32, true, false, false, false),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV21Identifier, 9, 64, true, false, false, false),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV21Identifier, 9, 32, true, false, false, false),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV21Identifier, 17, 32, true, false, false, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV22Identifier, 4, 64, false, true, false, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV22Identifier, 4, 32, false, true, false, false),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV22Identifier, 7, 32, false, true, false, false),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV22Identifier, 9, 64, false, true, false, false),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV22Identifier, 9, 32, false, true, false, false),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV22Identifier, 17, 32, false, true, false, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV23Identifier, 4, 64, false, false, true, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV23Identifier, 4, 32, false, false, true, false),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV23Identifier, 7, 32, false, false, true, false),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV23Identifier, 9, 64, false, false, true, false),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV23Identifier, 9, 32, false, false, true, false),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV23Identifier, 17, 32, false, false, true, false),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV24Identifier, 4, 64, false, false, false, true),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV24Identifier, 4, 32, false, false, false, true),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV24Identifier, 7, 32, false, false, false, true),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV24Identifier, 9, 64, false, false, false, true),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV24Identifier, 9, 32, false, false, false, true),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV24Identifier, 17, 32, false, false, false, true)
        ]

        for (product, id, expectedInputCh, expectedMinGrid, expectedV21, expectedV22, expectedV23, expectedV24) in validPairs {
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 16, blocks: 1, identifier: id)
            XCTAssertTrue(arch.isGenerator)
            XCTAssertTrue(arch.isFlowV2)
            XCTAssertEqual(arch.isFlowV21, expectedV21)
            XCTAssertEqual(arch.isFlowV22, expectedV22)
            XCTAssertEqual(arch.isFlowV23, expectedV23)
            XCTAssertEqual(arch.isFlowV24, expectedV24)
            XCTAssertTrue(arch.usesLinearOutput)
            XCTAssertEqual(arch.product.inputChannels, expectedInputCh)
            XCTAssertEqual(arch.outputChannels, product.isPBRGenerator ? 8 : 3)
            XCTAssertEqual(arch.outputName, "velocity")
            XCTAssertEqual(arch.adaptableConvolutionNames, [])
            XCTAssertTrue(arch.supportsGrid(height: expectedMinGrid, width: expectedMinGrid))
            XCTAssertFalse(arch.supportsGrid(height: expectedMinGrid - 8, width: expectedMinGrid))
            XCTAssertFalse(arch.supportsGrid(height: expectedMinGrid + 4, width: expectedMinGrid + 4))

            let descriptor = arch.descriptor
            let expectedSampler = expectedV24
                ? "rectified-flow-heun-v2.4"
                : (expectedV23
                    ? "rectified-flow-heun-v2.3"
                    : (expectedV22
                        ? "rectified-flow-heun-v2.2"
                        : (expectedV21 ? "rectified-flow-heun-v2.1" : "rectified-flow-heun-v2")))
            let expectedVarianceScaling = expectedV21 || expectedV22 || expectedV23 || expectedV24
            XCTAssertEqual(descriptor["sampler"] as? String, expectedSampler)
            XCTAssertEqual(descriptor["residual_scaling"] as? String, expectedVarianceScaling ? "inv-sqrt-2-v1" : "none")
            XCTAssertEqual(descriptor["skip_projection"] as? String, expectedVarianceScaling ? "pre-norm1-v1" : "raw-v1")
            XCTAssertNotEqual(descriptor["input"] as? String, "NCHW float32 noisy sRGB mixture plus time")
            if expectedV24 {
                XCTAssertEqual(descriptor["patch_size"] as? Int, 1)
                let expectedParam = arch.flowSpec?.usesConditioningResidual == true
                    ? "edm-velocity-cond-residual-v1"
                    : "edm-velocity-v1"
                XCTAssertEqual(descriptor["prediction_parameterization"] as? String, expectedParam)
                XCTAssertEqual(descriptor["edm_sigma_data"] as? Double ?? 0, 0.5, accuracy: 1e-6)
                XCTAssertEqual(descriptor["loss_weighting"] as? String, "edm-velocity-snr-structural-v1")
                XCTAssertEqual(descriptor["downsampling"] as? String, "circular-3x3-stride2-v1")
                XCTAssertEqual(descriptor["directional_strips"] as? String, "toroidal-gated-dw-1x7-7x1-v1")
                XCTAssertEqual(descriptor["axial_attention"] as? String, "toroidal-row-col-rope-v1")
                if arch.flowSpec?.useBottleneckAttention == true {
                    XCTAssertEqual(descriptor["bottleneck_attention_rope"] as? String, "toroidal-2d-harmonic-v1")
                } else {
                    XCTAssertNil(descriptor["bottleneck_attention_rope"])
                }
                XCTAssertNil(descriptor["axial_context"])
                XCTAssertNil(descriptor["velocity_denom_min"])
            } else if expectedV23 {
                XCTAssertEqual(descriptor["patch_size"] as? Int, 1)
                let expectedParam = arch.flowSpec?.usesConditioningResidual == true
                    ? "edm-velocity-cond-residual-v1"
                    : "edm-velocity-v1"
                XCTAssertEqual(descriptor["prediction_parameterization"] as? String, expectedParam)
                XCTAssertEqual(descriptor["edm_sigma_data"] as? Double ?? 0, 0.5, accuracy: 1e-6)
                XCTAssertEqual(descriptor["loss_weighting"] as? String, "edm-velocity-snr-v1")
                XCTAssertEqual(descriptor["axial_context"] as? String, "toroidal-row-col-global-v1")
                XCTAssertNil(descriptor["velocity_denom_min"])
            } else if expectedV22 {
                XCTAssertEqual(descriptor["patch_size"] as? Int, 1)
                XCTAssertEqual(descriptor["prediction_parameterization"] as? String, "velocity-v1")
                XCTAssertNil(descriptor["velocity_denom_min"])
            } else if expectedV21 {
                let expectedParam = arch.flowSpec?.usesConditioningResidual == true
                    ? "x1-cond-residual-to-velocity-v1"
                    : "x1-to-velocity-v1"
                XCTAssertEqual(descriptor["prediction_parameterization"] as? String, expectedParam)
                XCTAssertEqual(descriptor["velocity_denom_min"] as? Double ?? 0, 0.05, accuracy: 1e-6)
            } else {
                XCTAssertEqual(descriptor["prediction_parameterization"] as? String, "velocity-v1")
            }

            let weights = NativeFlowNetwork.initialWeights(architecture: arch, seed: 42)
            XCTAssertEqual(weights.mapValues(\.shape), arch.parameterShapes)
            XCTAssertTrue(weights["output.weight"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["output.bias"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["middle.0.conv2.bias"]!.values.allSatisfy { $0 == 0 })
            XCTAssertFalse(weights["middle.0.conv2.weight"]!.values.allSatisfy { $0 == 0 })
            XCTAssertTrue(weights["middle.0.time.bias"]!.values.allSatisfy { $0 == 0 })
            if expectedVarianceScaling {
                XCTAssertTrue(weights["middle.0.time.weight"]!.values.allSatisfy { $0 == 0 })
            } else {
                XCTAssertFalse(weights["middle.0.time.weight"]!.values.allSatisfy { $0 == 0 })
            }
            if expectedV23 {
                XCTAssertTrue(weights["middle.0.axial.out.weight"]!.values.allSatisfy { $0 == 0 })
                XCTAssertTrue(weights["middle.0.axial.out.bias"]!.values.allSatisfy { $0 == 0 })
                XCTAssertTrue(weights["middle.0.axial.norm.weight"]!.values.allSatisfy { $0 == 1 })
                XCTAssertTrue(weights["middle.0.axial.norm.bias"]!.values.allSatisfy { $0 == 0 })
                XCTAssertEqual(Array(weights["middle.0.axial.row.weight"]?.shape.dropFirst(2) ?? []), [3, 1])
                XCTAssertEqual(Array(weights["middle.0.axial.col.weight"]?.shape.dropFirst(2) ?? []), [1, 3])
            }
            if expectedV24, let spec = arch.flowSpec {
                XCTAssertEqual(Array(weights["down.0.weight"]?.shape.dropFirst(2) ?? []), [3, 3])
                let stripLevel = try XCTUnwrap(spec.directionalStripLevels.sorted().first)
                XCTAssertTrue(weights["encoder.\(stripLevel).strip.out.weight"]!.values.allSatisfy { $0 == 0 })
                XCTAssertTrue(weights["encoder.\(stripLevel).strip.out.bias"]!.values.allSatisfy { $0 == 0 })
                XCTAssertEqual(Array(weights["encoder.\(stripLevel).strip.horiz.depthwise.weight"]?.shape.dropFirst(1) ?? []), [1, 1, 7])
                XCTAssertEqual(Array(weights["encoder.\(stripLevel).strip.vert.depthwise.weight"]?.shape.dropFirst(1) ?? []), [1, 7, 1])
                XCTAssertFalse(weights["encoder.\(stripLevel).strip.horiz.depthwise.weight"]!.values.allSatisfy { $0 == 0 })
                XCTAssertFalse(weights["encoder.\(stripLevel).strip.vert.depthwise.weight"]!.values.allSatisfy { $0 == 0 })
                XCTAssertFalse(NativeTrainingOptions.shouldApplyWeightDecay(
                    parameterName: "encoder.\(stripLevel).strip.horiz.depthwise.weight"))
                let axialLevel = try XCTUnwrap(spec.axialAttentionLevels.sorted().first)
                XCTAssertTrue(weights["encoder.\(axialLevel).row_attn.proj.weight"]!.values.allSatisfy { $0 == 0 })
                XCTAssertTrue(weights["encoder.\(axialLevel).col_attn.proj.weight"]!.values.allSatisfy { $0 == 0 })
                XCTAssertTrue(weights["encoder.\(axialLevel).row_attn.norm.weight"]!.values.allSatisfy { $0 == 1 })
                XCTAssertTrue(weights["encoder.\(axialLevel).col_attn.norm.bias"]!.values.allSatisfy { $0 == 0 })
            }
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
        XCTAssertThrowsError(try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.pbrFlowUNetV21Identifier))
        XCTAssertThrowsError(try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.pbrFlowUNetV22Identifier))
        XCTAssertThrowsError(try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.pbrFlowUNetV23Identifier))
        XCTAssertThrowsError(try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.pbrFlowUNetV24Identifier))
    }

    func testMPSGraphAndCoreMLParityAcrossAllSixFlowV2Architectures() throws {
        try requireGPU()
        let cases: [(NativeModelProduct, String, Int, Int)] = [
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV2Identifier, 64, 128),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV2Identifier, 32, 64),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV2Identifier, 32, 64),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV2Identifier, 64, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV2Identifier, 32, 64),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV2Identifier, 32, 64),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV21Identifier, 64, 128),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV21Identifier, 32, 64),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV21Identifier, 32, 64),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV21Identifier, 64, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV21Identifier, 32, 64),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV21Identifier, 32, 64),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV22Identifier, 64, 128),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV22Identifier, 32, 64),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV22Identifier, 32, 64),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV22Identifier, 64, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV22Identifier, 32, 64),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV22Identifier, 32, 64),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV23Identifier, 64, 128),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV23Identifier, 32, 64),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV23Identifier, 32, 64),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV23Identifier, 64, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV23Identifier, 32, 64),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV23Identifier, 32, 64),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV24Identifier, 64, 128),
            (.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV24Identifier, 32, 64),
            (.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV24Identifier, 32, 64),
            (.pbrFlowV2, NativeArchitecture.pbrFlowUNetV24Identifier, 64, 64),
            (.pbrFlowV2, NativeArchitecture.pbrCascadeBaseV24Identifier, 32, 64),
            (.pbrCascadeRefinerV2, NativeArchitecture.pbrCascadeRefinerV24Identifier, 32, 64)
        ]

        let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
        for (idx, entry) in cases.enumerated() {
            let (product, identifier, side, exportDefaultSize) = entry
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 8, blocks: 1, identifier: identifier)
            let weights = perturbedWeights(architecture: arch, seed: UInt64(100 + idx))
            let session = try NativeTrainingSession(architecture: arch, options: options, seed: 1, weights: weights)

            let inChannels = arch.product.inputChannels
            let area = side * side
            var baseInput = [Float](repeating: 0, count: inChannels * area)
            for c in 0..<(inChannels - 1) {
                for p in 0..<area {
                    baseInput[c * area + p] = Float(((c * 37 + p * 13) % 199)) / 100.0 - 1.0
                }
            }

            let modelURL = FileManager.default.temporaryDirectory.appendingPathComponent("flowv2-\(idx)-\(UUID().uuidString).mlmodel")
            defer { try? FileManager.default.removeItem(at: modelURL) }
            let compiled = try NativeCoreML.export(weights: weights, architecture: arch, imageSize: exportDefaultSize, to: modelURL)
            defer { try? FileManager.default.removeItem(at: compiled) }

            let config = MLModelConfiguration()
            config.computeUnits = .cpuOnly
            let mlModel = try MLModel(contentsOf: compiled, configuration: config)

            let testTimes: [Float] = (arch.isFlowV23 || arch.isFlowV24)
                ? [0.0, 0.37, 0.98]
                : (arch.isFlowV21 ? [0.37, 0.98] : [0.37])
            for timeValue in testTimes {
                var input = baseInput
                for p in 0..<area {
                    input[(inChannels - 1) * area + p] = timeValue
                }

                let expected = try session.predict(input: input, batchSize: 1, height: side, width: side)
                XCTAssertEqual(expected.count, arch.outputChannels * area)
                XCTAssertTrue(expected.allSatisfy(\.isFinite))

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
                XCTAssertLessThan(maxDiff, 5e-4, "Core ML parity failed for \(identifier) at t=\(timeValue) (maxDiff=\(maxDiff))")
            }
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
        let baseV21Arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseCascadeBaseV21Identifier)
        let refinerV21Arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseCascadeRefinerV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseCascadeRefinerV21Identifier)
        let singleV21Arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV21Identifier)
        let refinerV22Arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseCascadeRefinerV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseCascadeRefinerV22Identifier)
        let singleV22Arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 8, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV22Identifier)

        for (arch, side, shiftY, shiftX) in [
            (baseArch, 32, 16, 16),
            (refinerArch, 32, 16, 16),
            (singleArch, 128, 64, 64),
            (baseV21Arch, 32, 16, 16),
            (refinerV21Arch, 32, 16, 16),
            (singleV21Arch, 128, 64, 64),
            (refinerV22Arch, 32, 16, 16),
            (singleV22Arch, 128, 64, 64)
        ] {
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

        // Verify v2.1 zero-init AdaGN wakes up cleanly across steps 1->3 and drives distinct x1_hat for t=0.1 vs t=0.9
        let arch21 = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV21Identifier)
        let session21 = try NativeTrainingSession(architecture: arch21, options: options, seed: 11)
        _ = try session21.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        _ = try session21.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        _ = try session21.train(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side)
        let grads21 = try session21.accumulatedGradients()
        let fc1GradMax = grads21["time.fc1.weight"]!.values.map(abs).max() ?? 0
        let decTimeGradMax = grads21["decoder.0.time.weight"]!.values.map(abs).max() ?? 0
        XCTAssertGreaterThan(decTimeGradMax, 1e-5, "v2.1 AdaGN projection must receive gradients (got \(decTimeGradMax))")
        XCTAssertGreaterThan(fc1GradMax, 1e-5, "v2.1 Time MLP must receive gradients after AdaGN wakes (got \(fc1GradMax))")
        _ = try session21.applyGradients(learningRate: 5e-3)

        for _ in 0..<25 {
            _ = try session21.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        }
        let vLow21 = try session21.predict(input: makeInput(0.1), batchSize: 1, height: side, width: side)
        let vHigh21 = try session21.predict(input: makeInput(0.9), batchSize: 1, height: side, width: side)
        let x1Low21 = zip(vLow21, noisy).map { $0 * 0.9 + $1 }
        let x1High21 = zip(vHigh21, noisy).map { $0 * 0.1 + $1 }
        let x1Diff21 = zip(x1Low21, x1High21).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(x1Diff21, 0.2, "v2.1 timestep embeddings must drive distinct x1 predictions for t=0.1 vs t=0.9 (got \(x1Diff21))")

        // Verify v2.2 zero-init AdaGN wakes cleanly without gradient clipping and separates t=0.1 vs t=0.9
        let arch22 = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV22Identifier)
        let unclippedOptions = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 0,
            gradientClipPolicy: "off", scalarLoss: .flowVelocityMSEV2)
        let session22 = try NativeTrainingSession(architecture: arch22, options: unclippedOptions, seed: 11)
        _ = try session22.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        _ = try session22.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        _ = try session22.train(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side)
        let grads22 = try session22.accumulatedGradients()
        let fc1Grad22 = grads22["time.fc1.weight"]!.values.map(abs).max() ?? 0
        let decTimeGrad22 = grads22["decoder.0.time.weight"]!.values.map(abs).max() ?? 0
        XCTAssertGreaterThan(decTimeGrad22, 1e-5, "v2.2 AdaGN projection must receive gradients (got \(decTimeGrad22))")
        XCTAssertGreaterThan(fc1Grad22, 1e-5, "v2.2 Time MLP must receive gradients after AdaGN wakes (got \(fc1Grad22))")
        _ = try session22.applyGradients(learningRate: 5e-3)

        for _ in 0..<25 {
            _ = try session22.trainStep(input: batchInput, target: batchTarget, batchSize: 2, height: side, width: side, learningRate: 5e-3)
        }
        let vLow22 = try session22.predict(input: makeInput(0.1), batchSize: 1, height: side, width: side)
        let vHigh22 = try session22.predict(input: makeInput(0.9), batchSize: 1, height: side, width: side)
        let diff22 = zip(vLow22, vHigh22).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(diff22, 0.2, "v2.2 timestep embeddings must drive distinct velocity predictions for t=0.1 vs t=0.9 (got \(diff22))")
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
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV22Identifier, 4, 3),
            (.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV24Identifier, 4, 3),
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
            print(String(format: "[FlowV2-1024-W48] %@ (%@): %.3f s/step", product.rawValue, identifier, perStep))
        }
    }

    func testFlowV21SingleStepLearnsStructuredPatternNotStatic() throws {
        try requireGPU()
        let arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV21Identifier)
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 1.0,
            gradientClipPolicy: "fixed", scalarLoss: .flowVelocityMSEV2, emaDecay: 0.95)
        let session = try NativeTrainingSession(architecture: arch, options: options, seed: 13)
        let side = 128, area = side * side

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

        let alpha: Float = 3.0
        let tMax: Float = 0.95
        let uMax = (alpha * tMax) / (1.0 - tMax + alpha * tMax)
        var firstLosses: [Double] = []
        var lateLosses: [Double] = []
        let totalSteps = 100
        for step in 0..<totalSteps {
            let x0 = gaussian(3 * area)
            let u = 0.001 + (Float(step % 10) + 0.5) / 10.0 * (uMax - 0.001)
            let t = min(tMax, u / (u + alpha * (1.0 - u)))
            var input = [Float](repeating: t, count: 4 * area)
            var target = [Float](repeating: 0, count: 3 * area)
            for i in 0..<(3 * area) {
                let v = clean[i] - x0[i]
                input[i] = x0[i] + t * v
                target[i] = v
            }
            let result = try session.trainStep(input: input, target: target, batchSize: 1, height: side, width: side, learningRate: 1e-3)
            XCTAssertTrue(result.loss.isFinite && result.gradientNorm.isFinite)
            if step < 10 { firstLosses.append(result.loss) }
            if step >= totalSteps - 10 { lateLosses.append(result.loss) }
        }

        let initialMean = firstLosses.reduce(0, +) / Double(firstLosses.count)
        let finalMean = lateLosses.reduce(0, +) / Double(lateLosses.count)
        XCTAssertLessThan(finalMean, 0.35, "Flow v2.1 single-step loss must drop sharply below static baseline (got \(finalMean))")
        XCTAssertLessThan(finalMean, initialMean * 0.5, "Flow v2.1 loss must decrease substantially (init=\(initialMean), final=\(finalMean))")

        func neighborCorrelationX(_ values: [Float]) -> Double {
            var xs: [Double] = [], ys: [Double] = []
            xs.reserveCapacity(area)
            ys.reserveCapacity(area)
            for y in 0..<side {
                for x in 0..<(side - 1) {
                    xs.append(Double(values[y * side + x]))
                    ys.append(Double(values[y * side + x + 1]))
                }
            }
            let mx = xs.reduce(0, +) / Double(xs.count)
            let my = ys.reduce(0, +) / Double(ys.count)
            var num = 0.0, dx2 = 0.0, dy2 = 0.0
            for i in xs.indices {
                let a = xs[i] - mx, b = ys[i] - my
                num += a * b; dx2 += a * a; dy2 += b * b
            }
            return num / max(1e-12, sqrt(dx2 * dy2))
        }

        for steps in [32, 100] {
            var x = gaussian(3 * area)
            var grid = [Float](repeating: 0, count: steps + 1)
            grid[0] = 0
            grid[steps] = 1
            let rawLastU = Float(steps - 1) / Float(steps)
            let scaleToUMax = rawLastU > uMax
            for i in 1..<steps {
                let u = scaleToUMax ? (Float(i) / Float(steps - 1)) * uMax : Float(i) / Float(steps)
                grid[i] = min(tMax, u / (u + alpha * (1.0 - u)))
            }
            for i in 0..<steps {
                let t0 = grid[i]
                let t1 = grid[i + 1]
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
            let minVal = x.min() ?? 0
            let maxVal = x.max() ?? 0
            XCTAssertGreaterThanOrEqual(minVal, -1.5, "Generated sample at \(steps) steps must stay bounded (min=\(minVal))")
            XCTAssertLessThanOrEqual(maxVal, 1.5, "Generated sample at \(steps) steps must stay bounded (max=\(maxVal))")
            let meanVal = x.reduce(0, +) / Float(x.count)
            let variance = x.reduce(0) { $0 + ($1 - meanVal) * ($1 - meanVal) } / Float(x.count)
            XCTAssertGreaterThan(variance, 0.01, "Generated sample at \(steps) steps must preserve non-trivial variation")
            let corr = neighborCorrelationX(x)
            XCTAssertGreaterThan(corr, 0.6, "Generated sample at \(steps) steps must show spatial structure, not static (corr=\(corr))")
        }
    }

    func testFlowV22SingleStepUnclippedLearnsSharpStructuredPattern() throws {
        try requireGPU()
        let arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue, width: 16, blocks: 1,
            identifier: NativeArchitecture.diffuseFlowUNetV22Identifier)
        // Intentionally test with gradient clipping OFF to verify v2.2 has no 1/(1-t) gradient spikes
        let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0, gradientClipNorm: 0,
            gradientClipPolicy: "off", scalarLoss: .flowVelocityMSEV2, emaDecay: 0.95)
        let session = try NativeTrainingSession(architecture: arch, options: options, seed: 13)
        let side = 128, area = side * side

        // Staggered running-bond brick grid so mortar hits all four x%4 phases equally
        var clean = [Float](repeating: 0, count: 3 * area)
        for y in 0..<side {
            let row = y / 16
            let mortarY = (y % 16) < 3
            for x in 0..<side {
                let offset = row * 13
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

        let alpha: Float = 2.0
        var firstLosses: [Double] = []
        var lateLosses: [Double] = []
        var maxGradNorm: Double = 0
        let totalSteps = 260
        for step in 0..<totalSteps {
            let x0 = gaussian(3 * area)
            let p = 0.02 + (Float(step % 10) + 0.5) / 10.0 * 0.96
            // Logit of p approximates inverse normal CDF shape, shifted by alpha
            let z = log(p / (1.0 - p))
            let u = 1.0 / (1.0 + exp(-z))
            let t = max(0.001, min(0.999, u / (u + alpha * (1.0 - u))))
            var input = [Float](repeating: t, count: 4 * area)
            var target = [Float](repeating: 0, count: 3 * area)
            for i in 0..<(3 * area) {
                let v = clean[i] - x0[i]
                input[i] = x0[i] + t * v
                target[i] = v
            }
            let result = try session.trainStep(input: input, target: target, batchSize: 1, height: side, width: side, learningRate: 1e-3)
            XCTAssertTrue(result.loss.isFinite && result.gradientNorm.isFinite)
            maxGradNorm = max(maxGradNorm, result.gradientNorm)
            if step < 10 { firstLosses.append(result.loss) }
            if step >= totalSteps - 20 { lateLosses.append(result.loss) }
        }

        XCTAssertLessThan(maxGradNorm, 25.0, "Unclipped v2.2 training must remain smooth without gradient spikes (max=\(maxGradNorm))")
        let initialMean = firstLosses.reduce(0, +) / Double(firstLosses.count)
        let finalMean = lateLosses.reduce(0, +) / Double(lateLosses.count)
        XCTAssertLessThan(finalMean, 0.35, "Flow v2.2 single-step loss must drop sharply (got \(finalMean))")
        XCTAssertLessThan(finalMean, initialMean * 0.5, "Flow v2.2 loss must decrease substantially (init=\(initialMean), final=\(finalMean))")

        let steps = 32
        var x = gaussian(3 * area)
        var grid = [Float](repeating: 0, count: steps + 1)
        grid[0] = 0
        grid[steps] = 1
        for i in 1..<steps {
            let u = Float(i) / Float(steps)
            grid[i] = u / (u + alpha * (1.0 - u))
        }
        for i in 0..<steps {
            let t0 = grid[i]
            let t1 = grid[i + 1]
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
        XCTAssertGreaterThanOrEqual(x.min() ?? 0, -1.5)
        XCTAssertLessThanOrEqual(x.max() ?? 0, 1.5)

        var xs: [Double] = [], ys: [Double] = []
        var mod4Sums = [Double](repeating: 0, count: 4)
        var mod4Counts = [Int](repeating: 0, count: 4)
        for y in 0..<side {
            for px in 0..<(side - 1) {
                let a = Double(x[y * side + px]), b = Double(x[y * side + px + 1])
                xs.append(a); ys.append(b)
                mod4Sums[px % 4] += abs(b - a)
                mod4Counts[px % 4] += 1
            }
        }
        let mx = xs.reduce(0, +) / Double(xs.count)
        let my = ys.reduce(0, +) / Double(ys.count)
        var num = 0.0, dx2 = 0.0, dy2 = 0.0
        for i in xs.indices {
            let da = xs[i] - mx, db = ys[i] - my
            num += da * db; dx2 += da * da; dy2 += db * db
        }
        let corr = num / max(1e-12, sqrt(dx2 * dy2))
        XCTAssertGreaterThan(corr, 0.6, "v2.2 generated sample must show spatial structure (corr=\(corr))")
        let mod4Means = (0..<4).map { mod4Sums[$0] / Double(mod4Counts[$0]) }
        let blockingRatio = (mod4Means.max() ?? 1) / max(1e-6, mod4Means.min() ?? 1)
        XCTAssertLessThan(blockingRatio, 1.5, "v2.2 must not exhibit 4px patch boundary blocking (mod4Means=\(mod4Means), ratio=\(blockingRatio))")
    }

    func testCircularWrapEquivarianceAndRefinerStep0IdentityForFlowV23() throws {
        try requireGPU()
        func rollNCHW(_ tensor: [Float], channels: Int, height: Int, width: Int, dx: Int, dy: Int) -> [Float] {
            let area = height * width
            var out = [Float](repeating: 0, count: channels * area)
            for c in 0..<channels {
                for y in 0..<height {
                    let sy = (y - dy % height + height) % height
                    for x in 0..<width {
                        let sx = (x - dx % width + width) % width
                        out[c * area + y * width + x] = tensor[c * area + sy * width + sx]
                    }
                }
            }
            return out
        }
        let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
        for (product, id, side, dx, dy) in [
            (NativeModelProduct.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV23Identifier, 128, 64, 64),
            (NativeModelProduct.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV23Identifier, 32, 16, 16),
            (NativeModelProduct.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV23Identifier, 32, 16, 16)
        ] {
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 16, blocks: 1, identifier: id)
            let weights = perturbedWeights(architecture: arch, seed: 707)
            let session = try NativeTrainingSession(architecture: arch, options: options, seed: 1, weights: weights)

            let inChannels = arch.product.inputChannels
            let area = side * side
            var input = [Float](repeating: 0, count: inChannels * area)
            for c in 0..<(inChannels - 1) {
                for p in 0..<area {
                    input[c * area + p] = sin(Float(p * (c + 1)) * 0.05) * 0.8
                }
            }
            for p in 0..<area {
                input[(inChannels - 1) * area + p] = 0.41
            }

            let direct = try session.predict(input: input, batchSize: 1, height: side, width: side)
            var rolledIn = rollNCHW(input, channels: inChannels - 1, height: side, width: side, dx: dx, dy: dy)
            rolledIn.append(contentsOf: [Float](repeating: 0.41, count: area))
            let fromRolled = try session.predict(input: rolledIn, batchSize: 1, height: side, width: side)
            let expectedRolled = rollNCHW(direct, channels: arch.outputChannels, height: side, width: side, dx: dx, dy: dy)
            let maxDiff = zip(fromRolled, expectedRolled).map { abs($0 - $1) }.max() ?? 1
            XCTAssertLessThan(maxDiff, 1e-4, "Toroidal wrap equivariance failed for \(id) (maxDiff=\(maxDiff))")
        }

        // Verify v2.3 Refiner analytic step-0 identity: at F = 0 and t = 0, x0 + v_pred == cond
        let refArch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseCascadeRefinerV2.rawValue,
                                             width: 16, blocks: 1,
                                             identifier: NativeArchitecture.diffuseCascadeRefinerV23Identifier)
        let refSession = try NativeTrainingSession(architecture: refArch, options: options, seed: 55)
        let side = 32, area = side * side
        var x0 = [Float](repeating: 0, count: 3 * area)
        var cond = [Float](repeating: 0, count: 3 * area)
        for i in 0..<(3 * area) {
            x0[i] = sin(Float(i) * 0.13)
            cond[i] = cos(Float(i) * 0.07) * 0.6
        }
        let refInput = x0 + cond + [Float](repeating: 0, count: area)
        let vPred = try refSession.predict(input: refInput, batchSize: 1, height: side, width: side)
        let reconstructed = zip(x0, vPred).map(+)
        let condErr = zip(reconstructed, cond).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(condErr, 1e-5, "v2.3 Refiner step-0 identity x0 + v(t=0) must equal cond (err=\(condErr))")
    }

    func testFlowV23SingleStepUnclippedLearnsStructuredBricksAndRowCoherence() throws {
        try requireGPU()
        let arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue,
                                          width: 16, blocks: 1,
                                          identifier: NativeArchitecture.diffuseFlowUNetV23Identifier)
        let options = try NativeTrainingOptions(
            optimizer: "adamw", weightDecay: 0.01, beta1: 0.9, beta2: 0.999,
            gradientClipNorm: 0, gradientClipPolicy: "off",
            scalarLoss: .flowVelocityMSEV2, excludeNormAndBiasFromWeightDecay: true, emaDecay: 0.99
        )
        let session = try NativeTrainingSession(architecture: arch, options: options, seed: 101)

        let side = 64
        let area = side * side
        // Running-bond masonry pattern (brick interior + horizontal/vertical mortar courses)
        var clean = [Float](repeating: 0, count: 3 * area)
        for y in 0..<side {
            let course = y / 16
            let yInCourse = y % 16
            let shiftX = (course % 2 == 1) ? 16 : 0
            for x in 0..<side {
                let xInBrick = (x + shiftX) % 32
                let isMortar = yInCourse < 2 || xInBrick < 2
                let r: Float = isMortar ? 0.35 : 0.72
                let g: Float = isMortar ? 0.30 : -0.32
                let b: Float = isMortar ? 0.24 : -0.45
                clean[0 * area + y * side + x] = r
                clean[1 * area + y * side + x] = g
                clean[2 * area + y * side + x] = b
            }
        }

        var rng = NativeRandom(state: 9001)
        func nextUnit() -> Float {
            Float(rng.next() >> 40) / 16_777_216.0
        }
        func normalNoise(count: Int) -> [Float] {
            var out = [Float](repeating: 0, count: count)
            var idx = 0
            while idx < count {
                let u1 = max(1e-7, nextUnit())
                let u2 = nextUnit()
                let mag = sqrt(-2.0 * log(u1))
                let z0 = mag * cos(2 * .pi * u2)
                let z1 = mag * sin(2 * .pi * u2)
                out[idx] = z0
                if idx + 1 < count { out[idx + 1] = z1 }
                idx += 2
            }
            return out
        }

        var initialLosses: [Double] = []
        var finalLosses: [Double] = []
        var maxGradNorm = 0.0
        let totalSteps = 240
        for step in 0..<totalSteps {
            let u = max(0.01, min(0.99, (Float(step % 14) + nextUnit()) / 14.0))
            let t = u / (u + 1.5 * (1 - u))
            let x0 = normalNoise(count: 3 * area)
            var xt = [Float](repeating: 0, count: 4 * area)
            var vTarget = [Float](repeating: 0, count: 3 * area)
            for i in 0..<(3 * area) {
                xt[i] = x0[i] + t * (clean[i] - x0[i])
                vTarget[i] = clean[i] - x0[i]
            }
            for p in 0..<area { xt[3 * area + p] = t }

            let result = try session.trainStep(input: xt, target: vTarget,
                                               batchSize: 1, height: side, width: side, learningRate: 1e-3)
            XCTAssertTrue(result.loss.isFinite && result.gradientNorm.isFinite)
            maxGradNorm = max(maxGradNorm, result.gradientNorm)
            if step < 10 { initialLosses.append(result.loss) }
            if step >= totalSteps - 20 { finalLosses.append(result.loss) }
        }

        let initialMean = initialLosses.reduce(0, +) / Double(initialLosses.count)
        let finalMean = finalLosses.reduce(0, +) / Double(finalLosses.count)
        XCTAssertLessThan(maxGradNorm, 25.0, "Unclipped v2.3 training must remain smooth (maxGradNorm=\(maxGradNorm))")
        XCTAssertLessThan(finalMean, 0.35, "Flow v2.3 single-step loss must drop sharply (got \(finalMean))")
        XCTAssertLessThan(finalMean, initialMean * 0.5, "Flow v2.3 loss must decrease sharply (init=\(initialMean), final=\(finalMean))")

        // Generate 16-step Heun sample using EMA weights
        var x = normalNoise(count: 3 * area)
        let steps = 16
        for i in 0..<steps {
            let u0 = Float(i) / Float(steps)
            let u1 = Float(i + 1) / Float(steps)
            let t0 = u0 / (u0 + 1.5 * (1 - u0))
            let t1 = i + 1 == steps ? 1.0 : u1 / (u1 + 1.5 * (1 - u1))
            let dt = t1 - t0
            let v0 = try session.predict(input: x + [Float](repeating: t0, count: area),
                                         batchSize: 1, height: side, width: side, useEMA: true)
            let xE = zip(x, v0).map { $0 + dt * $1 }
            if i + 1 < steps {
                let v1 = try session.predict(input: xE + [Float](repeating: t1, count: area),
                                             batchSize: 1, height: side, width: side, useEMA: true)
                for j in x.indices { x[j] += 0.5 * dt * (v0[j] + v1[j]) }
            } else {
                x = xE
            }
        }
        XCTAssertTrue(x.allSatisfy(\.isFinite))
        // Horizontal course signal vs vertical signal in red-green difference: bricks run horizontally
        let rg = (0..<area).map { x[0 * area + $0] - x[1 * area + $0] }
        let rgMin = rg.min() ?? 0
        let rgMax = rg.max() ?? 0
        XCTAssertGreaterThan(rgMax - rgMin, 0.25, "v2.3 sample must separate brick faces from mortar (span=\(rgMax - rgMin))")
    }

    func testCircularWrapEquivarianceAndRefinerStep0IdentityForFlowV24() throws {
        try requireGPU()
        func rollNCHW(_ tensor: [Float], channels: Int, height: Int, width: Int, dx: Int, dy: Int) -> [Float] {
            let area = height * width
            var out = [Float](repeating: 0, count: channels * area)
            for c in 0..<channels {
                for y in 0..<height {
                    let sy = (y - dy % height + height) % height
                    for x in 0..<width {
                        let sx = (x - dx % width + width) % width
                        out[c * area + y * width + x] = tensor[c * area + sy * width + sx]
                    }
                }
            }
            return out
        }
        let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
        for (product, id, side, dx, dy) in [
            (NativeModelProduct.diffuseFlowV2, NativeArchitecture.diffuseFlowUNetV24Identifier, 128, 64, 64),
            (NativeModelProduct.diffuseFlowV2, NativeArchitecture.diffuseCascadeBaseV24Identifier, 32, 16, 16),
            (NativeModelProduct.diffuseCascadeRefinerV2, NativeArchitecture.diffuseCascadeRefinerV24Identifier, 32, 16, 16)
        ] {
            let arch = try NativeArchitecture(mapKind: product.rawValue, width: 16, blocks: 1, identifier: id)
            let weights = perturbedWeights(architecture: arch, seed: 808)
            let session = try NativeTrainingSession(architecture: arch, options: options, seed: 1, weights: weights)

            let inChannels = arch.product.inputChannels
            let area = side * side
            var input = [Float](repeating: 0, count: inChannels * area)
            for c in 0..<(inChannels - 1) {
                for p in 0..<area {
                    input[c * area + p] = sin(Float(p * (c + 1)) * 0.05) * 0.8
                }
            }
            for p in 0..<area {
                input[(inChannels - 1) * area + p] = 0.41
            }

            let direct = try session.predict(input: input, batchSize: 1, height: side, width: side)
            var rolledIn = rollNCHW(input, channels: inChannels - 1, height: side, width: side, dx: dx, dy: dy)
            rolledIn.append(contentsOf: [Float](repeating: 0.41, count: area))
            let fromRolled = try session.predict(input: rolledIn, batchSize: 1, height: side, width: side)
            let expectedRolled = rollNCHW(direct, channels: arch.outputChannels, height: side, width: side, dx: dx, dy: dy)
            let maxDiff = zip(fromRolled, expectedRolled).map { abs($0 - $1) }.max() ?? 1
            XCTAssertLessThan(maxDiff, 1e-4, "Toroidal wrap equivariance failed for \(id) (maxDiff=\(maxDiff))")
        }

        // Verify v2.4 Refiner analytic step-0 identity: at F = 0 and t = 0, x0 + v_pred == cond
        let refArch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseCascadeRefinerV2.rawValue,
                                             width: 16, blocks: 1,
                                             identifier: NativeArchitecture.diffuseCascadeRefinerV24Identifier)
        let refSession = try NativeTrainingSession(architecture: refArch, options: options, seed: 55)
        let side = 32, area = side * side
        var x0 = [Float](repeating: 0, count: 3 * area)
        var cond = [Float](repeating: 0, count: 3 * area)
        for i in 0..<(3 * area) {
            x0[i] = sin(Float(i) * 0.13)
            cond[i] = cos(Float(i) * 0.07) * 0.6
        }
        let refInput = x0 + cond + [Float](repeating: 0, count: area)
        let vPred = try refSession.predict(input: refInput, batchSize: 1, height: side, width: side)
        let reconstructed = zip(x0, vPred).map(+)
        let condErr = zip(reconstructed, cond).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(condErr, 1e-5, "v2.4 Refiner step-0 identity x0 + v(t=0) must equal cond (err=\(condErr))")
    }

    func testFlowV24SingleStepUnclippedLearnsRunningBondVerticalAndHorizontalJoints() throws {
        try requireGPU()
        let arch = try NativeArchitecture(mapKind: NativeModelProduct.diffuseFlowV2.rawValue,
                                          width: 16, blocks: 1,
                                          identifier: NativeArchitecture.diffuseFlowUNetV24Identifier)
        let options = try NativeTrainingOptions(
            optimizer: "adamw", weightDecay: 0.01, beta1: 0.9, beta2: 0.999,
            gradientClipNorm: 0, gradientClipPolicy: "off",
            scalarLoss: .flowVelocityMSEV2, excludeNormAndBiasFromWeightDecay: true, emaDecay: 0.99
        )
        let session = try NativeTrainingSession(architecture: arch, options: options, seed: 101)

        let side = 64
        let area = side * side
        var clean = [Float](repeating: 0, count: 3 * area)
        for y in 0..<side {
            let course = y / 16
            let yInCourse = y % 16
            let shiftX = (course % 2 == 1) ? 16 : 0
            for x in 0..<side {
                let xInBrick = (x + shiftX) % 32
                let isMortar = yInCourse < 2 || xInBrick < 2
                clean[0 * area + y * side + x] = isMortar ? 0.35 : 0.72
                clean[1 * area + y * side + x] = isMortar ? 0.30 : -0.32
                clean[2 * area + y * side + x] = isMortar ? 0.24 : -0.45
            }
        }

        var rng = NativeRandom(state: 9001)
        func nextUnit() -> Float {
            Float(rng.next() >> 40) / 16_777_216.0
        }
        func normalNoise(count: Int) -> [Float] {
            var out = [Float](repeating: 0, count: count)
            var idx = 0
            while idx < count {
                let u1 = max(1e-7, nextUnit())
                let u2 = nextUnit()
                let mag = sqrt(-2.0 * log(u1))
                out[idx] = mag * cos(2 * .pi * u2)
                if idx + 1 < count { out[idx + 1] = mag * sin(2 * .pi * u2) }
                idx += 2
            }
            return out
        }

        var initialLosses: [Double] = []
        var finalLosses: [Double] = []
        var maxGradNorm = 0.0
        let totalSteps = 240
        for step in 0..<totalSteps {
            let u = max(0.01, min(0.99, (Float(step % 14) + nextUnit()) / 14.0))
            let t = u / (u + 1.5 * (1 - u))
            let x0 = normalNoise(count: 3 * area)
            var xt = [Float](repeating: 0, count: 4 * area)
            var vTarget = [Float](repeating: 0, count: 3 * area)
            for i in 0..<(3 * area) {
                xt[i] = x0[i] + t * (clean[i] - x0[i])
                vTarget[i] = clean[i] - x0[i]
            }
            for p in 0..<area { xt[3 * area + p] = t }

            let result = try session.trainStep(input: xt, target: vTarget,
                                               batchSize: 1, height: side, width: side, learningRate: 1e-3)
            XCTAssertTrue(result.loss.isFinite && result.gradientNorm.isFinite)
            maxGradNorm = max(maxGradNorm, result.gradientNorm)
            if step < 10 { initialLosses.append(result.loss) }
            if step >= totalSteps - 20 { finalLosses.append(result.loss) }
        }

        let initialMean = initialLosses.reduce(0, +) / Double(initialLosses.count)
        let finalMean = finalLosses.reduce(0, +) / Double(finalLosses.count)
        XCTAssertLessThan(maxGradNorm, 25.0, "Unclipped v2.4 training must remain smooth (maxGradNorm=\(maxGradNorm))")
        XCTAssertLessThan(finalMean, 0.45, "Flow v2.4 single-step loss must drop sharply (got \(finalMean))")
        XCTAssertLessThan(finalMean, initialMean * 0.5, "Flow v2.4 loss must decrease sharply (init=\(initialMean), final=\(finalMean))")

        var x = normalNoise(count: 3 * area)
        let steps = 16
        for i in 0..<steps {
            let u0 = Float(i) / Float(steps)
            let u1 = Float(i + 1) / Float(steps)
            let t0 = u0 / (u0 + 1.5 * (1 - u0))
            let t1 = i + 1 == steps ? 1.0 : u1 / (u1 + 1.5 * (1 - u1))
            let dt = t1 - t0
            let v0 = try session.predict(input: x + [Float](repeating: t0, count: area),
                                         batchSize: 1, height: side, width: side, useEMA: true)
            let xE = zip(x, v0).map { $0 + dt * $1 }
            if i + 1 < steps {
                let v1 = try session.predict(input: xE + [Float](repeating: t1, count: area),
                                             batchSize: 1, height: side, width: side, useEMA: true)
                for j in x.indices { x[j] += 0.5 * dt * (v0[j] + v1[j]) }
            } else {
                x = xE
            }
        }
        XCTAssertTrue(x.allSatisfy(\.isFinite))
        let rg = (0..<area).map { x[0 * area + $0] - x[1 * area + $0] }
        let rgMin = rg.min() ?? 0
        let rgMax = rg.max() ?? 0
        XCTAssertGreaterThan(rgMax - rgMin, 0.25, "v2.4 sample must separate brick faces from mortar (span=\(rgMax - rgMin))")

        // Verify horizontal course modulation (row means vary between mortar beds and brick faces)
        // AND vertical head-joint variation within course interiors.
        let rowMeans = (0..<side).map { y in
            (0..<side).reduce(Float(0)) { $0 + rg[y * side + $1] } / Float(side)
        }
        let rowSpan = (rowMeans.max() ?? 0) - (rowMeans.min() ?? 0)
        XCTAssertGreaterThan(rowSpan, 0.10, "v2.4 sample must separate horizontal mortar beds from brick courses (rowSpan=\(rowSpan))")

        var courseInteriorSpans: [Float] = []
        for course in 0..<4 {
            let yStart = course * 16 + 4
            let yEnd = course * 16 + 14
            let colMeans = (0..<side).map { col in
                (yStart..<yEnd).reduce(Float(0)) { $0 + rg[$1 * side + col] } / Float(yEnd - yStart)
            }
            courseInteriorSpans.append((colMeans.max() ?? 0) - (colMeans.min() ?? 0))
        }
        let meanCourseColSpan = courseInteriorSpans.reduce(0, +) / Float(courseInteriorSpans.count)
        XCTAssertGreaterThan(meanCourseColSpan, 0.10, "v2.4 sample must preserve vertical head-joint variation within brick courses (colSpan=\(meanCourseColSpan))")
    }

    func testStableSoftMaxLastAxisMatchesMPSGraphForwardAndGradients() throws {
        try requireGPU()
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Apple GPU command queue is unavailable.")
        }

        let cases: [(shape: [Int], scale: Float, offset: Float, tiedMax: Bool)] = [
            ([4, 16, 32, 32], 5.0, 0.0, false),
            ([1, 4, 64, 64], 10.0, 500.0, false),
            ([1, 4, 64, 64], 10.0, -500.0, false),
            ([2, 3, 7, 13], 5.0, 0.0, false),
            ([4, 8, 16, 16], 5.0, 100.0, true)
        ]

        var rng = NativeRandom(state: 98765)
        func nextSignedUnit() -> Float {
            Float(Int64(bitPattern: rng.next()) >> 40) / Float(1 << 23)
        }

        for testCase in cases {
            let shape = testCase.shape
            let nsShape = shape.map(NSNumber.init(value:))
            let axes = (0..<shape.count).map(NSNumber.init(value:))
            let count = shape.reduce(1, *)
            var xValues = (0..<count).map { _ in nextSignedUnit() * testCase.scale + testCase.offset }
            if testCase.tiedMax, let cols = shape.last, cols >= 2 {
                let rows = count / cols
                for row in 0..<rows {
                    let tiedValue = testCase.offset + testCase.scale * 2
                    xValues[row * cols] = tiedValue
                    xValues[row * cols + 1] = tiedValue
                }
            }
            let weightValues = (0..<count).map { _ in nextSignedUnit() * 0.5 }

            func evaluate(_ buildSoftmax: (MPSGraph, MPSGraphTensor) -> MPSGraphTensor) throws -> (forward: [Float], grad: [Float]) {
                try autoreleasepool {
                    let graph = MPSGraph()
                    let x = graph.placeholder(shape: nsShape, dataType: .float32, name: "x")
                    let weight = graph.placeholder(shape: nsShape, dataType: .float32, name: "w")
                    let y = buildSoftmax(graph, x)
                    let loss = graph.reductionSum(with: graph.multiplication(y, weight, name: nil), axes: axes, name: nil)
                    let gx = graph.gradients(of: loss, with: [x], name: nil)[x]!

                    let bx = xValues.withUnsafeBytes {
                        device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                    }
                    let bw = weightValues.withUnsafeBytes {
                        device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                    }
                    let by = device.makeBuffer(length: count * MemoryLayout<Float>.size, options: .storageModeShared)
                    let bgx = device.makeBuffer(length: count * MemoryLayout<Float>.size, options: .storageModeShared)
                    let rawCmd = queue.makeCommandBuffer()
                    guard let bx, let bw, let by, let bgx, let rawCmd else {
                        throw NativeTrainingError.unavailable("Could not allocate Metal test buffers.")
                    }
                    let cmd = MPSCommandBuffer(commandBuffer: rawCmd)
                    graph.encode(
                        to: cmd,
                        feeds: [
                            x: MPSGraphTensorData(bx, shape: nsShape, dataType: .float32),
                            weight: MPSGraphTensorData(bw, shape: nsShape, dataType: .float32)
                        ],
                        targetOperations: nil,
                        resultsDictionary: [
                            y: MPSGraphTensorData(by, shape: nsShape, dataType: .float32),
                            gx: MPSGraphTensorData(bgx, shape: nsShape, dataType: .float32)
                        ],
                        executionDescriptor: nil
                    )
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    let forward = Array(UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float.self), count: count))
                    let grad = Array(UnsafeBufferPointer(start: bgx.contents().assumingMemoryBound(to: Float.self), count: count))
                    return (forward, grad)
                }
            }

            let reference = try evaluate { graph, x in graph.softMax(with: x, axis: -1, name: nil) }
            let candidate = try evaluate { graph, x in graph.stableSoftMaxLastAxis(x) }
            XCTAssertTrue(candidate.forward.allSatisfy(\.isFinite), "Non-finite forward output for shape \(shape)")
            XCTAssertTrue(candidate.grad.allSatisfy(\.isFinite), "Non-finite gradient for shape \(shape)")

            let maxForwardDiff = zip(reference.forward, candidate.forward).map { abs($0 - $1) }.max() ?? 1
            let maxGradDiff = zip(reference.grad, candidate.grad).map { abs($0 - $1) }.max() ?? 1
            XCTAssertLessThan(maxForwardDiff, 1e-5, "Forward mismatch for shape \(shape): \(maxForwardDiff)")
            XCTAssertLessThan(maxGradDiff, 1e-5, "Gradient mismatch for shape \(shape): \(maxGradDiff)")
        }
    }
}
