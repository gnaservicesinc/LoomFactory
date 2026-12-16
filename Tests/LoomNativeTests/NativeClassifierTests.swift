import CoreML
import XCTest
@testable import LoomNative

final class NativeClassifierTests: XCTestCase {
    func testLearnsNativeSizeDetailAndExportsMatchingProbabilities() throws {
        XCTAssertThrowsError(try NativeClassifier(size: 256, width: 8, labels: ["Fine", "Coarse"]))
        let model = try NativeClassifier(size: 1024, width: 16, labels: ["Fine", "Coarse"])
        let session = try NativeClassifierSession(model: model, seed: 42, weightDecay: 0.01)
        let initial = session.weights()
        func pattern(_ spacing: Int, width: Int, height: Int) -> [Float] {
            (0..<(3 * width * height)).map { ($0 % width / spacing).isMultiple(of: 2) ? 0.85 : 0.95 }
        }
        let batch = [1, 2].map { pattern($0, width: 1024, height: 1024) }
        for _ in 0..<12 {
            for i in 0..<2 {
                _ = try session.run(rgb: batch[i], width: 1024, height: 1024, label: i, batchCount: 2)
            }
            try session.apply(learningRate: 0.002)
        }
        XCTAssertNotEqual(initial["stage0.weight"], session.weights()["stage0.weight"])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.export(weights: session.weights(), to: url)
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let native = try MLModel(contentsOf: compiled, configuration: config)
        XCTAssertEqual(native.modelDescription.classLabels as? [String], model.labels)
        for i in 0..<2 {
            let width = 1024, height = i == 0 ? 1024 : 1057
            let pixels = pattern(i + 1, width: width, height: height)
            let expected = try session.run(rgb: pixels, width: width, height: height).probabilities
            XCTAssertGreaterThan(expected[i], 0.5)
            let input = try MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: .float32)
            pixels.withUnsafeBytes { input.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let result = try native.prediction(from: MLDictionaryFeatureProvider(dictionary: ["native_rgb": MLFeatureValue(multiArray: input)]))
            let scores = try XCTUnwrap(result.featureValue(for: "probabilities")?.dictionaryValue)
            for (index, label) in model.labels.enumerated() {
                XCTAssertEqual(try XCTUnwrap(scores[label]?.floatValue), expected[index], accuracy: 0.002)
            }
        }
        XCTAssertEqual(session.updates, 12)
    }
}
