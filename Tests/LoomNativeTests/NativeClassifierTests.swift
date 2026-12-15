import CoreML
import CoreVideo
import XCTest
@testable import LoomNative

final class NativeClassifierTests: XCTestCase {
    func testLearnsAndExportsMatchingProbabilities() throws {
        let network = try NativeClassifier(size: 64, width: 8, labels: ["Red", "Blue"])
        let session = try NativeClassifierSession(model: network, seed: 42, weightDecay: 0.01)
        let area = 64 * 64
        let high = [Float](repeating: 1, count: area)
        let low = [Float](repeating: 0, count: area)
        let red = high + low + low
        let blue = low + low + high
        let batch = red + blue
        let initial = session.weights()
        var losses = [Double]()
        for _ in 0..<12 {
            let result = try session.run(inputs: batch, targets: [1, 0, 0, 1], learningRate: 0.003)
            losses.append(try XCTUnwrap(result.loss))
        }
        XCTAssertLessThan(losses.last!, losses.first!)
        XCTAssertNotEqual(initial["stage0.weight"], session.weights()["stage0.weight"])
        let predictions = try session.run(inputs: batch).probabilities
        XCTAssertGreaterThan(predictions[0], 0.5)
        XCTAssertGreaterThan(predictions[3], 0.5)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        try network.export(weights: session.weights(), to: url)
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let native = try MLModel(contentsOf: compiled, configuration: config)
        XCTAssertEqual(native.modelDescription.classLabels as? [String], network.labels)
        var buffer: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(nil, 64, 64, kCVPixelFormatType_32BGRA, nil, &buffer), kCVReturnSuccess)
        let image = try XCTUnwrap(buffer)
        CVPixelBufferLockBaseAddress(image, [])
        let pixels = CVPixelBufferGetBaseAddress(image)!.assumingMemoryBound(to: UInt8.self)
        var rgb = [Float](repeating: 0, count: area * 3)
        for i in 0..<area {
            let offset = i / 64 * CVPixelBufferGetBytesPerRow(image) + (i % 64) * 4
            pixels[offset + 3] = 255
            for c in 0..<3 {
                let byte = UInt8((i * 37 + c * 67) % 256)
                pixels[offset + 2 - c] = byte
                rgb[c * area + i] = Float(byte) / 255
            }
        }
        CVPixelBufferUnlockBaseAddress(image, [])
        let expected = try session.run(inputs: rgb).probabilities
        let result = try native.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: image)]))
        let probabilities = try XCTUnwrap(result.featureValue(for: "probabilities")?.dictionaryValue)
        for (index, label) in network.labels.enumerated() {
            XCTAssertEqual(try XCTUnwrap(probabilities[label]?.floatValue), expected[index], accuracy: 0.002)
        }
        XCTAssertEqual(session.updates, 12)
    }
}
