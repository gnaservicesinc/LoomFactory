import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import LoomNative

final class NativeImageCacheTests: XCTestCase {
    func testRunPoliciesExposeTheirAdmittedBudgetAndNeverLoadAtConstruction() {
        let gib = 1024 * 1024 * 1024
        let stream = NativeImageCache(policy: .stream, physicalMemory: UInt64(64 * gib))
        XCTAssertEqual(stream.effectiveByteLimit, 0)
        XCTAssertEqual(stream.retainedByteCount, 0)
        let explicit = NativeImageCache(policy: .bounded(byteLimit: 48 * gib), physicalMemory: UInt64(64 * gib))
        XCTAssertEqual(explicit.effectiveByteLimit, 48 * gib, "Explicit limits above half of RAM must be honored without clamping")
        XCTAssertEqual(explicit.retainedByteCount, 0, "A cache must not preload the corpus before the first batch")
        let maxRequested = NativeImageCache(policy: .bounded(byteLimit: Int.max), physicalMemory: UInt64(32 * gib))
        XCTAssertEqual(maxRequested.effectiveByteLimit, Int.max)
        let negative = NativeImageCache(policy: .bounded(byteLimit: -1), physicalMemory: UInt64(64 * gib))
        XCTAssertEqual(negative.effectiveByteLimit, 0)
    }

    func testStreamingAndRetainedPairsProduceIdenticalNativePixelsAndSeparateMemoryChoices() throws {
        let folder = try directory()
        let input = folder.appendingPathComponent("input.png"), target = folder.appendingPathComponent("target.png")
        try writePNG((0..<48).map { UInt16($0 * 1201) }, channels: 1, to: input)
        try writePNG((0..<48).map { UInt16($0 * 997) }, channels: 1, to: target)
        let originals = try [input, target].map { try Data(contentsOf: $0) }
        let stream = NativeImageCache(policy: .stream)
        let retained = NativeImageCache(policy: .bounded(byteLimit: 1024 * 1024))
        let crop = NativeCropTransform(x: 3, y: 1, size: 4, horizontalFlip: true, quarterTurns: 1)
        for _ in 0..<3 {
            let a = try NativeImages.pair(inputURL: input, targetURL: target, transform: crop, mapKind: "depth", imageCache: stream)
            let b = try NativeImages.pair(inputURL: input, targetURL: target, transform: crop, mapKind: "depth", imageCache: retained)
            XCTAssertEqual(a.input, b.input); XCTAssertEqual(a.target, b.target); XCTAssertEqual(a.crop, b.crop)
            XCTAssertEqual(stream.retainedByteCount, 0)
            XCTAssertGreaterThan(retained.retainedByteCount, 0)
            XCTAssertLessThanOrEqual(retained.retainedByteCount, retained.effectiveByteLimit)
        }
        stream.clear()
        XCTAssertGreaterThan(retained.retainedByteCount, 0, "Clearing one run must leave another run's cache intact")
        retained.clear()
        XCTAssertEqual(retained.retainedByteCount, 0)
        XCTAssertEqual(try [input, target].map { try Data(contentsOf: $0) }, originals)
    }

    func testConcurrentPairsRespectTheBudgetAndPreserveEverySelectedPixel() throws {
        let folder = try directory()
        let input = folder.appendingPathComponent("input.png"), target = folder.appendingPathComponent("target.png")
        let inputCodes = (0..<48).map { UInt16($0 * 1201) }
        let targetCodes = (0..<48).map { UInt16($0 * 997) }
        try writePNG(inputCodes, channels: 1, to: input)
        try writePNG(targetCodes, channels: 1, to: target)
        // A source may exceed the retention budget; it still decodes and trains
        // rather than accumulating corpus-sized storage or failing admission.
        let cache = NativeImageCache(policy: .bounded(byteLimit: 64))
        let results = PairResults()
        DispatchQueue.concurrentPerform(iterations: 12) { index in
            let crop = NativeCropTransform(x: index % 5, y: index % 3, size: 4)
            results.set(index, Result { try autoreleasepool {
                try NativeImages.pair(inputURL: input, targetURL: target, transform: crop, mapKind: "depth", imageCache: cache)
            } })
        }
        for index in 0..<12 {
            let pair = try XCTUnwrap(results.get(index)).get()
            var expectedInput: [Float] = [], expectedTarget: [Float] = []
            for y in 0..<4 {
                for x in 0..<4 {
                    let source = (index % 3 + y) * 8 + index % 5 + x
                    expectedInput.append(Float(inputCodes[source]) / 65535)
                    expectedTarget.append(Float(targetCodes[source]) / 65535)
                }
            }
            XCTAssertEqual(pair.input.values, expectedInput + expectedInput + expectedInput)
            XCTAssertEqual(pair.target.values, expectedTarget)
        }
        XCTAssertLessThanOrEqual(cache.retainedByteCount, cache.effectiveByteLimit)
        XCTAssertEqual(cache.retainedByteCount, 0, "An oversized image must never enter the retained cache")
    }

    func testChangedFileIsValidatedAgainAfterItsPixelsCouldNotFitTheCache() throws {
        let folder = try directory()
        let input = folder.appendingPathComponent("input.png"), target = folder.appendingPathComponent("target.png")
        try writePNG([UInt16](repeating: 2000, count: 48), channels: 1, to: input)
        let valid = [UInt16](repeating: 3000, count: 48 * 3)
        try writePNG(valid, channels: 3, to: target)
        let cache = NativeImageCache(policy: .stream)
        let crop = NativeCropTransform(x: 0, y: 0, size: 4)
        _ = try NativeImages.pair(inputURL: input, targetURL: target, transform: crop, mapKind: "depth", imageCache: cache)
        var invalid = valid
        invalid[invalid.count - 1] = 3001
        try writePNG(invalid, channels: 3, to: target)
        XCTAssertThrowsError(try NativeImages.pair(inputURL: input, targetURL: target, transform: crop, mapKind: "depth", imageCache: cache)) {
            XCTAssertTrue($0.localizedDescription.contains("different color channels"), "The full source must be checked beyond the selected crop")
        }
        XCTAssertEqual(cache.retainedByteCount, 0)
    }

    func testCompactPixelPackingPreservesValuesAndReducesCacheFootprint() throws {
        let folder = try directory()
        let width = 8, height = 6, pixelCount = width * height

        // 1. 8-bit RGBA PNG -> packed to 3 channels (25% reduction)
        let rgba8URL = folder.appendingPathComponent("rgba8.png")
        let rgba8Bytes: [UInt8] = (0..<pixelCount).flatMap { i -> [UInt8] in
            [UInt8((i * 11) % 256), UInt8((i * 23 + 7) % 256), UInt8((i * 41 + 13) % 256), 255]
        }
        try writeCGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
            bytes: Data(rgba8Bytes), uti: UTType.png.identifier, to: rgba8URL)
        let cache8 = NativeImageCache(policy: .bounded(byteLimit: 1024 * 1024))
        let rgb8 = try NativeImages.readRGBCrop(from: rgba8URL, crop: NativeCropTransform(x: 1, y: 1, size: 4), imageCache: cache8)
        XCTAssertEqual(cache8.retainedByteCount, pixelCount * 3)
        for y in 0..<4 {
            for x in 0..<4 {
                let src = (y + 1) * width + (x + 1)
                let dst = y * 4 + x
                XCTAssertEqual(rgb8.values[dst * 3 + 0], Float(rgba8Bytes[src * 4 + 0]) / 255.0, accuracy: 1e-6)
                XCTAssertEqual(rgb8.values[dst * 3 + 1], Float(rgba8Bytes[src * 4 + 1]) / 255.0, accuracy: 1e-6)
                XCTAssertEqual(rgb8.values[dst * 3 + 2], Float(rgba8Bytes[src * 4 + 2]) / 255.0, accuracy: 1e-6)
            }
        }

        // 2. 16-bit RGBA TIFF -> packed to 3 channels (25% reduction)
        let rgba16URL = folder.appendingPathComponent("rgba16.tiff")
        let rgba16Words: [UInt16] = (0..<pixelCount).flatMap { i -> [UInt16] in
            [UInt16((i * 1009) % 65536), UInt16((i * 2003 + 17) % 65536), UInt16((i * 3001 + 91) % 65536), 65535]
        }
        try writeCGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 64,
            bytesPerRow: width * 8, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder16Little.rawValue | CGImageAlphaInfo.last.rawValue),
            bytes: rgba16Words.withUnsafeBytes { Data($0) }, uti: UTType.tiff.identifier, to: rgba16URL)
        let cache16 = NativeImageCache(policy: .bounded(byteLimit: 1024 * 1024))
        let rgb16 = try NativeImages.readRGBCrop(from: rgba16URL, crop: NativeCropTransform(x: 2, y: 1, size: 4), imageCache: cache16)
        XCTAssertEqual(cache16.retainedByteCount, pixelCount * 6)
        for y in 0..<4 {
            for x in 0..<4 {
                let src = (y + 1) * width + (x + 2)
                let dst = y * 4 + x
                XCTAssertEqual(rgb16.values[dst * 3 + 0], Float(rgba16Words[src * 4 + 0]) / 65535.0, accuracy: 1e-6)
                XCTAssertEqual(rgb16.values[dst * 3 + 1], Float(rgba16Words[src * 4 + 1]) / 65535.0, accuracy: 1e-6)
                XCTAssertEqual(rgb16.values[dst * 3 + 2], Float(rgba16Words[src * 4 + 2]) / 65535.0, accuracy: 1e-6)
            }
        }

        // 3. 16-bit RGBX (noneSkipLast) TIFF -> packed to 3 channels (25% reduction)
        let rgbx16URL = folder.appendingPathComponent("rgbx16.tiff")
        try writeCGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 64,
            bytesPerRow: width * 8, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder16Little.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue),
            bytes: rgba16Words.withUnsafeBytes { Data($0) }, uti: UTType.tiff.identifier, to: rgbx16URL)
        let cacheRGBX = NativeImageCache(policy: .bounded(byteLimit: 1024 * 1024))
        let rgbx16 = try NativeImages.readRGBCrop(from: rgbx16URL, crop: NativeCropTransform(x: 2, y: 1, size: 4), imageCache: cacheRGBX)
        XCTAssertEqual(cacheRGBX.retainedByteCount, pixelCount * 6)
        XCTAssertEqual(rgbx16.values, rgb16.values)

        // 4. 32-bit float RGBA TIFF -> packed to 3 channels (25% reduction)
        let rgba32fURL = folder.appendingPathComponent("rgba32f.tiff")
        let rgba32f: [Float] = (0..<pixelCount).flatMap { i -> [Float] in
            [Float(i) / 48.0, Float((i * 7) % 48) / 48.0, Float((i * 13) % 48) / 48.0, 1.0]
        }
        try writeCGImage(width: width, height: height, bitsPerComponent: 32, bitsPerPixel: 128,
            bytesPerRow: width * 16, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.last.rawValue),
            bytes: rgba32f.withUnsafeBytes { Data($0) }, uti: UTType.tiff.identifier, to: rgba32fURL)
        let cache32f = NativeImageCache(policy: .bounded(byteLimit: 1024 * 1024))
        let rgb32f = try NativeImages.readRGBCrop(from: rgba32fURL, crop: NativeCropTransform(x: 0, y: 0, size: 4), imageCache: cache32f)
        XCTAssertEqual(cache32f.retainedByteCount, pixelCount * 12)
        for y in 0..<4 {
            for x in 0..<4 {
                let src = y * width + x
                let dst = y * 4 + x
                XCTAssertEqual(rgb32f.values[dst * 3 + 0], rgba32f[src * 4 + 0], accuracy: 1e-6)
                XCTAssertEqual(rgb32f.values[dst * 3 + 1], rgba32f[src * 4 + 1], accuracy: 1e-6)
                XCTAssertEqual(rgb32f.values[dst * 3 + 2], rgba32f[src * 4 + 2], accuracy: 1e-6)
            }
        }

        // 5. 16-bit Gray+Alpha TIFF -> packed to 1 channel (50% reduction)
        let grayAlphaURL = folder.appendingPathComponent("gray_alpha16.tiff")
        let gray16URL = folder.appendingPathComponent("gray16.png")
        let grayCodes: [UInt16] = (0..<pixelCount).map { UInt16(($0 * 1301) % 65536) }
        let grayAlphaWords: [UInt16] = grayCodes.flatMap { [$0, 65535] }
        try writePNG(grayCodes, channels: 1, to: gray16URL)
        try writeCGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder16Little.rawValue | CGImageAlphaInfo.last.rawValue),
            bytes: grayAlphaWords.withUnsafeBytes { Data($0) }, uti: UTType.tiff.identifier, to: grayAlphaURL)
        let cacheGray = NativeImageCache(policy: .bounded(byteLimit: 1024 * 1024))
        let grayPair = try NativeImages.pair(inputURL: gray16URL, targetURL: grayAlphaURL,
            transform: NativeCropTransform(x: 1, y: 1, size: 4), mapKind: "depth", imageCache: cacheGray)
        // gray16 = pixelCount * 2 (96B), grayAlpha packed = pixelCount * 2 (96B) -> 192B (vs 288B unpacked)
        XCTAssertEqual(cacheGray.retainedByteCount, pixelCount * 2 + pixelCount * 2)
        for y in 0..<4 {
            for x in 0..<4 {
                let src = (y + 1) * width + (x + 1)
                let dst = y * 4 + x
                XCTAssertEqual(grayPair.target.values[dst], Float(grayCodes[src]) / 65535.0, accuracy: 1e-6)
            }
        }
    }

    func testBGRACompactPackingMatchesUnpackedPixels() throws {
        let folder = try directory()
        let url = folder.appendingPathComponent("dummy.png")
        try writePNG([UInt16](repeating: 0, count: 48), channels: 1, to: url)
        let key = try NativeRawPixelKey(url)
        let width = 6, height = 4
        let rawBytes = Data((0..<(width * height * 4)).map { UInt8(($0 * 29 + 3) % 256) })
        let crop = NativeCropTransform(x: 1, y: 1, size: 3, horizontalFlip: true, verticalFlip: false)

        for leadingAlpha in [true, false] {
            let alphaBit = leadingAlpha ? CGImageAlphaInfo.noneSkipFirst.rawValue : CGImageAlphaInfo.noneSkipLast.rawValue
            let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | alphaBit
            let unpacked = NativeRawPixels(key: key, width: width, height: height, channels: 3, bits: 8,
                components: 4, bitsPerPixel: 32, bytesPerRow: width * 4, bitmapInfo: bitmapInfo,
                floating: false, leadingAlpha: leadingAlpha, premultiplied: false, hasAlpha: false, storage: rawBytes)
            let expectedHWC = try NativeImages.numericPixels(unpacked, region: crop, url: url, cancellation: nil)
            // Convert expectedHWC with horizontalFlip -> NCHW for exact comparison
            var expectedNCHW = [Float](repeating: 0, count: 3 * crop.size * crop.size)
            for c in 0..<3 {
                for y in 0..<crop.size {
                    for x in 0..<crop.size {
                        let sx = crop.horizontalFlip ? (crop.size - 1 - x) : x
                        expectedNCHW[c * crop.size * crop.size + y * crop.size + x] =
                            expectedHWC.values[(y * crop.size + sx) * 3 + c]
                    }
                }
            }

            let packedResult = try NativeImages.packUnpremultipliedPixels(
                rawBytes, width: width, height: height, bits: 8, srcChannels: 3, srcComponents: 4,
                srcBytesPerRow: width * 4, srcBitsPerPixel: 32, bitmapInfo: bitmapInfo,
                leadingAlpha: leadingAlpha, cancellation: nil)
            XCTAssertEqual(packedResult.data.count, width * height * 3)
            let packed = NativeRawPixels(key: key, width: width, height: height, channels: 3, bits: 8,
                components: 3, bitsPerPixel: 24, bytesPerRow: width * 3, bitmapInfo: packedResult.bitmapInfo,
                floating: false, leadingAlpha: false, premultiplied: false, hasAlpha: false, storage: packedResult.data)
            let actualNCHW = try XCTUnwrap(NativeImages.fastCropNCHW(packed, transform: crop, role: "rgb",
                url: url, normalConvention: "OpenGL", cancellation: nil))
            XCTAssertEqual(actualNCHW, expectedNCHW)
        }
    }

    func testDecodeCostAwareEvictionProtectsExpensiveEntries() throws {
        let folder = try directory()
        func makeEntry(name: String, byteCount: Int, decodeSeconds: Double) throws -> NativeRawPixels {
            let file = folder.appendingPathComponent(name)
            try Data([0]).write(to: file)
            let key = try NativeRawPixelKey(file)
            return NativeRawPixels(key: key, width: byteCount, height: 1, channels: 1, bits: 8,
                components: 1, bitsPerPixel: 8, bytesPerRow: byteCount, bitmapInfo: 0,
                floating: false, leadingAlpha: false, premultiplied: false, hasAlpha: false,
                storage: Data(repeating: 7, count: byteCount), decodeSeconds: decodeSeconds)
        }

        let cache = NativeRawPixelCache(limit: 100)
        let k0a = try makeEntry(name: "k0a", byteCount: 30, decodeSeconds: 0.05)
        let k3a = try makeEntry(name: "k3a", byteCount: 50, decodeSeconds: 10.0)
        let k0b = try makeEntry(name: "k0b", byteCount: 20, decodeSeconds: 0.05)
        cache.insert(k0a); cache.insert(k3a); cache.insert(k0b)
        XCTAssertEqual(cache.retainedByteCount, 100)

        // Cheap tier-0 entry evicts oldest tier-0 (k0a) and protects expensive k3a.
        let k0c = try makeEntry(name: "k0c", byteCount: 25, decodeSeconds: 0.05)
        cache.insert(k0c)
        XCTAssertNil(cache.read(k0a.key))
        XCTAssertNotNil(cache.read(k3a.key))
        XCTAssertNotNil(cache.read(k0b.key))
        XCTAssertNotNil(cache.read(k0c.key))

        // Another expensive entry (60B) cannot fit even after evicting all tier-0 (45B + 5B = 50B < 60B),
        // so it skips without evicting k3a or any existing entries.
        let k3TooBig = try makeEntry(name: "k3_big", byteCount: 60, decodeSeconds: 12.0)
        cache.insert(k3TooBig)
        XCTAssertNil(cache.read(k3TooBig.key))
        XCTAssertNotNil(cache.read(k3a.key))
        XCTAssertNotNil(cache.read(k0b.key))
        XCTAssertNotNil(cache.read(k0c.key))

        // Expensive entry that fits by evicting cheap tier-0 entries (45B + 5B free >= 45B) succeeds.
        let k3b = try makeEntry(name: "k3b", byteCount: 45, decodeSeconds: 12.0)
        cache.insert(k3b)
        XCTAssertNil(cache.read(k0b.key))
        XCTAssertNil(cache.read(k0c.key))
        XCTAssertNotNil(cache.read(k3a.key))
        XCTAssertNotNil(cache.read(k3b.key))

        // Two tier-2 (8K) entries never cyclically evict each other.
        let cache8k = NativeRawPixelCache(limit: 100)
        let k2a = try makeEntry(name: "k2a", byteCount: 60, decodeSeconds: 3.0)
        let k2b = try makeEntry(name: "k2b", byteCount: 60, decodeSeconds: 3.0)
        cache8k.insert(k2a); cache8k.insert(k2b)
        XCTAssertNotNil(cache8k.read(k2a.key))
        XCTAssertNil(cache8k.read(k2b.key))
    }

    func testHeavyDecodeGateCancellationThrowsPromptly() throws {
        let gate = NativeHeavyDecodeGate(limit: 1)
        try gate.acquire()
        defer { gate.release() }
        let cancel = NativeCancellation()
        let started = expectation(description: "Waiter entered gate acquire")
        let finished = expectation(description: "Cancelled waiter threw CancellationError")
        final class ErrorBox: @unchecked Sendable {
            private let lock = NSLock()
            private var value: Error?
            func set(_ e: Error?) { lock.withLock { value = e } }
            func get() -> Error? { lock.withLock { value } }
        }
        let errorBox = ErrorBox()
        DispatchQueue.global().async {
            started.fulfill()
            do {
                try gate.acquire(cancellation: cancel)
                gate.release()
            } catch {
                errorBox.set(error)
            }
            finished.fulfill()
        }
        wait(for: [started], timeout: 1.0)
        Thread.sleep(forTimeInterval: 0.05)
        cancel.cancel()
        wait(for: [finished], timeout: 1.0)
        XCTAssertTrue(errorBox.get() is CancellationError)
    }

    private func writeCGImage(width: Int, height: Int, bitsPerComponent: Int, bitsPerPixel: Int,
                              bytesPerRow: Int, space: CGColorSpace, bitmapInfo: CGBitmapInfo,
                              bytes: Data, uti: String, to url: URL) throws {
        let provider = try XCTUnwrap(CGDataProvider(data: bytes as CFData))
        let image = try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: bitsPerComponent,
            bitsPerPixel: bitsPerPixel, bytesPerRow: bytesPerRow, space: space, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, uti as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    private func directory() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("loom-image-cache-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    private func writePNG(_ codes: [UInt16], channels: Int, to url: URL) throws {
        let data = codes.withUnsafeBytes { Data($0) }
        let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
        let image = try XCTUnwrap(CGImage(width: 8, height: 6, bitsPerComponent: 16, bitsPerPixel: channels * 16,
            bytesPerRow: 8 * channels * 2, space: channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: [.byteOrder16Little], provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    private final class PairResults: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [Int: Result<NativeImagePair, Error>] = [:]
        func set(_ index: Int, _ value: Result<NativeImagePair, Error>) { lock.withLock { values[index] = value } }
        func get(_ index: Int) -> Result<NativeImagePair, Error>? { lock.withLock { values[index] } }
    }
}
