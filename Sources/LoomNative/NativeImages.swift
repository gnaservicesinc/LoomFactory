import CoreGraphics
import CryptoKit
import Darwin
import Foundation
import ImageIO

/// Decoded numeric pixels in stored image orientation, interleaved HWC order.
/// No image file, crop or cache is rewritten by this module.
public struct NativeImage: Sendable {
    public let width: Int
    public let height: Int
    public let channels: Int
    public let values: [Float]
    public init(width: Int, height: Int, channels: Int, values: [Float]) {
        self.width = width; self.height = height; self.channels = channels; self.values = values
    }
}

public struct NativeCropTransform: Codable, Sendable, Equatable {
    public let x: Int
    public let y: Int
    public let size: Int
    public let horizontalFlip: Bool
    public let verticalFlip: Bool
    public let quarterTurns: Int
    public init(x: Int, y: Int, size: Int, horizontalFlip: Bool = false,
                verticalFlip: Bool = false, quarterTurns: Int = 0) {
        self.x = x; self.y = y; self.size = size
        self.horizontalFlip = horizontalFlip; self.verticalFlip = verticalFlip; self.quarterTurns = quarterTurns
    }
    enum CodingKeys: String, CodingKey {
        case x, y, size
        case horizontalFlip = "horizontal_flip"
        case verticalFlip = "vertical_flip"
        case quarterTurns = "quarter_turns"
    }
}

public struct NativeImagePair: Sendable {
    public let input: NativeTensor
    public let target: NativeTensor
    public let crop: NativeCropTransform
}

public enum NativeImages {
    /// Keep a bounded share of unified memory for unchanged decoded originals.
    /// The measured 55-pair Bricks corpus needs 7.92 GiB of original numeric
    /// storage. A quarter of RAM (capped at 16 GiB) leaves room for it and other
    /// map targets without repeatedly decoding originals between epochs.
    public static let decodedPixelCacheByteLimit = Int(min(UInt64(16 * 1024 * 1024 * 1024),
        max(UInt64(512 * 1024 * 1024), ProcessInfo.processInfo.physicalMemory / 4)))
    private static let defaultImageCache = NativeImageCache(policy: .bounded(byteLimit: decodedPixelCacheByteLimit))

    /// Releases the bounded, in-memory cache of decoded original numeric codes.
    public static func clearDecodedPixelCache() { defaultImageCache.clear() }

    public static func readRGB(from url: URL, cancellation: NativeCancellation? = nil) throws -> NativeImage {
        let image = try decode(url, cancellation: cancellation)
        return try rgb(image, url: url, cancellation: cancellation)
    }

    /// Crop directly from the decoded source without resampling or allocating a full-size RGB copy.
    package static func readCenteredRGB(from url: URL, sourceSize: (width: Int, height: Int),
                                        width: Int, height: Int, cancellation: NativeCancellation?) throws -> NativeImage {
        let pixels = try storedPixels(url, cancellation: cancellation)
        guard pixels.width == sourceSize.width, pixels.height == sourceSize.height else {
            throw NativeIOError.invalid("The diffuse image dimensions changed during model testing.")
        }
        let image = try numericPixels(pixels, width: width, height: height,
            offsetX: (pixels.width - width) / 2, offsetY: (pixels.height - height) / 2,
            url: url, cancellation: cancellation)
        return try rgb(image, url: url, cancellation: cancellation)
    }

    /// Exact native RGB crop with a caller-owned cache. Data preparation can
    /// stream large resolution levels without retaining the whole corpus or
    /// allocating a full-resolution Float32 RGB copy before cropping.
    public static func readRGBCrop(from url: URL, crop: NativeCropTransform,
                                   imageCache: NativeImageCache,
                                   cancellation: NativeCancellation? = nil) throws -> NativeImage {
        guard !crop.horizontalFlip, !crop.verticalFlip, crop.quarterTurns == 0 else {
            throw NativeIOError.invalid("Exact RGB crop loading does not apply augmentation transforms.")
        }
        let pixels = try storedPixels(url, cancellation: cancellation, imageCache: imageCache)
        let image = try numericPixels(pixels, region: crop, url: url, cancellation: cancellation)
        return try rgb(image, url: url, cancellation: cancellation)
    }

    /// Classifier V2 retains finite native component values, including EXR
    /// values outside the usual unit range. No preview or quantization.
    public static func classifierRGB(from url: URL, cancellation: NativeCancellation? = nil) throws -> NativeImage {
        try rgb(decode(url, cancellation: cancellation), url: url, cancellation: cancellation, bounded: false)
    }

    private static func rgb(_ image: NativeImage, url: URL, cancellation: NativeCancellation?,
                            bounded: Bool = true) throws -> NativeImage {
        var values = [Float](repeating: 0, count: image.width * image.height * 3)
        let linear = url.pathExtension.lowercased() == "exr"
        for pixel in 0..<(image.width * image.height) {
            if pixel % 65536 == 0 { try cancellation?.check() }
            for channel in 0..<3 {
                var value = image.values[pixel * image.channels + (image.channels < 3 ? 0 : channel)]
                if bounded { value = min(1, max(0, value)) }
                if linear { value = value <= 0.0031308 ? value * 12.92 : 1.055 * pow(value, 1 / 2.4) - 0.055 }
                values[pixel * 3 + channel] = value
            }
        }
        return NativeImage(width: image.width, height: image.height, channels: 3, values: values)
    }

    public static func readTarget(from url: URL, mapKind: String,
                                  normalConvention: String = "OpenGL", cancellation: NativeCancellation? = nil) throws -> NativeImage {
        try target(decode(url, cancellation: cancellation), url: url, mapKind: mapKind,
                   normalConvention: normalConvention, cancellation: cancellation)
    }

    private static func target(_ image: NativeImage, url: URL, mapKind: String,
                               normalConvention: String, cancellation: NativeCancellation?) throws -> NativeImage {
        guard ["depth", "roughness", "normal"].contains(mapKind) else {
            throw NativeIOError.invalid("Unknown target map product: \(mapKind).")
        }
        guard image.values.allSatisfy({ $0 >= 0 && $0 <= 1 }) else {
            throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
        }
        let normal = mapKind == "normal"
        guard !normal || image.channels >= 3 else {
            throw NativeIOError.invalid("Normal targets need three color channels: \(url.lastPathComponent).")
        }
        let channels = normal ? 3 : 1
        var result = [Float](repeating: 0, count: image.width * image.height * channels)
        for pixel in 0..<(image.width * image.height) {
            if pixel % 65536 == 0 { try cancellation?.check() }
            let base = pixel * image.channels
            if !normal, image.channels >= 3,
               (image.values[base] != image.values[base + 1] || image.values[base] != image.values[base + 2]) {
                throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
            }
            for channel in 0..<channels {
                let value = image.values[base + channel]
                result[pixel * channels + channel] = normal && channel == 1 && normalConvention.lowercased() == "directx" ? 1 - value : value
            }
        }
        return NativeImage(width: image.width, height: image.height, channels: channels, values: result)
    }

    private static let u8ToFloatLUT: [Float] = (0..<256).map { Float($0) / 255.0 }

    /// Reads only the selected native region into Float32 training storage.
    /// The cache stores original numeric codes, rather than full-size HWC floats.
    public static func pair(inputURL: URL, targetURL: URL, transform: NativeCropTransform,
                            mapKind: String, normalConvention: String = "OpenGL", exaggerate: Bool = false,
                            cancellation: NativeCancellation? = nil, imageCache: NativeImageCache? = nil) throws -> NativeImagePair {
        let cache = imageCache ?? defaultImageCache
        let inputStorage = try storedPixels(inputURL, cancellation: cancellation, imageCache: cache)
        let targetStorage = try storedPixels(targetURL, cancellation: cancellation, imageCache: cache)
        guard inputStorage.width == targetStorage.width, inputStorage.height == targetStorage.height else {
            throw NativeIOError.invalid("Paired maps need the same native dimensions.")
        }
        try validateStoredPixels(inputStorage, url: inputURL, role: "rgb", cancellation: cancellation, imageCache: cache)
        try validateStoredPixels(targetStorage, url: targetURL, role: mapKind, cancellation: cancellation, imageCache: cache)
        if transform.quarterTurns == 0 && !exaggerate
            && !inputStorage.premultiplied && !targetStorage.premultiplied
            && ["depth", "roughness", "normal"].contains(mapKind) {
            if let fastInput = try fastCropNCHW(inputStorage, transform: transform, role: "rgb",
                                                url: inputURL, normalConvention: "OpenGL", cancellation: cancellation),
               let fastTarget = try fastCropNCHW(targetStorage, transform: transform, role: mapKind,
                                                 url: targetURL, normalConvention: normalConvention, cancellation: cancellation) {
                let targetChannels = mapKind == "normal" ? 3 : 1
                return NativeImagePair(
                    input: NativeTensor(shape: [1, 3, transform.size, transform.size], values: fastInput),
                    target: NativeTensor(shape: [1, targetChannels, transform.size, transform.size], values: fastTarget),
                    crop: transform)
            }
        }
        let input = try rgb(numericPixels(inputStorage, region: transform, url: inputURL, cancellation: cancellation),
                            url: inputURL, cancellation: cancellation)
        let teaching = try target(numericPixels(targetStorage, region: transform, url: targetURL, cancellation: cancellation),
                                  url: targetURL, mapKind: mapKind, normalConvention: normalConvention, cancellation: cancellation)
        let local = NativeCropTransform(x: 0, y: 0, size: transform.size, horizontalFlip: transform.horizontalFlip,
                                        verticalFlip: transform.verticalFlip, quarterTurns: transform.quarterTurns)
        let prepared = try pair(input: input, target: teaching, transform: local, mapKind: mapKind,
                                exaggerate: exaggerate, cancellation: cancellation)
        return NativeImagePair(input: prepared.input, target: prepared.target, crop: transform)
    }

    /// Fused single-pass crop + flip + conversion directly from cached raw
    /// pixel bytes to NCHW Float32, eliminating intermediate HWC allocations.
    static func fastCropNCHW(_ image: NativeRawPixels, transform: NativeCropTransform, role: String,
                                     url: URL, normalConvention: String, cancellation: NativeCancellation?) throws -> [Float]? {
        let size = transform.size, offsetX = transform.x, offsetY = transform.y
        guard size > 0, offsetX >= 0, offsetY >= 0,
              offsetX <= image.width - size, offsetY <= image.height - size else {
            throw NativeIOError.invalid("The selected exact crop is outside the native image: \(url.lastPathComponent).")
        }
        let isRGB = role == "rgb"
        let isNormal = role == "normal"
        if isNormal && image.channels < 3 {
            throw NativeIOError.invalid("Normal targets need three color channels: \(url.lastPathComponent).")
        }
        let byteOrder = image.bitmapInfo & CGBitmapInfo.byteOrderMask.rawValue
        let littleEndian = byteOrder == CGBitmapInfo.byteOrder16Little.rawValue || byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        let reversedBytes = image.bits == 8 && image.components == 4 && byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        if reversedBytes { return nil }
        let outChannels = (isRGB || isNormal) ? 3 : 1
        let plane = size * size
        let bppBytes = image.bitsPerPixel / 8
        let rowBytes = image.bytesPerRow
        let chOffset = image.leadingAlpha ? 1 : 0
        let hFlip = transform.horizontalFlip
        let vFlip = transform.verticalFlip
        let directX = isNormal && normalConvention.lowercased() == "directx"
        let linearEXR = isRGB && url.pathExtension.lowercased() == "exr"
        let bits = image.bits
        let floating = image.floating
        let srcChannels = image.channels
        let checkScalarRGBMatch = !isRGB && !isNormal && srcChannels >= 3

        guard [8, 16, 32].contains(bits) else { return nil }

        return try [Float](unsafeUninitializedCapacity: plane * outChannels) { dstBuf, initializedCount in
            initializedCount = 0
            guard let dst = dstBuf.baseAddress else { return }
            try image.storage.withUnsafeBytes { rawBuf in
                guard let basePtr = rawBuf.baseAddress else { return }
                let u8Base = basePtr.assumingMemoryBound(to: UInt8.self)
                let inv65535: Float = 1.0 / 65535.0
                let int32Max = Double(UInt32.max)

                @inline(__always) func toSRGB(_ rawVal: Float) -> Float {
                    let clamped = min(1, max(0, rawVal))
                    guard linearEXR else { return clamped }
                    return clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * pow(clamped, 1 / 2.4) - 0.055
                }

                @inline(__always) func readComponent(_ pixelBase: Int, _ compIndex: Int) -> Float {
                    let byteOff = pixelBase + compIndex * (bits / 8)
                    if bits == 8 { return u8ToFloatLUT[Int(u8Base[byteOff])] }
                    if bits == 16 {
                        let raw = rawBuf.loadUnaligned(fromByteOffset: byteOff, as: UInt16.self)
                        let code = littleEndian ? UInt16(littleEndian: raw) : UInt16(bigEndian: raw)
                        return floating ? Float(Float16(bitPattern: code)) : Float(code) * inv65535
                    }
                    let raw = rawBuf.loadUnaligned(fromByteOffset: byteOff, as: UInt32.self)
                    let code = littleEndian ? UInt32(littleEndian: raw) : UInt32(bigEndian: raw)
                    return floating ? Float(bitPattern: code) : Float(Double(code) / int32Max)
                }

                // Specialized ultra-fast loops for common 8-bit and 16-bit integer formats
                if bits == 8 && !floating && !linearEXR {
                    try u8ToFloatLUT.withUnsafeBufferPointer { lut in
                        let lutPtr = lut.baseAddress!
                        for outY in 0..<size {
                            if outY % 16 == 0 { try cancellation?.check() }
                            let sy = offsetY + (vFlip ? (size - 1 - outY) : outY)
                            let rowStart = sy * rowBytes + offsetX * bppBytes
                            let dR = dst.advanced(by: outY * size)
                            if outChannels == 3 {
                                let dG = dst.advanced(by: plane + outY * size)
                                let dB = dst.advanced(by: 2 * plane + outY * size)
                                for outX in 0..<size {
                                    let sx = hFlip ? (size - 1 - outX) : outX
                                    let p = u8Base.advanced(by: rowStart + sx * bppBytes + chOffset)
                                    var r = lutPtr[Int(p[0])]
                                    var g = lutPtr[Int(srcChannels >= 3 ? p[1] : p[0])]
                                    let b = lutPtr[Int(srcChannels >= 3 ? p[2] : p[0])]
                                    if directX { g = 1 - g }
                                    if isNormal {
                                        if hFlip { r = 1 - r }
                                        if vFlip { g = 1 - g }
                                    }
                                    dR[outX] = r; dG[outX] = g; dB[outX] = b
                                }
                            } else {
                                for outX in 0..<size {
                                    let sx = hFlip ? (size - 1 - outX) : outX
                                    let p = u8Base.advanced(by: rowStart + sx * bppBytes + chOffset)
                                    if checkScalarRGBMatch && (p[0] != p[1] || p[0] != p[2]) {
                                        throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
                                    }
                                    dR[outX] = lutPtr[Int(p[0])]
                                }
                            }
                        }
                    }
                    return
                }

                if bits == 16 && !floating && !linearEXR {
                    for outY in 0..<size {
                        if outY % 16 == 0 { try cancellation?.check() }
                        let sy = offsetY + (vFlip ? (size - 1 - outY) : outY)
                        let rowStart = sy * rowBytes + offsetX * bppBytes
                        let dR = dst.advanced(by: outY * size)
                        if outChannels == 3 {
                            let dG = dst.advanced(by: plane + outY * size)
                            let dB = dst.advanced(by: 2 * plane + outY * size)
                            for outX in 0..<size {
                                let sx = hFlip ? (size - 1 - outX) : outX
                                let pOff = rowStart + sx * bppBytes + chOffset * 2
                                let rRaw = rawBuf.loadUnaligned(fromByteOffset: pOff, as: UInt16.self)
                                let gRaw = srcChannels >= 3 ? rawBuf.loadUnaligned(fromByteOffset: pOff + 2, as: UInt16.self) : rRaw
                                let bRaw = srcChannels >= 3 ? rawBuf.loadUnaligned(fromByteOffset: pOff + 4, as: UInt16.self) : rRaw
                                var r = Float(littleEndian ? UInt16(littleEndian: rRaw) : UInt16(bigEndian: rRaw)) * inv65535
                                var g = Float(littleEndian ? UInt16(littleEndian: gRaw) : UInt16(bigEndian: gRaw)) * inv65535
                                let b = Float(littleEndian ? UInt16(littleEndian: bRaw) : UInt16(bigEndian: bRaw)) * inv65535
                                if directX { g = 1 - g }
                                if isNormal {
                                    if hFlip { r = 1 - r }
                                    if vFlip { g = 1 - g }
                                }
                                dR[outX] = r; dG[outX] = g; dB[outX] = b
                            }
                        } else {
                            for outX in 0..<size {
                                let sx = hFlip ? (size - 1 - outX) : outX
                                let pOff = rowStart + sx * bppBytes + chOffset * 2
                                let rRaw = rawBuf.loadUnaligned(fromByteOffset: pOff, as: UInt16.self)
                                if checkScalarRGBMatch {
                                    let gRaw = rawBuf.loadUnaligned(fromByteOffset: pOff + 2, as: UInt16.self)
                                    let bRaw = rawBuf.loadUnaligned(fromByteOffset: pOff + 4, as: UInt16.self)
                                    if rRaw != gRaw || rRaw != bRaw {
                                        throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
                                    }
                                }
                                let code = littleEndian ? UInt16(littleEndian: rRaw) : UInt16(bigEndian: rRaw)
                                dR[outX] = Float(code) * inv65535
                            }
                        }
                    }
                    return
                }

                // General fused path (Float16, Float32 EXR, 32-bit int, linear EXR RGB)
                for outY in 0..<size {
                    if outY % 16 == 0 { try cancellation?.check() }
                    let sy = offsetY + (vFlip ? (size - 1 - outY) : outY)
                    let rowStart = sy * rowBytes + offsetX * bppBytes
                    let dR = dst.advanced(by: outY * size)
                    if outChannels == 3 {
                        let dG = dst.advanced(by: plane + outY * size)
                        let dB = dst.advanced(by: 2 * plane + outY * size)
                        for outX in 0..<size {
                            let sx = hFlip ? (size - 1 - outX) : outX
                            let pOff = rowStart + sx * bppBytes
                            var r = readComponent(pOff, chOffset)
                            var g = readComponent(pOff, chOffset + (srcChannels >= 3 ? 1 : 0))
                            var b = readComponent(pOff, chOffset + (srcChannels >= 3 ? 2 : 0))
                            guard r.isFinite && g.isFinite && b.isFinite else {
                                throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).")
                            }
                            if isRGB {
                                r = toSRGB(r); g = toSRGB(g); b = toSRGB(b)
                            } else {
                                guard r >= 0 && r <= 1 && g >= 0 && g <= 1 && b >= 0 && b <= 1 else {
                                    throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
                                }
                                if directX { g = 1 - g }
                                if isNormal {
                                    if hFlip { r = 1 - r }
                                    if vFlip { g = 1 - g }
                                }
                            }
                            dR[outX] = r; dG[outX] = g; dB[outX] = b
                        }
                    } else {
                        for outX in 0..<size {
                            let sx = hFlip ? (size - 1 - outX) : outX
                            let pOff = rowStart + sx * bppBytes
                            let r = readComponent(pOff, chOffset)
                            guard r.isFinite else {
                                throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).")
                            }
                            guard r >= 0 && r <= 1 else {
                                throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
                            }
                            if checkScalarRGBMatch {
                                let g = readComponent(pOff, chOffset + 1)
                                let b = readComponent(pOff, chOffset + 2)
                                guard g.isFinite && b.isFinite else {
                                    throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).")
                                }
                                guard g >= 0 && g <= 1 && b >= 0 && b <= 1 else {
                                    throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
                                }
                                if r != g || r != b {
                                    throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
                                }
                            }
                            dR[outX] = r
                        }
                    }
                }
            }
            initializedCount = plane * outChannels
        }
    }

    public static func pair(input: NativeImage, target: NativeImage, transform: NativeCropTransform,
                            mapKind: String, exaggerate: Bool = false, cancellation: NativeCancellation? = nil) throws -> NativeImagePair {
        try cancellation?.check()
        let size = transform.size
        guard input.width == target.width, input.height == target.height,
              input.channels == 3, target.channels == (mapKind == "normal" ? 3 : 1),
              input.values.count == input.width * input.height * input.channels,
              target.values.count == target.width * target.height * target.channels,
              size > 0, transform.x >= 0, transform.y >= 0,
              transform.x <= input.width - size, transform.y <= input.height - size,
              (0...3).contains(transform.quarterTurns) else {
            throw NativeIOError.invalid("Paired maps need matching native dimensions and a valid exact crop.")
        }
        let rgb = try crop(input, transform: transform, normal: false, cancellation: cancellation)
        var teaching = try crop(target, transform: transform, normal: mapKind == "normal", cancellation: cancellation)
        if exaggerate {
            guard mapKind == "depth" else { throw NativeIOError.invalid("Feature exaggeration requires a depth target.") }
            if let low = teaching.min(), let high = teaching.max(), high - low > 1e-12 {
                let span = high - low
                for index in teaching.indices {
                    if index % 65536 == 0 { try cancellation?.check() }
                    let value = (teaching[index] - low) / span
                    teaching[index] = low + ((tanh((value * 2 - 1) * 2) / tanh(Float(2)) + 1) * 0.5) * span
                }
            }
        }
        // COW avoids extra decoded-image copies. Only the current exact crop is
        // allocated in NCHW memory for the GPU; source resolution is untouched.
        let result = NativeImagePair(input: NativeTensor(shape: [1, 3, size, size], values: rgb),
                                    target: NativeTensor(shape: [1, target.channels, size, size], values: teaching),
                                    crop: transform)
        return result
    }

    private static func crop(_ image: NativeImage, transform: NativeCropTransform, normal: Bool,
                             cancellation: NativeCancellation?) throws -> [Float] {
        let size = transform.size
        var result = [Float](repeating: 0, count: size * size * image.channels)
        for outputY in 0..<size {
            if outputY % 16 == 0 { try cancellation?.check() }
            for outputX in 0..<size {
                // Invert np.rot90 after the two flips to read original pixels.
                var x = outputX, y = outputY
                for _ in 0..<transform.quarterTurns { (x, y) = (size - 1 - y, x) }
                if transform.verticalFlip { y = size - 1 - y }
                if transform.horizontalFlip { x = size - 1 - x }
                let source = ((transform.y + y) * image.width + transform.x + x) * image.channels
                for channel in 0..<image.channels {
                    result[channel * size * size + outputY * size + outputX] = image.values[source + channel]
                }
                if normal {
                    let index = outputY * size + outputX
                    var vx = result[index], vy = result[size * size + index]
                    if transform.horizontalFlip { vx = 1 - vx }
                    if transform.verticalFlip { vy = 1 - vy }
                    for _ in 0..<transform.quarterTurns { (vx, vy) = (1 - vy, vx) }
                    result[index] = vx; result[size * size + index] = vy
                }
            }
        }
        return result
    }

    private static func decode(_ url: URL, cancellation: NativeCancellation?) throws -> NativeImage {
        try numericPixels(storedPixels(url, cancellation: cancellation), region: nil, url: url, cancellation: cancellation)
    }

    private static let heavyDecodeGate = NativeHeavyDecodeGate(limit: 1)

    private static func storedPixels(_ url: URL, cancellation: NativeCancellation?, imageCache: NativeImageCache? = nil) throws -> NativeRawPixels {
        try cancellation?.check()
        let rawPixelCache = (imageCache ?? defaultImageCache).rawPixels
        let key = try NativeRawPixelKey(url)
        return try rawPixelCache.loadOrDecode(key, cancellation: cancellation) {
            let heavy = key.size >= 32 * 1024 * 1024
            if heavy { try heavyDecodeGate.acquire(cancellation: cancellation) }
            defer { if heavy { heavyDecodeGate.release() } }
            return try autoreleasepool {
                try cancellation?.check()
                let decodeStart = ProcessInfo.processInfo.systemUptime
                let supported = ["png", "jpg", "jpeg", "tif", "tiff", "exr", "heic", "heif", "bmp", "webp"]
                guard supported.contains(url.pathExtension.lowercased()) else {
                    throw NativeIOError.unsupported("The native image decoder does not support \(url.pathExtension) texture sources.")
                }
                let options: [CFString: Any] = [kCGImageSourceShouldCache: false, kCGImageSourceShouldAllowFloat: true]
                guard let source = CGImageSourceCreateWithURL(url as CFURL, options as CFDictionary),
                      let decoded = CGImageSourceCreateImageAtIndex(source, 0, options as CFDictionary) else {
                    throw NativeIOError.invalid("The native image decoder cannot read \(url.lastPathComponent). Deep or multipart EXR files may require conversion to a flat texture map.")
                }
                let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
                if let storedDepth = (properties?[kCGImagePropertyDepth] as? NSNumber)?.intValue,
                   storedDepth > decoded.bitsPerComponent {
                    throw NativeIOError.unsupported("ImageIO cannot preserve the stored \(storedDepth)-bit precision of \(url.lastPathComponent); it returned \(decoded.bitsPerComponent)-bit pixels.")
                }
                let image: CGImage
                if decoded.colorSpace?.model == .indexed || decoded.colorSpace?.model == .cmyk {
                    // Palette/CMYK low-bit images require a standard RGB interpretation.
                    // No gamma conversion or drawing is used for native gray/RGB data.
                    guard decoded.bitsPerComponent <= 8,
                          let context = CGContext(data: nil, width: decoded.width, height: decoded.height,
                                                  bitsPerComponent: 8, bytesPerRow: decoded.width * 4,
                                                  space: CGColorSpaceCreateDeviceRGB(),
                                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
                        throw NativeIOError.unsupported("Unsupported high precision image color model: \(url.lastPathComponent).")
                    }
                    context.draw(decoded, in: CGRect(x: 0, y: 0, width: decoded.width, height: decoded.height))
                    guard let converted = context.makeImage() else { throw NativeIOError.invalid("Cannot interpret image palette.") }
                    image = converted
                } else { image = decoded }
                guard let data = image.dataProvider?.data else { throw NativeIOError.invalid("The decoded image has no pixel storage.") }
                try cancellation?.check()
                let bits = image.bitsPerComponent
                let floating = image.bitmapInfo.contains(.floatComponents)
                guard [8, 16, 32].contains(bits), (!floating || bits != 8), image.bitsPerPixel % bits == 0,
                      image.colorSpace?.model == .rgb || image.colorSpace?.model == .monochrome else {
                    throw NativeIOError.unsupported("Unsupported native pixel layout in \(url.lastPathComponent): \(bits)-bit components.")
                }
                var components = image.bitsPerPixel / bits
                let channels = image.colorSpace?.model == .rgb ? 3 : 1
                let alpha = image.alphaInfo
                var leadingAlpha = alpha == .first || alpha == .premultipliedFirst || alpha == .noneSkipFirst
                let premultiplied = alpha == .premultipliedFirst || alpha == .premultipliedLast
                var hasAlpha = alpha != .none && alpha != .noneSkipFirst && alpha != .noneSkipLast
                guard components >= channels + (hasAlpha ? 1 : 0), components <= 4 else {
                    throw NativeIOError.unsupported("Unsupported native channel layout in \(url.lastPathComponent).")
                }
                var storage = data as Data
                guard storage.count >= image.bytesPerRow * image.height else { throw NativeIOError.invalid("Decoded image pixels are truncated.") }
                var bitsPerPixel = image.bitsPerPixel
                var bytesPerRow = image.bytesPerRow
                var bitmapInfo = image.bitmapInfo.rawValue
                // Strip padding/alpha channels from unpremultiplied 4-comp RGB or 2-comp Gray
                // decodes while keeping 100% bit-exact precision (frees ~25-50% cache RAM).
                if !premultiplied && ((channels == 3 && components == 4) || (channels == 1 && components == 2)) {
                    let packed = try packUnpremultipliedPixels(
                        storage, width: image.width, height: image.height, bits: bits,
                        srcChannels: channels, srcComponents: components,
                        srcBytesPerRow: bytesPerRow, srcBitsPerPixel: bitsPerPixel,
                        bitmapInfo: bitmapInfo, leadingAlpha: leadingAlpha, cancellation: cancellation)
                    storage = packed.data
                    bitmapInfo = packed.bitmapInfo
                    components = channels
                    bitsPerPixel = bits * channels
                    bytesPerRow = image.width * channels * (bits / 8)
                    leadingAlpha = false
                    hasAlpha = false
                }
                let decodeSeconds = ProcessInfo.processInfo.systemUptime - decodeStart
                let stored = NativeRawPixels(key: key, width: image.width, height: image.height, channels: channels,
                    bits: bits, components: components, bitsPerPixel: bitsPerPixel, bytesPerRow: bytesPerRow,
                    bitmapInfo: bitmapInfo, floating: floating, leadingAlpha: leadingAlpha,
                    premultiplied: premultiplied, hasAlpha: hasAlpha, storage: storage, decodeSeconds: decodeSeconds)
                guard try NativeRawPixelKey(url) == key else { throw NativeIOError.invalid("Source pixels changed while decoding \(url.lastPathComponent).") }
                return stored
            }
        }
    }

    static func packUnpremultipliedPixels(
        _ storage: Data, width: Int, height: Int, bits: Int,
        srcChannels: Int, srcComponents: Int, srcBytesPerRow: Int, srcBitsPerPixel: Int,
        bitmapInfo: UInt32, leadingAlpha: Bool, cancellation: NativeCancellation?
    ) throws -> (data: Data, bitmapInfo: UInt32) {
        let compBytes = bits / 8
        let srcPixelBytes = srcBitsPerPixel / 8
        let dstPixelBytes = srcChannels * compBytes
        let dstRowBytes = width * dstPixelBytes
        let byteOrder = bitmapInfo & CGBitmapInfo.byteOrderMask.rawValue
        let reversedBytes = bits == 8 && srcComponents == 4 && byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        let chOffset = leadingAlpha ? 1 : 0
        let packedBitmapInfo = reversedBytes ? (bitmapInfo & ~CGBitmapInfo.byteOrderMask.rawValue) : bitmapInfo
        var packed = Data(count: dstRowBytes * height)
        try packed.withUnsafeMutableBytes { dstBuf in
            try storage.withUnsafeBytes { srcBuf in
                guard let dstBase = dstBuf.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let srcBase = srcBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                if reversedBytes {
                    let i0 = 3 - chOffset
                    let i1 = 2 - chOffset
                    let i2 = 1 - chOffset
                    for y in 0..<height {
                        if y & 63 == 0 { try cancellation?.check() }
                        var src = srcBase.advanced(by: y * srcBytesPerRow)
                        var dst = dstBase.advanced(by: y * dstRowBytes)
                        for _ in 0..<width {
                            dst[0] = src[i0]
                            dst[1] = src[i1]
                            dst[2] = src[i2]
                            src = src.advanced(by: srcPixelBytes)
                            dst = dst.advanced(by: 3)
                        }
                    }
                } else {
                    let srcByteOffset = chOffset * compBytes
                    if dstPixelBytes == 6 {
                        for y in 0..<height {
                            if y & 63 == 0 { try cancellation?.check() }
                            var src = srcBase.advanced(by: y * srcBytesPerRow + srcByteOffset)
                            var dst = dstBase.advanced(by: y * dstRowBytes)
                            for _ in 0..<width {
                                memcpy(dst, src, 6)
                                src = src.advanced(by: srcPixelBytes)
                                dst = dst.advanced(by: 6)
                            }
                        }
                    } else if dstPixelBytes == 3 {
                        for y in 0..<height {
                            if y & 63 == 0 { try cancellation?.check() }
                            var src = srcBase.advanced(by: y * srcBytesPerRow + srcByteOffset)
                            var dst = dstBase.advanced(by: y * dstRowBytes)
                            for _ in 0..<width {
                                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]
                                src = src.advanced(by: srcPixelBytes)
                                dst = dst.advanced(by: 3)
                            }
                        }
                    } else if dstPixelBytes == 2 {
                        for y in 0..<height {
                            if y & 63 == 0 { try cancellation?.check() }
                            var src = srcBase.advanced(by: y * srcBytesPerRow + srcByteOffset)
                            var dst = dstBase.advanced(by: y * dstRowBytes)
                            for _ in 0..<width {
                                dst[0] = src[0]; dst[1] = src[1]
                                src = src.advanced(by: srcPixelBytes)
                                dst = dst.advanced(by: 2)
                            }
                        }
                    } else if dstPixelBytes == 1 {
                        for y in 0..<height {
                            if y & 63 == 0 { try cancellation?.check() }
                            var src = srcBase.advanced(by: y * srcBytesPerRow + srcByteOffset)
                            var dst = dstBase.advanced(by: y * dstRowBytes)
                            for _ in 0..<width {
                                dst[0] = src[0]
                                src = src.advanced(by: srcPixelBytes)
                                dst = dst.advanced(by: 1)
                            }
                        }
                    } else {
                        for y in 0..<height {
                            if y & 63 == 0 { try cancellation?.check() }
                            var src = srcBase.advanced(by: y * srcBytesPerRow + srcByteOffset)
                            var dst = dstBase.advanced(by: y * dstRowBytes)
                            for _ in 0..<width {
                                memcpy(dst, src, dstPixelBytes)
                                src = src.advanced(by: srcPixelBytes)
                                dst = dst.advanced(by: dstPixelBytes)
                            }
                        }
                    }
                }
            }
        }
        return (packed, packedBitmapInfo)
    }

    static func numericPixels(_ image: NativeRawPixels, region: NativeCropTransform?, url: URL,
                                       cancellation: NativeCancellation?) throws -> NativeImage {
        try numericPixels(image, width: region?.size ?? image.width, height: region?.size ?? image.height,
            offsetX: region?.x ?? 0, offsetY: region?.y ?? 0, url: url, cancellation: cancellation)
    }

    private static func numericPixels(_ image: NativeRawPixels, width: Int, height: Int,
                                      offsetX: Int, offsetY: Int, url: URL,
                                      cancellation: NativeCancellation?) throws -> NativeImage {
        guard width > 0, height > 0, offsetX >= 0, offsetY >= 0,
              offsetX <= image.width - width, offsetY <= image.height - height else {
            throw NativeIOError.invalid("The selected exact crop is outside the native image: \(url.lastPathComponent).")
        }
        let bits = image.bits, components = image.components, channels = image.channels
        let floating = image.floating, hasAlpha = image.hasAlpha, leadingAlpha = image.leadingAlpha
        let premultiplied = image.premultiplied
        let byteOrder = image.bitmapInfo & CGBitmapInfo.byteOrderMask.rawValue
        let littleEndian = byteOrder == CGBitmapInfo.byteOrder16Little.rawValue || byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        let reversedBytes = bits == 8 && components == 4 && byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        let integerMaxDouble = pow(2.0, Double(bits)) - 1.0
        let integerMaxFloat = Float(integerMaxDouble)
        var values = [Float](repeating: 0, count: width * height * channels)
        try image.storage.withUnsafeBytes { bytes in
            func sample(_ offset: Int) -> Float {
                if bits == 8 { return Float(bytes[offset]) / 255 }
                if bits == 16 {
                    let raw = bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                    let code = littleEndian ? UInt16(littleEndian: raw) : UInt16(bigEndian: raw)
                    return floating ? Float(Float16(bitPattern: code)) : Float(code) / integerMaxFloat
                }
                let raw = bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
                let code = littleEndian ? UInt32(littleEndian: raw) : UInt32(bigEndian: raw)
                return floating ? Float(bitPattern: code) : Float(Double(code) / integerMaxDouble)
            }
            func component(_ base: Int, _ index: Int) -> Float {
                sample(base + (reversedBytes ? components - 1 - index : index) * bits / 8)
            }
            for y in 0..<height {
                if y % 16 == 0 { try cancellation?.check() }
                for x in 0..<width {
                    let base = (y + offsetY) * image.bytesPerRow + (x + offsetX) * image.bitsPerPixel / 8
                    let opacity = hasAlpha ? component(base, leadingAlpha ? 0 : components - 1) : 1
                    for channel in 0..<channels {
                        var value = component(base, channel + (leadingAlpha ? 1 : 0))
                        if premultiplied && opacity > 0 { value /= opacity }
                        guard value.isFinite else { throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).") }
                        values[(y * width + x) * channels + channel] = value
                    }
                }
            }
        }
        return NativeImage(width: width, height: height, channels: channels, values: values)
    }

    private static func validateStoredPixels(_ image: NativeRawPixels, url: URL, role: String,
                                             cancellation: NativeCancellation?, imageCache: NativeImageCache) throws {
        let rawPixelCache = imageCache.rawPixels
        guard ["rgb", "depth", "roughness", "normal"].contains(role) else { throw NativeIOError.invalid("Unknown image role: \(role).") }
        if role == "normal", image.channels < 3 { throw NativeIOError.invalid("Normal targets need three color channels.") }
        let needsScan = image.floating || (role != "rgb" && role != "normal" && image.channels >= 3)
        if !needsScan {
            rawPixelCache.markValidated(image.key, role: role)
            return
        }
        try rawPixelCache.ensureValidated(image.key, role: role, cancellation: cancellation) {
            try scanStoredPixels(image, url: url, role: role, cancellation: cancellation)
        }
    }

    private static func scanStoredPixels(_ image: NativeRawPixels, url: URL, role: String,
                                         cancellation: NativeCancellation?) throws {
        let width = image.width, height = image.height
        let bits = image.bits, components = image.components, channels = image.channels
        let floating = image.floating, hasAlpha = image.hasAlpha, leadingAlpha = image.leadingAlpha
        let premultiplied = image.premultiplied
        let byteOrder = image.bitmapInfo & CGBitmapInfo.byteOrderMask.rawValue
        let littleEndian = byteOrder == CGBitmapInfo.byteOrder16Little.rawValue || byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        let reversedBytes = bits == 8 && components == 4 && byteOrder == CGBitmapInfo.byteOrder32Little.rawValue
        let bppBytes = image.bitsPerPixel / 8
        let rowBytes = image.bytesPerRow
        let chOffset = leadingAlpha ? 1 : 0
        let checkRange = role != "rgb"
        let checkScalarRGB = role != "rgb" && role != "normal" && channels >= 3

        // Zero-copy direct byte scan over image.storage without subdata allocations.
        try image.storage.withUnsafeBytes { bytes in
            guard let basePtr = bytes.baseAddress else { return }

            // Fast path 1: non-floating 8-bit or 16-bit integer RGB scalar agreement
            if !floating && !premultiplied && !reversedBytes && checkScalarRGB && (bits == 8 || bits == 16) {
                let u8 = basePtr.assumingMemoryBound(to: UInt8.self)
                for y in 0..<height {
                    if y % 16 == 0 { try cancellation?.check() }
                    let rowStart = y * rowBytes
                    if bits == 8 {
                        for x in 0..<width {
                            let p = u8.advanced(by: rowStart + x * bppBytes + chOffset)
                            if p[0] != p[1] || p[0] != p[2] {
                                throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
                            }
                        }
                    } else {
                        for x in 0..<width {
                            let off = rowStart + x * bppBytes + chOffset * 2
                            let r = bytes.loadUnaligned(fromByteOffset: off, as: UInt16.self)
                            let g = bytes.loadUnaligned(fromByteOffset: off + 2, as: UInt16.self)
                            let b = bytes.loadUnaligned(fromByteOffset: off + 4, as: UInt16.self)
                            if r != g || r != b {
                                throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
                            }
                        }
                    }
                }
                return
            }

            // Fast path 2: contiguous little-endian Float32 1-channel EXR scalar target
            if floating && bits == 32 && littleEndian && !premultiplied && channels == 1 && components == 1 {
                let zero = SIMD8<Float>(repeating: 0)
                let one = SIMD8<Float>(repeating: 1)
                let allTrue = SIMDMask<SIMD8<Int32>>(repeating: true)
                let expMask = SIMD8<UInt32>(repeating: 0x7f80_0000)
                for y in 0..<height {
                    if y % 16 == 0 { try cancellation?.check() }
                    let rowStart = y * rowBytes
                    var x = 0
                    while x + 8 <= width {
                        let off = rowStart + x * 4
                        let u32 = basePtr.advanced(by: off).loadUnaligned(as: SIMD8<UInt32>.self)
                        if any((u32 & expMask) .== expMask) {
                            throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).")
                        }
                        if checkRange {
                            let fv = basePtr.advanced(by: off).loadUnaligned(as: SIMD8<Float>.self)
                            if ((fv .>= zero) .& (fv .<= one)) != allTrue {
                                throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
                            }
                        }
                        x += 8
                    }
                    while x < width {
                        let v = bytes.loadUnaligned(fromByteOffset: rowStart + x * 4, as: Float.self)
                        guard v.isFinite else {
                            throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).")
                        }
                        if checkRange && !(v >= 0 && v <= 1) {
                            throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
                        }
                        x += 1
                    }
                }
                return
            }

            // General zero-copy scan (Float16, premultiplied, multi-channel float, 32-bit int, BGRA)
            let integerMaxDouble = pow(2.0, Double(bits)) - 1.0
            let integerMaxFloat = Float(integerMaxDouble)
            @inline(__always) func sample(_ offset: Int) -> Float {
                if bits == 8 { return Float(bytes[offset]) / 255 }
                if bits == 16 {
                    let raw = bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                    let code = littleEndian ? UInt16(littleEndian: raw) : UInt16(bigEndian: raw)
                    return floating ? Float(Float16(bitPattern: code)) : Float(code) / integerMaxFloat
                }
                let raw = bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
                let code = littleEndian ? UInt32(littleEndian: raw) : UInt32(bigEndian: raw)
                return floating ? Float(bitPattern: code) : Float(Double(code) / integerMaxDouble)
            }
            @inline(__always) func component(_ base: Int, _ index: Int) -> Float {
                sample(base + (reversedBytes ? components - 1 - index : index) * bits / 8)
            }
            for y in 0..<height {
                if y % 16 == 0 { try cancellation?.check() }
                let rowStart = y * rowBytes
                for x in 0..<width {
                    let base = rowStart + x * bppBytes
                    let opacity = hasAlpha ? component(base, leadingAlpha ? 0 : components - 1) : 1
                    var firstValue: Float = 0
                    for channel in 0..<channels {
                        var value = component(base, channel + chOffset)
                        if premultiplied && opacity > 0 { value /= opacity }
                        guard value.isFinite else {
                            throw NativeIOError.invalid("The image contains non-finite numeric pixels: \(url.lastPathComponent).")
                        }
                        if checkRange && !(value >= 0 && value <= 1) {
                            throw NativeIOError.invalid("Target numeric pixels must be in [0,1]: \(url.lastPathComponent).")
                        }
                        if channel == 0 { firstValue = value }
                        else if checkScalarRGB && value != firstValue {
                            throw NativeIOError.invalid("Scalar target has different color channels: \(url.lastPathComponent).")
                        }
                    }
                }
            }
        }
    }
}

struct NativeRawPixelKey: Hashable, Sendable {
    let path: String
    let device: Int32
    let inode: UInt64
    let size: Int64
    let seconds: Int
    let nanoseconds: Int
    init(_ url: URL) throws {
        var value = stat()
        guard stat(url.path, &value) == 0 else { throw NativeIOError.invalid("Source image is missing: \(url.lastPathComponent).") }
        path = url.standardizedFileURL.path; device = value.st_dev; inode = value.st_ino; size = value.st_size
        seconds = value.st_mtimespec.tv_sec; nanoseconds = value.st_mtimespec.tv_nsec
    }
}

struct NativeRawPixels: Sendable {
    let key: NativeRawPixelKey
    let width: Int, height: Int, channels: Int, bits: Int, components: Int, bitsPerPixel: Int, bytesPerRow: Int
    let bitmapInfo: UInt32
    let floating: Bool, leadingAlpha: Bool, premultiplied: Bool, hasAlpha: Bool
    let storage: Data
    let decodeSeconds: Double

    init(key: NativeRawPixelKey, width: Int, height: Int, channels: Int, bits: Int, components: Int,
         bitsPerPixel: Int, bytesPerRow: Int, bitmapInfo: UInt32, floating: Bool,
         leadingAlpha: Bool, premultiplied: Bool, hasAlpha: Bool, storage: Data,
         decodeSeconds: Double = 0) {
        self.key = key; self.width = width; self.height = height; self.channels = channels
        self.bits = bits; self.components = components; self.bitsPerPixel = bitsPerPixel
        self.bytesPerRow = bytesPerRow; self.bitmapInfo = bitmapInfo; self.floating = floating
        self.leadingAlpha = leadingAlpha; self.premultiplied = premultiplied; self.hasAlpha = hasAlpha
        self.storage = storage; self.decodeSeconds = decodeSeconds
    }
}

/// Bounds concurrent heavy (>= 32 MiB) image decodes so pre-decoding workers do
/// not create simultaneous multi-gigabyte ImageIO scratch spikes.
final class NativeHeavyDecodeGate: @unchecked Sendable {
    private let condition = NSCondition()
    private let limit: Int
    private var active = 0

    init(limit: Int = 1) {
        self.limit = max(1, limit)
    }

    func acquire(cancellation: NativeCancellation? = nil) throws {
        try cancellation?.check()
        condition.lock()
        while active >= limit {
            if cancellation?.isCancelled == true {
                condition.unlock()
                throw CancellationError()
            }
            _ = condition.wait(until: Date(timeIntervalSinceNow: 0.05))
        }
        active += 1
        condition.unlock()
    }

    func release() {
        condition.lock()
        active = max(0, active - 1)
        condition.signal()
        condition.unlock()
    }

    func withGate<T>(cancellation: NativeCancellation? = nil, body: () throws -> T) throws -> T {
        try acquire(cancellation: cancellation)
        defer { release() }
        return try body()
    }
}

final class NativeRawPixelCache: @unchecked Sendable {
    private struct ValidationKey: Hashable {
        let key: NativeRawPixelKey
        let role: String
    }
    private final class DecodeSlot {
        var result: Result<NativeRawPixels, Error>?
        var remaining = 1
    }
    private final class ValidationSlot {
        var result: Result<Void, Error>?
        var remaining = 1
    }
    private let condition = NSCondition()
    private let limit: Int
    private var storage: [NativeRawPixelKey: NativeRawPixels] = [:]
    private var order: [NativeRawPixelKey] = []
    private var inFlightDecodes: [NativeRawPixelKey: DecodeSlot] = [:]
    private var validation: [NativeRawPixelKey: Set<String>] = [:]
    private var validationOrder: [NativeRawPixelKey] = []
    private var inFlightValidations: [ValidationKey: ValidationSlot] = [:]
    private let validationLimit: Int
    private var bytes = 0
    init(limit: Int, validationLimit: Int = 4096) {
        self.limit = max(0, limit); self.validationLimit = max(1, validationLimit)
    }
    var retainedByteCount: Int {
        condition.lock(); defer { condition.unlock() }
        return bytes
    }
    func clear() {
        condition.lock()
        storage.removeAll(); order.removeAll(); validation.removeAll(); validationOrder.removeAll(); bytes = 0
        condition.broadcast()
        condition.unlock()
    }
    func read(_ key: NativeRawPixelKey) -> NativeRawPixels? {
        condition.lock(); defer { condition.unlock() }
        guard let value = storage[key] else { return nil }
        order.removeAll { $0 == key }; order.append(key)
        return value
    }
    func insert(_ value: NativeRawPixels) {
        condition.lock(); defer { condition.unlock() }
        insertUnlocked(value)
    }
    static func decodeTier(for seconds: Double) -> Int {
        if seconds < 0.25 { return 0 }
        if seconds < 2.0 { return 1 }
        if seconds < 6.0 { return 2 }
        return 3
    }
    private func insertUnlocked(_ value: NativeRawPixels) {
        guard value.storage.count <= limit else { return }
        if let previous = storage.removeValue(forKey: value.key) { bytes -= previous.storage.count }
        order.removeAll { $0 == value.key }
        if bytes + value.storage.count > limit {
            let incomingTier = Self.decodeTier(for: value.decodeSeconds)
            var candidates: [NativeRawPixelKey] = []
            for tier in 0..<incomingTier {
                for key in order where Self.decodeTier(for: storage[key]?.decodeSeconds ?? 0) == tier {
                    candidates.append(key)
                }
            }
            if incomingTier < 2 {
                for key in order where Self.decodeTier(for: storage[key]?.decodeSeconds ?? 0) == incomingTier {
                    candidates.append(key)
                }
            }
            var reclaimable = limit - bytes
            for candidate in candidates {
                reclaimable += storage[candidate]?.storage.count ?? 0
            }
            guard reclaimable >= value.storage.count else { return }
            var evicted = Set<NativeRawPixelKey>()
            for candidate in candidates {
                guard bytes + value.storage.count > limit else { break }
                if let removed = storage.removeValue(forKey: candidate) {
                    bytes -= removed.storage.count
                }
                evicted.insert(candidate)
            }
            if !evicted.isEmpty {
                order.removeAll { evicted.contains($0) }
            }
        }
        storage[value.key] = value; order.append(value.key); bytes += value.storage.count
    }
    /// Coalesces concurrent decodes of the same unchanged file (e.g. shared
    /// 8K/16K target maps across diffuse variants), avoiding duplicate spikes.
    func loadOrDecode(_ key: NativeRawPixelKey, cancellation: NativeCancellation?,
                      work: () throws -> NativeRawPixels) throws -> NativeRawPixels {
        condition.lock()
        if let cached = storage[key] {
            order.removeAll { $0 == key }; order.append(key)
            condition.unlock()
            return cached
        }
        if let existing = inFlightDecodes[key] {
            existing.remaining += 1
            while existing.result == nil {
                if cancellation?.isCancelled == true {
                    existing.remaining -= 1
                    if existing.remaining == 0, inFlightDecodes[key] === existing { inFlightDecodes.removeValue(forKey: key) }
                    condition.unlock()
                    throw CancellationError()
                }
                _ = condition.wait(until: Date(timeIntervalSinceNow: 0.05))
            }
            let result = existing.result!
            existing.remaining -= 1
            if existing.remaining == 0, inFlightDecodes[key] === existing { inFlightDecodes.removeValue(forKey: key) }
            condition.unlock()
            try cancellation?.check()
            return try result.get()
        }
        let slot = DecodeSlot()
        inFlightDecodes[key] = slot
        condition.unlock()

        let result = Result { try work() }
        condition.lock()
        slot.result = result
        if case .success(let value) = result {
            insertUnlocked(value)
        }
        slot.remaining -= 1
        if slot.remaining == 0, inFlightDecodes[key] === slot { inFlightDecodes.removeValue(forKey: key) }
        condition.broadcast()
        condition.unlock()
        return try result.get()
    }
    func isValidated(_ key: NativeRawPixelKey, role: String) -> Bool {
        condition.lock(); defer { condition.unlock() }
        return validation[key]?.contains(role) == true
    }
    func markValidated(_ key: NativeRawPixelKey, role: String) {
        condition.lock(); defer { condition.unlock() }
        markValidatedUnlocked(key, role: role)
    }
    private func markValidatedUnlocked(_ key: NativeRawPixelKey, role: String) {
        if validation[key] == nil {
            while validationOrder.count >= validationLimit {
                validation.removeValue(forKey: validationOrder.removeFirst())
            }
            validationOrder.append(key)
        }
        validation[key, default: []].insert(role)
    }
    func ensureValidated(_ key: NativeRawPixelKey, role: String, cancellation: NativeCancellation?,
                         work: () throws -> Void) throws {
        let validationKey = ValidationKey(key: key, role: role)
        condition.lock()
        if validation[key]?.contains(role) == true {
            condition.unlock()
            return
        }
        if let existing = inFlightValidations[validationKey] {
            existing.remaining += 1
            while existing.result == nil {
                if cancellation?.isCancelled == true {
                    existing.remaining -= 1
                    if existing.remaining == 0, inFlightValidations[validationKey] === existing { inFlightValidations.removeValue(forKey: validationKey) }
                    condition.unlock()
                    throw CancellationError()
                }
                _ = condition.wait(until: Date(timeIntervalSinceNow: 0.05))
            }
            let result = existing.result!
            existing.remaining -= 1
            if existing.remaining == 0, inFlightValidations[validationKey] === existing { inFlightValidations.removeValue(forKey: validationKey) }
            condition.unlock()
            try cancellation?.check()
            try result.get()
            return
        }
        let slot = ValidationSlot()
        inFlightValidations[validationKey] = slot
        condition.unlock()

        let result = Result { try work() }
        condition.lock()
        slot.result = result
        if case .success = result {
            markValidatedUnlocked(key, role: role)
        }
        slot.remaining -= 1
        if slot.remaining == 0, inFlightValidations[validationKey] === slot { inFlightValidations.removeValue(forKey: validationKey) }
        condition.broadcast()
        condition.unlock()
        try result.get()
    }
}

/// Crop location and transforms have independent refresh periods. A fixed seed
/// reproduces a native run; SHA256 separates each sample/epoch/visit stream.
public struct NativeAugmentationPlan: Codable, Sendable {
    private let seed: Int
    private let cropRefresh: String
    private let augmentationRefresh: String
    private var visits = 0
    // Missing on old cursors. New runs use a keyed permutation of all valid
    // origins so an epoch cannot accidentally reuse a previous crop.
    private var cropSamplerVersion: Int? = 2
    private var cropVisits: [String: Int]? = [:]
    private var epochOffset: Int? = 0
    public init(seed: Int, cropRefresh: String, augmentationRefresh: String) {
        self.seed = seed; self.cropRefresh = cropRefresh; self.augmentationRefresh = augmentationRefresh
    }
    /// Advances per-epoch crop/flip streams when continuing a fixed-seed run
    /// with a fresh schedule so earlier epochs' crops are not replayed.
    public mutating func setContinuationEpochOffset(_ offset: Int) {
        epochOffset = max(0, offset)
    }
    public mutating func transform(sampleID: String, epoch: Int, width: Int, height: Int, size: Int,
                                   flip: Bool, rotate: Bool, centerCrop: Bool = false,
                                   repeatIndex: Int = 0, repeatsPerEpoch: Int = 1) throws -> NativeCropTransform {
        guard ["per_run", "per_epoch", "per_sample"].contains(cropRefresh),
              ["per_run", "per_epoch", "per_sample"].contains(augmentationRefresh),
              size > 0, width >= size, height >= size else {
            throw NativeIOError.invalid("Source is smaller than the selected exact crop, or augmentation refresh is invalid.")
        }
        let effectiveEpoch = max(0, epoch + (epochOffset ?? 0))
        let repeatSlot = max(0, repeatIndex)
        let perEpochSlots = max(1, repeatsPerEpoch)
        let streamSampleID = repeatSlot == 0 ? sampleID : "\(sampleID)#\(repeatSlot)"
        var crop = generator(stream: "crop", refresh: cropRefresh, sampleID: streamSampleID, epoch: effectiveEpoch)
        var augmentation = generator(stream: "transform", refresh: augmentationRefresh, sampleID: streamSampleID, epoch: effectiveEpoch)
        visits += 1
        let x: Int, y: Int
        if !centerCrop, cropSamplerVersion == 2 {
            let columns = width - size + 1, rows = height - size + 1
            let (count, overflow) = columns.multipliedReportingOverflow(by: rows)
            guard !overflow else { throw NativeIOError.invalid("Native crop dimensions are too large.") }
            let occurrence: Int
            if cropRefresh == "per_run" {
                occurrence = repeatSlot
            } else if cropRefresh == "per_epoch" {
                let (scaled, mulOverflow) = effectiveEpoch.multipliedReportingOverflow(by: perEpochSlots)
                let base = mulOverflow ? (effectiveEpoch % count) * (perEpochSlots % count) : scaled
                occurrence = base &+ repeatSlot
            } else {
                occurrence = cropVisits?[sampleID] ?? 0
            }
            let origin = permutedOrigin(((occurrence % count) + count) % count, count: count, sampleID: sampleID,
                                        width: width, height: height, size: size)
            x = origin % columns; y = origin / columns
            if cropRefresh == "per_sample" {
                if cropVisits == nil { cropVisits = [:] }
                cropVisits?[sampleID] = (occurrence + 1) % count
            }
        } else {
            x = centerCrop ? (width - size) / 2 : crop.integer(width - size + 1)
            y = centerCrop ? (height - size) / 2 : crop.integer(height - size + 1)
        }
        let horizontal = flip && augmentation.integer(2) == 1
        let vertical = flip && augmentation.integer(2) == 1
        let turns = rotate ? augmentation.integer(4) : 0
        return NativeCropTransform(x: x, y: y, size: size, horizontalFlip: horizontal, verticalFlip: vertical, quarterTurns: turns)
    }
    private func permutedOrigin(_ index: Int, count: Int, sampleID: String, width: Int, height: Int, size: Int) -> Int {
        guard count > 1 else { return 0 }
        // Cycle walking a permutation on a power-of-two domain gives a
        // permutation on exactly `count` values. No image-sized state is saved.
        let digest = SHA256.hash(data: Data("\(seed)|native-crop-v2|\(sampleID)|\(width)|\(height)|\(size)".utf8))
        var keys = NativeCropRandom(state: digest.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
        let bits = Int.bitWidth - (count - 1).leadingZeroBitCount
        let mask = (UInt64(1) << bits) - 1
        let a = keys.next() | 1, b = keys.next(), c = keys.next() | 1, d = keys.next()
        var value = UInt64(index)
        repeat {
            value = (value &* a &+ b) & mask
            value ^= value >> max(1, bits / 2)
            value = (value &* c &+ d) & mask
            value ^= value >> max(1, bits / 3)
        } while value >= UInt64(count)
        return Int(value)
    }
    private func generator(stream: String, refresh: String, sampleID: String, epoch: Int) -> NativeCropRandom {
        let period = refresh == "per_run" ? 0 : epoch
        let occurrence = refresh == "per_sample" ? visits : 0
        let digest = SHA256.hash(data: Data("\(seed)|\(stream)|\(sampleID)|\(period)|\(occurrence)".utf8))
        let value = digest.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        return NativeCropRandom(state: value)
    }
}

private struct NativeCropRandom {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var value = state
        value = (value ^ (value >> 30)) &* 0xbf58476d1ce4e5b9
        value = (value ^ (value >> 27)) &* 0x94d049bb133111eb
        return value ^ (value >> 31)
    }
    mutating func integer(_ upperBound: Int) -> Int {
        // Rejection sampling avoids biased crop positions for arbitrary bounds.
        let bound = UInt64(upperBound), limit = UInt64.max - UInt64.max % bound
        var value = next()
        while value >= limit { value = next() }
        return Int(value % bound)
    }
}
