import Foundation
import LoomNative

/// Records exact Float32 NCHW training-time tensor buffers as OpenEXR files
/// without reading from RAM pixel caches or copying source image files.
enum DatasetAuditWriter {
    static func epochDirectory(sessionDir: URL, epoch: Int, stage: String? = nil) throws -> URL {
        let suffix = stage.map { "-\(sanitizedComponent($0, fallback: "stage"))" } ?? ""
        let name = String(format: "epoch-%04d%@", max(1, epoch), suffix)
        let dir = sessionDir.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func recordPBRBatch(sessionDir: URL, epoch: Int, startOrder: Int,
                               pairs: [TrainingPair], crops: [NativeCropTransform],
                               map: MapRole, size: Int,
                               input: [Float], target: [Float],
                               cancellation: NativeCancellation) throws {
        let epochDir = try epochDirectory(sessionDir: sessionDir, epoch: epoch)
        let targetChannels = map == .normal ? 3 : 1
        for (idx, pair) in pairs.enumerated() {
            try cancellation.check()
            let order = startOrder + idx
            let material = sanitizedComponent(pair.input.url.deletingLastPathComponent().lastPathComponent)
            let stem = sanitizedComponent(pair.input.url.deletingPathExtension().lastPathComponent)
            let prefix = "\(orderPrefix(order))_\(material)_\(stem)"
            let inputName = "\(prefix)_input.exr"
            let targetName = "\(prefix)_target_\(map.rawValue).exr"

            let inSlice = slicePlanes(input, sampleIndex: idx, totalChannels: 3, channelOffset: 0, channelCount: 3, width: size, height: size)
            try NativeFloatEXR.write(inSlice, channels: 3, width: size, height: size,
                                     to: epochDir.appendingPathComponent(inputName), cancellation: cancellation)
            let targetSlice = slicePlanes(target, sampleIndex: idx, totalChannels: targetChannels, channelOffset: 0, channelCount: targetChannels, width: size, height: size)
            try NativeFloatEXR.write(targetSlice, channels: targetChannels, width: size, height: size,
                                     to: epochDir.appendingPathComponent(targetName), cancellation: cancellation)

            let crop = idx < crops.count ? crops[idx] : NativeCropTransform(x: 0, y: 0, size: size)
            var record: [String: Any] = [
                "order": order,
                "epoch": epoch,
                "trainer": "pbr",
                "map": map.rawValue,
                "material": pair.input.url.deletingLastPathComponent().lastPathComponent,
                "input_source": pair.input.url.lastPathComponent,
                "target_source": pair.target.url.lastPathComponent,
                "width": size,
                "height": size,
                "files": [inputName, targetName]
            ]
            mergeCropInfo(crop, into: &record)
            try appendManifest(to: epochDir, record: record)
        }
    }

    static func recordDiffuseBatch(sessionDir: URL, epoch: Int, stage: String?,
                                   startOrder: Int,
                                   samples: [DiffuseGeneratorSample],
                                   crops: [NativeCropTransform],
                                   times: [Float],
                                   targetMode: DiffuseGeneratorTargetMode,
                                   isRefiner: Bool,
                                   size: Int,
                                   inputChannels: Int,
                                   outputChannels: Int,
                                   input: [Float],
                                   target: [Float],
                                   cancellation: NativeCancellation) throws {
        let epochDir = try epochDirectory(sessionDir: sessionDir, epoch: epoch, stage: stage)
        let dataChannels = targetMode.dataChannels
        for (idx, sample) in samples.enumerated() {
            try cancellation.check()
            let order = startOrder + idx
            let material = sanitizedComponent(sample.folder.lastPathComponent)
            let stem = sanitizedComponent(sample.file.deletingPathExtension().lastPathComponent)
            let prefix = "\(orderPrefix(order))_\(material)_\(stem)"
            var writtenFiles: [String] = []

            if targetMode == .jointPBR && outputChannels == 8 {
                let groups: [(label: String, offset: Int, channels: Int)] = [
                    ("diffuse", 0, 3), ("normal", 3, 3), ("roughness", 6, 1), ("depth", 7, 1)
                ]
                for group in groups {
                    let xtName = "\(prefix)_input_xt_\(group.label).exr"
                    let xtSlice = slicePlanes(input, sampleIndex: idx, totalChannels: inputChannels,
                                              channelOffset: group.offset, channelCount: group.channels, width: size, height: size)
                    try NativeFloatEXR.write(xtSlice, channels: group.channels, width: size, height: size,
                                             to: epochDir.appendingPathComponent(xtName), cancellation: cancellation)
                    writtenFiles.append(xtName)

                    if isRefiner {
                        let condName = "\(prefix)_input_cond_\(group.label).exr"
                        let condSlice = slicePlanes(input, sampleIndex: idx, totalChannels: inputChannels,
                                                    channelOffset: dataChannels + group.offset, channelCount: group.channels, width: size, height: size)
                        try NativeFloatEXR.write(condSlice, channels: group.channels, width: size, height: size,
                                                 to: epochDir.appendingPathComponent(condName), cancellation: cancellation)
                        writtenFiles.append(condName)
                    }

                    let targetName = "\(prefix)_target_\(group.label).exr"
                    let tSlice = slicePlanes(target, sampleIndex: idx, totalChannels: outputChannels,
                                             channelOffset: group.offset, channelCount: group.channels, width: size, height: size)
                    try NativeFloatEXR.write(tSlice, channels: group.channels, width: size, height: size,
                                             to: epochDir.appendingPathComponent(targetName), cancellation: cancellation)
                    writtenFiles.append(targetName)
                }
            } else {
                let xtName = "\(prefix)_input_xt.exr"
                let xtSlice = slicePlanes(input, sampleIndex: idx, totalChannels: inputChannels,
                                          channelOffset: 0, channelCount: outputChannels, width: size, height: size)
                try NativeFloatEXR.write(xtSlice, channels: outputChannels, width: size, height: size,
                                         to: epochDir.appendingPathComponent(xtName), cancellation: cancellation)
                writtenFiles.append(xtName)

                if isRefiner {
                    let condName = "\(prefix)_input_cond.exr"
                    let condSlice = slicePlanes(input, sampleIndex: idx, totalChannels: inputChannels,
                                                channelOffset: dataChannels, channelCount: dataChannels, width: size, height: size)
                    try NativeFloatEXR.write(condSlice, channels: dataChannels, width: size, height: size,
                                             to: epochDir.appendingPathComponent(condName), cancellation: cancellation)
                    writtenFiles.append(condName)
                }

                let targetName = "\(prefix)_target.exr"
                let tSlice = slicePlanes(target, sampleIndex: idx, totalChannels: outputChannels,
                                         channelOffset: 0, channelCount: outputChannels, width: size, height: size)
                try NativeFloatEXR.write(tSlice, channels: outputChannels, width: size, height: size,
                                         to: epochDir.appendingPathComponent(targetName), cancellation: cancellation)
                writtenFiles.append(targetName)
            }

            if inputChannels > outputChannels + (isRefiner ? dataChannels : 0) {
                let tName = "\(prefix)_input_t.exr"
                let tSlice = slicePlanes(input, sampleIndex: idx, totalChannels: inputChannels,
                                          channelOffset: inputChannels - 1, channelCount: 1, width: size, height: size)
                try NativeFloatEXR.write(tSlice, channels: 1, width: size, height: size,
                                         to: epochDir.appendingPathComponent(tName), cancellation: cancellation)
                writtenFiles.append(tName)
            }

            let crop = idx < crops.count ? crops[idx] : NativeCropTransform(x: 0, y: 0, size: size)
            var record: [String: Any] = [
                "order": order,
                "epoch": epoch,
                "trainer": "diffuse_generator",
                "target_mode": targetMode.rawValue,
                "material": sample.folder.lastPathComponent,
                "source_file": sample.file.lastPathComponent,
                "width": size,
                "height": size,
                "files": writtenFiles
            ]
            if let stage { record["stage"] = stage }
            if idx < times.count { record["timestep"] = times[idx] }
            mergeCropInfo(crop, into: &record)
            try appendManifest(to: epochDir, record: record)
        }
    }

    static func recordMissingMapsBatch(sessionDir: URL, epoch: Int, startOrder: Int,
                                       items: [MissingMapsQuadruple], crops: [NativeCropTransform],
                                       size: Int, input: [Float], target: [Float],
                                       cancellation: NativeCancellation) throws {
        let epochDir = try epochDirectory(sessionDir: sessionDir, epoch: epoch)
        let area = size * size
        let groups: [(label: String, offset: Int, channels: Int, maskChannel: Int)] = [
            ("diffuse", 0, 3, 8),
            ("normal", 3, 3, 9),
            ("roughness", 6, 1, 10),
            ("depth", 7, 1, 11)
        ]
        for (idx, item) in items.enumerated() {
            try cancellation.check()
            let order = startOrder + idx
            let material = sanitizedComponent(item.folder.lastPathComponent)
            let stem = sanitizedComponent(item.diffuse.url.deletingPathExtension().lastPathComponent)
            let prefix = "\(orderPrefix(order))_\(material)_\(stem)"
            var writtenFiles: [String] = []
            var presentMaps: [String] = []

            for group in groups {
                let maskSlice = slicePlanes(input, sampleIndex: idx, totalChannels: 12,
                                            channelOffset: group.maskChannel, channelCount: 1, width: size, height: size)
                if let first = maskSlice.first, first > 0.5 {
                    presentMaps.append(group.label)
                }

                let inName = "\(prefix)_input_\(group.label).exr"
                let inSlice = slicePlanes(input, sampleIndex: idx, totalChannels: 12,
                                          channelOffset: group.offset, channelCount: group.channels, width: size, height: size)
                try NativeFloatEXR.write(inSlice, channels: group.channels, width: size, height: size,
                                         to: epochDir.appendingPathComponent(inName), cancellation: cancellation)
                writtenFiles.append(inName)

                let maskName = "\(prefix)_mask_\(group.label).exr"
                try NativeFloatEXR.write(maskSlice, channels: 1, width: size, height: size,
                                         to: epochDir.appendingPathComponent(maskName), cancellation: cancellation)
                writtenFiles.append(maskName)

                let targetName = "\(prefix)_target_\(group.label).exr"
                let targetSlice = slicePlanes(target, sampleIndex: idx, totalChannels: 8,
                                              channelOffset: group.offset, channelCount: group.channels, width: size, height: size)
                try NativeFloatEXR.write(targetSlice, channels: group.channels, width: size, height: size,
                                         to: epochDir.appendingPathComponent(targetName), cancellation: cancellation)
                writtenFiles.append(targetName)
            }
            _ = area

            let crop = idx < crops.count ? crops[idx] : NativeCropTransform(x: 0, y: 0, size: size)
            var record: [String: Any] = [
                "order": order,
                "epoch": epoch,
                "trainer": "missing_maps",
                "material": item.folder.lastPathComponent,
                "source_diffuse": item.diffuse.url.lastPathComponent,
                "present_maps": presentMaps,
                "width": size,
                "height": size,
                "files": writtenFiles
            ]
            mergeCropInfo(crop, into: &record)
            try appendManifest(to: epochDir, record: record)
        }
    }

    static func recordClassifierSample(sessionDir: URL, epoch: Int, order: Int,
                                       sample: ClassifierSample, view: Int, orientation: Int,
                                       rgb: [Float], width: Int, height: Int,
                                       cancellation: NativeCancellation) throws {
        try cancellation.check()
        let epochDir = try epochDirectory(sessionDir: sessionDir, epoch: epoch)
        let category = sanitizedComponent(sample.category)
        let material = sanitizedComponent(sample.folder.lastPathComponent)
        let stem = sanitizedComponent(sample.file.deletingPathExtension().lastPathComponent)
        let filename = "\(orderPrefix(order))_\(category)_\(material)_\(stem).exr"
        try NativeFloatEXR.write(rgb, channels: 3, width: width, height: height,
                                 to: epochDir.appendingPathComponent(filename), cancellation: cancellation)
        let record: [String: Any] = [
            "order": order,
            "epoch": epoch,
            "trainer": "classifier",
            "category": sample.category,
            "material": sample.folder.lastPathComponent,
            "source_file": sample.file.lastPathComponent,
            "view": view,
            "orientation": orientation,
            "width": width,
            "height": height,
            "files": [filename]
        ]
        try appendManifest(to: epochDir, record: record)
    }

    static func recordPhotoEnhancerSample(sessionDir: URL, epoch: Int, order: Int,
                                          inputName: String, width: Int, height: Int,
                                          input: [Float], target: [Float],
                                          cancellation: NativeCancellation) throws {
        try cancellation.check()
        let epochDir = try epochDirectory(sessionDir: sessionDir, epoch: epoch)
        let stem = sanitizedComponent(URL(fileURLWithPath: inputName).deletingPathExtension().lastPathComponent)
        let prefix = "\(orderPrefix(order))_\(stem)"
        let inFile = "\(prefix)_input.exr"
        let targetFile = "\(prefix)_target.exr"
        try NativeFloatEXR.write(input, channels: 3, width: width, height: height,
                                 to: epochDir.appendingPathComponent(inFile), cancellation: cancellation)
        try NativeFloatEXR.write(target, channels: 3, width: width, height: height,
                                 to: epochDir.appendingPathComponent(targetFile), cancellation: cancellation)
        let record: [String: Any] = [
            "order": order,
            "epoch": epoch,
            "trainer": "photo_enhancer",
            "source_file": inputName,
            "width": width,
            "height": height,
            "files": [inFile, targetFile]
        ]
        try appendManifest(to: epochDir, record: record)
    }

    static func slicePlanes(_ buffer: [Float], sampleIndex: Int, totalChannels: Int,
                            channelOffset: Int, channelCount: Int, width: Int, height: Int) -> [Float] {
        let area = width * height
        let start = sampleIndex * totalChannels * area + channelOffset * area
        let end = start + channelCount * area
        return Array(buffer[start..<end])
    }

    private static func mergeCropInfo(_ crop: NativeCropTransform, into record: inout [String: Any]) {
        record["crop_x"] = crop.x
        record["crop_y"] = crop.y
        record["crop_size"] = crop.size
        record["horizontal_flip"] = crop.horizontalFlip
        record["vertical_flip"] = crop.verticalFlip
        record["quarter_turns"] = crop.quarterTurns
    }

    private static func appendManifest(to epochDir: URL, record: [String: Any]) throws {
        guard JSONSerialization.isValidJSONObject(record) else { return }
        var line = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
        line.append(10)
        let manifest = epochDir.appendingPathComponent("order.jsonl")
        if !FileManager.default.fileExists(atPath: manifest.path) {
            FileManager.default.createFile(atPath: manifest.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: manifest)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: line)
    }

    private static func orderPrefix(_ order: Int) -> String {
        String(format: "%04d", max(1, order))
    }

    private static func sanitizedComponent(_ raw: String, fallback: String = "item") -> String {
        let cleaned = raw.map { ch -> Character in
            if ch.isLetter || ch.isNumber || ch == "-" || ch == "_" { return ch }
            return "_"
        }
        let trimmed = String(cleaned).trimmingCharacters(in: CharacterSet(charactersIn: "_-"))
        let base = trimmed.isEmpty ? fallback : trimmed
        return String(base.prefix(48))
    }
}
