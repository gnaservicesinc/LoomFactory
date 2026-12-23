import CoreGraphics
import Foundation
import ImageIO
import LoomNative
import Metal
import UniformTypeIdentifiers
import XCTest
@testable import LoomCore

final class RequestedFeaturesTests: XCTestCase {
    func testJointPBRRechecksThePreparedMapsButAllowsReviewEdits() async throws {
        let root = try makeMultiCategoryCorpus()
        defer { try? FileManager.default.removeItem(at: root) }
        let project = try LoomProject(sourceFolder: root)
        let snapshot = try await project.snapshot()
        let plan = DiffuseGeneratorPlan.plan(images: snapshot.images, datasetID: ImageMetadataStore.categoryID("Bricks"),
            settings: makeDiffuseSettings(size: 64, targetMode: .jointPBR))
        let sample = try XCTUnwrap(plan.samples.first)
        let normal = try XCTUnwrap(sample.normalFile)
        var tag = try XCTUnwrap(ImageMetadataStore.read(normal))
        tag.verified.toggle()
        tag.note = "Reviewed during training"
        try ImageMetadataStore.write(tag, to: normal)
        try sample.verifyTrainingTags(jointPBR: true)
        for change in ["pair", "convention", "identity"] {
            var changed = tag
            switch change {
            case "pair": changed.pairingKey = "different material"
            case "convention": changed.normalConvention = "DirectX"
            default: changed.id = UUID().uuidString
            }
            try ImageMetadataStore.write(changed, to: normal)
            XCTAssertThrowsError(try sample.verifyTrainingTags(jointPBR: true), change)
        }
    }

    func testExclusionsDefaultOffPropagateAcrossMaterialAndCategoryAndFilterAllFourTrainers() async throws {
        let root = try makeMultiCategoryCorpus()
        defer { try? FileManager.default.removeItem(at: root) }

        let project = try LoomProject(sourceFolder: root)
        let initial = try await project.snapshot()
        XCTAssertTrue(initial.images.allSatisfy { $0.excludedTrainers.isEmpty }, "Exclusions must default to off")

        let bricksID = ImageMetadataStore.categoryID("Bricks")
        let woodID = ImageMetadataStore.categoryID("Wood")

        // Verify all 4 trainers initially see both categories across 64 and 128 resolutions.
        let pbrBricksInitial = try XCTUnwrap(initial.trainingPlan(datasetID: bricksID, map: .depth, settings: .init(imageSize: 64, sourceResolutionLevels: 0, validationFraction: 0)))
        XCTAssertEqual(pbrBricksInitial.totalPairCount, 4) // 2 materials x 2 resolutions
        let diffBricksInitial = DiffuseGeneratorPlan.plan(images: initial.images, datasetID: bricksID, settings: makeDiffuseSettings(size: 64))
        XCTAssertEqual(diffBricksInitial.trainingCount, 4)
        let missingInitial = MissingMapsPlan.plan(images: initial.images, datasetID: "", settings: makeMissingMapsSettings(size: 64))
        XCTAssertEqual(missingInitial.trainingCount, 6) // 3 materials x 2 resolutions
        let classifierInitial = ClassifierDataPlan(images: initial.images, settings: makeClassifierSettings(size: 64))
        XCTAssertEqual(classifierInitial.categories.count, 2)
        XCTAssertEqual(classifierInitial.materialCount, 3)

        // Exclude one material in Bricks from PBR only; every resolution/map in that folder must be updated.
        let brickA64Diffuse = try XCTUnwrap(initial.images.first {
            $0.category == "Bricks" && $0.role == .diffuse && $0.url.path.contains("brick_a") && $0.width == 64
        })
        try await project.setMaterialExcludedTrainers(imageIDs: [brickA64Diffuse.id], modelType: .pbr, excluded: true)

        let afterMaterialPBR = try await project.snapshot()
        let brickAImages = afterMaterialPBR.images.filter { $0.url.path.contains("brick_a") }
        XCTAssertEqual(brickAImages.count, 8) // 4 roles x 2 resolutions
        XCTAssertTrue(brickAImages.allSatisfy { $0.excludedTrainers == [.pbr] })

        // PBR sees only brick_b (2 resolutions), while Diffuse Gen / Missing Maps / Classifier still see brick_a!
        let pbrAfterMaterial = try XCTUnwrap(afterMaterialPBR.trainingPlan(datasetID: bricksID, map: .depth, settings: .init(imageSize: 64, sourceResolutionLevels: 0, validationFraction: 0)))
        XCTAssertEqual(pbrAfterMaterial.totalPairCount, 2)
        XCTAssertTrue(pbrAfterMaterial.training.allSatisfy { $0.input.url.path.contains("brick_b") })
        XCTAssertEqual(afterMaterialPBR.datasets.first(where: { $0.id == bricksID })?.pairCounts["depth"], 2)

        XCTAssertEqual(DiffuseGeneratorPlan.plan(images: afterMaterialPBR.images, datasetID: bricksID, settings: makeDiffuseSettings(size: 64)).trainingCount, 4)
        XCTAssertEqual(MissingMapsPlan.plan(images: afterMaterialPBR.images, datasetID: "", settings: makeMissingMapsSettings(size: 64)).trainingCount, 6)
        XCTAssertEqual(ClassifierDataPlan(images: afterMaterialPBR.images, settings: makeClassifierSettings(size: 64)).materialCount, 3)

        // Exclude whole Bricks category from Diffuse Gen and Classifier, and Wood from Missing Maps.
        try await project.setCategoryExcludedTrainers(datasetID: bricksID, modelType: .diffuseGenerator, excluded: true)
        try await project.setCategoryExcludedTrainers(datasetID: bricksID, modelType: .classifier, excluded: true)
        try await project.setCategoryExcludedTrainers(datasetID: woodID, modelType: .missingMaps, excluded: true)

        let afterCategory = try await project.snapshot()
        // Diffuse Gen on Bricks is completely invisible (diffuseOnly & jointPBR), Wood still visible.
        XCTAssertEqual(DiffuseGeneratorPlan.plan(images: afterCategory.images, datasetID: bricksID, settings: makeDiffuseSettings(size: 64, targetMode: .diffuseOnly)).trainingCount, 0)
        XCTAssertEqual(DiffuseGeneratorPlan.plan(images: afterCategory.images, datasetID: bricksID, settings: makeDiffuseSettings(size: 64, targetMode: .jointPBR)).trainingCount, 0)
        XCTAssertEqual(DiffuseGeneratorPlan.plan(images: afterCategory.images, datasetID: woodID, settings: makeDiffuseSettings(size: 64, targetMode: .jointPBR)).trainingCount, 2)

        // Missing Maps omits Wood at all resolutions, still includes Bricks (4 pairs).
        let missingAfter = MissingMapsPlan.plan(images: afterCategory.images, datasetID: "", settings: makeMissingMapsSettings(size: 64))
        XCTAssertEqual(missingAfter.trainingCount, 4)
        XCTAssertTrue(missingAfter.training.allSatisfy { $0.category == "Bricks" })

        // Classifier omits Bricks completely, leaving only Wood (1 category).
        let classifierAfter = ClassifierDataPlan(images: afterCategory.images, settings: makeClassifierSettings(size: 64))
        XCTAssertEqual(classifierAfter.categories.map(\.name), ["Wood"])
        XCTAssertEqual(classifierAfter.materialCount, 1)

        // Re-enabling PBR on brick_a clears the PBR exclusion across all images in brick_a.
        try await project.setMaterialExcludedTrainers(imageIDs: [brickA64Diffuse.id], modelType: .pbr, excluded: false)
        let reEnabled = try await project.snapshot()
        let pbrRestored = try XCTUnwrap(reEnabled.trainingPlan(datasetID: bricksID, map: .depth, settings: .init(imageSize: 64, sourceResolutionLevels: 0, validationFraction: 0)))
        XCTAssertEqual(pbrRestored.totalPairCount, 4)
    }

    func testPerResolutionVisitsAllowNativeZeroMultipleAndDistinctCountsAcrossAllPlans() async throws {
        let root = try makeMultiCategoryCorpus()
        defer { try? FileManager.default.removeItem(at: root) }
        let project = try LoomProject(sourceFolder: root)
        let snapshot = try await project.snapshot()
        let bricksID = ImageMetadataStore.categoryID("Bricks")

        // Test validation bounds (0...64).
        var invalid = TrainingSettings(imageSize: 64, visitsPerResolution: ["64x64": -1])
        XCTAssertNotNil(invalid.validationIssue)
        invalid.visitsPerResolution = ["64x64": 65]
        XCTAssertNotNil(invalid.validationIssue)
        invalid.visitsPerResolution = ["64x64": 0]
        XCTAssertNil(invalid.validationIssue)

        // Test PBR plan: native 64x64 = 3, 128x128 = 0 (2 materials in Bricks -> 6 visits/epoch).
        let pbrSettings = TrainingSettings(
            imageSize: 64, sourceResolutionLevels: 0, epochs: 2, batchSize: 1,
            validationFraction: 0, visitsPerResolution: ["64x64": 3, "128x128": 0]
        )
        let pbrPlan = try XCTUnwrap(snapshot.trainingPlan(datasetID: bricksID, map: .depth, settings: pbrSettings))
        XCTAssertEqual(pbrPlan.eligiblePairCount, 4)
        XCTAssertEqual(pbrPlan.trainingPairCount, 2)
        XCTAssertEqual(pbrPlan.epochTrainingVisits, 6)
        XCTAssertEqual(pbrPlan.trainingSampleVisits, 12)
        XCTAssertEqual(pbrPlan.resolutions.first { $0.width == 64 }?.visitsPerEpoch, 6)
        XCTAssertEqual(pbrPlan.resolutions.first { $0.width == 128 }?.visitsPerEpoch, 0)

        // Test Diffuse Generator plan: native 64x64 = 0, 128x128 = 4 (2 materials -> 8 visits/epoch).
        var diffSettings = makeDiffuseSettings(size: 64)
        diffSettings.visitsPerResolution = ["64x64": 0, "128x128": 4]
        let diffPlan = DiffuseGeneratorPlan.plan(images: snapshot.images, datasetID: bricksID, settings: diffSettings)
        XCTAssertEqual(diffPlan.eligibleCount, 4)
        XCTAssertEqual(diffPlan.training.map(\.width), [128, 128])
        XCTAssertEqual(diffPlan.epochTrainingVisits, 8)
        XCTAssertEqual(diffPlan.resolutions.first { $0.width == 64 }?.visitsPerEpoch, 0)
        XCTAssertEqual(diffPlan.resolutions.first { $0.width == 128 }?.visitsPerEpoch, 8)

        // Test Missing Maps plan: native 64x64 = 2, 128x128 = 5 (3 materials -> 6 + 15 = 21 visits/epoch).
        var mmSettings = makeMissingMapsSettings(size: 64)
        mmSettings.visitsPerResolution = ["64x64": 2, "128x128": 5]
        let mmPlan = MissingMapsPlan.plan(images: snapshot.images, datasetID: "", settings: mmSettings)
        XCTAssertEqual(mmPlan.epochTrainingVisits, 21)

        // Backwards-compatible Codable decoding when visitsPerResolution is omitted.
        let encodedTraining = try JSONEncoder().encode(pbrSettings)
        let decodedTraining = try JSONDecoder().decode(TrainingSettings.self, from: encodedTraining)
        XCTAssertEqual(decodedTraining.visitsPerResolution, ["64x64": 3, "128x128": 0])

        let legacyJSON = Data("{\"imageSize\":64,\"epochs\":2}".utf8)
        let decodedLegacy = try JSONDecoder().decode(TrainingSettings.self, from: legacyJSON)
        XCTAssertEqual(decodedLegacy.visitsPerResolution, [:])

        // Verify live GPU training honors per-resolution exposure counts (native 64x64 = 2, 128x128 = 0 -> 2*2=4 updates/epoch).
        if MTLCreateSystemDefaultDevice() != nil {
            var trainSettings = TrainingSettings(
                imageSize: 64, sourceResolutionLevels: 0, epochs: 1, batchSize: 1,
                shuffleEachEpoch: false, seed: 19, modelWidth: 8, modelBlocks: 1,
                validationFraction: 0, modelArchitecture: NativeArchitecture.compactV2SharedIdentifier,
                visitsPerResolution: ["64x64": 2, "128x128": 0]
            )
            let artifact = try await project.trainMap(datasetID: bricksID, map: .depth, settings: trainSettings, progress: { _ in })
            let modelJSON = try NativeFactoryTraining.json(artifact.directory.appendingPathComponent("model.json"))
            let trainingInfo = try XCTUnwrap(modelJSON["training"] as? [String: Any])
            XCTAssertEqual(trainingInfo["updates"] as? Int, 4)

            // All zero visits must fail cleanly.
            trainSettings.visitsPerResolution = ["64x64": 0, "128x128": 0]
            do {
                _ = try await project.trainMap(datasetID: bricksID, map: .depth, settings: trainSettings, progress: { _ in })
                XCTFail("Expected training with zero visits per epoch to throw")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("1 or more visits"))
            }
        }
    }

    func testDatasetAuditSessionCreatesSeparateFoldersAndWritesExactEXRTensorsPerEpoch() async throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("audit-control-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let control = TrainingRunControl(runID: "run-1", auditRoot: tempRoot, auditOnStart: false)
        XCTAssertNil(control.activeDatasetAuditDirectory())

        let session1 = try control.startDatasetAudit()
        XCTAssertTrue(session1.lastPathComponent.hasPrefix("audit-001-"))
        XCTAssertEqual(control.activeDatasetAuditDirectory(), session1)
        control.stopDatasetAudit()
        XCTAssertNil(control.activeDatasetAuditDirectory())

        let session2 = try control.startDatasetAudit()
        XCTAssertTrue(session2.lastPathComponent.hasPrefix("audit-002-"))
        XCTAssertNotEqual(session1, session2)

        // Verify DatasetAuditWriter records exact Float32 planar values in presentation order.
        let cancellation = NativeCancellation()
        let sample = ClassifierSample(
            folder: tempRoot.appendingPathComponent("brick_a"),
            file: tempRoot.appendingPathComponent("brick_a/diff.png"),
            imageID: "img-1", category: "Bricks", categoryID: "bricks", width: 2, height: 2
        )
        // Planar NCHW RGB: R=[0.1, 0.2, 0.3, 0.4], G=[0.5, 0.6, 0.7, 0.8], B=[-0.25, 0.0, 1.25, 0.9]
        let rgb: [Float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.25, 0.0, 1.25, 0.9]
        try DatasetAuditWriter.recordClassifierSample(
            sessionDir: session1, epoch: 1, order: 2,
            sample: sample, view: 0, orientation: 5, rgb: rgb, width: 2, height: 2, cancellation: cancellation
        )
        let epoch1Dir = session1.appendingPathComponent("epoch-0001")
        let files = try FileManager.default.contentsOfDirectory(atPath: epoch1Dir.path).sorted()
        XCTAssertTrue(files.contains("0002_Bricks_brick_a_diff.exr"))
        XCTAssertTrue(files.contains("order.jsonl"))
        let exr = try readUncompressedEXR(epoch1Dir.appendingPathComponent("0002_Bricks_brick_a_diff.exr"))
        XCTAssertEqual(exr.width, 2)
        XCTAssertEqual(exr.height, 2)
        XCTAssertEqual(exr.channelNames, ["B", "G", "R"])
        // EXR channels are stored alphabetically (B, G, R)
        XCTAssertEqual(exr.planes[0], [Float(-0.25), 0.0, 1.25, 0.9].map(\.bitPattern))
        XCTAssertEqual(exr.planes[1], [Float(0.5), 0.6, 0.7, 0.8].map(\.bitPattern))
        XCTAssertEqual(exr.planes[2], [Float(0.1), 0.2, 0.3, 0.4].map(\.bitPattern))

        // End-to-end training test with Dataset Auditing enabled for 2 epochs.
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let corpus = try makeMultiCategoryCorpus(resolutions: [64])
        defer { try? FileManager.default.removeItem(at: corpus) }
        let project = try LoomProject(sourceFolder: corpus)
        let bricksID = ImageMetadataStore.categoryID("Bricks")
        let trainSettings = TrainingSettings(
            imageSize: 64, sourceResolutionLevels: 1, epochs: 2, batchSize: 1,
            shuffleEachEpoch: false, flipCrops: true, seed: 7,
            modelWidth: 8, modelBlocks: 1, validationFraction: 0,
            modelArchitecture: NativeArchitecture.compactV2SharedIdentifier
        )
        let artifact = try await project.trainMap(
            datasetID: bricksID, map: .depth, settings: trainSettings, auditOnStart: true, progress: { _ in }
        )
        let auditsRoot = artifact.directory.appendingPathComponent("dataset-audits")
        let auditSessions = try FileManager.default.contentsOfDirectory(at: auditsRoot, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("audit-001-") }
        XCTAssertEqual(auditSessions.count, 1)
        let runAudit = try XCTUnwrap(auditSessions.first)
        for epochIdx in 1...2 {
            let epochDir = runAudit.appendingPathComponent(String(format: "epoch-%04d", epochIdx))
            let epochFiles = try FileManager.default.contentsOfDirectory(atPath: epochDir.path).sorted()
            let exrFiles = epochFiles.filter { $0.hasSuffix(".exr") }
            // 2 materials x (1 input + 1 target) = 4 EXRs per epoch, numbered 0001_... and 0002_...
            XCTAssertEqual(exrFiles.count, 4)
            XCTAssertTrue(exrFiles.contains { $0.hasPrefix("0001_") && $0.hasSuffix("_input.exr") })
            XCTAssertTrue(exrFiles.contains { $0.hasPrefix("0001_") && $0.hasSuffix("_target_depth.exr") })
            XCTAssertTrue(exrFiles.contains { $0.hasPrefix("0002_") && $0.hasSuffix("_input.exr") })
            XCTAssertTrue(exrFiles.contains { $0.hasPrefix("0002_") && $0.hasSuffix("_target_depth.exr") })
            for exrName in exrFiles {
                let inspected = try readUncompressedEXR(epochDir.appendingPathComponent(exrName))
                XCTAssertEqual(inspected.width, 64)
                XCTAssertEqual(inspected.height, 64)
            }
        }
    }

    private func makeDiffuseSettings(size: Int, targetMode: DiffuseGeneratorTargetMode = .diffuseOnly) -> DiffuseGeneratorSettings {
        var s = DiffuseGeneratorSettings()
        s.imageSize = size
        s.sourceResolutionLevels = 0
        s.targetMode = targetMode
        return s
    }

    private func makeMissingMapsSettings(size: Int) -> MissingMapsSettings {
        var s = MissingMapsSettings()
        s.imageSize = size
        s.sourceResolutionLevels = 0
        return s
    }

    private func makeClassifierSettings(size: Int) -> ClassifierSettings {
        var s = ClassifierSettings()
        s.imageSize = size
        return s
    }

    private func makeMultiCategoryCorpus(resolutions: [Int] = [64, 128]) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("requested-features-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let specs: [(folder: String, category: String)] = [
            ("brick_a", "Bricks"),
            ("brick_b", "Bricks"),
            ("wood_a", "Wood")
        ]
        for spec in specs {
            let folder = root.appendingPathComponent(spec.folder, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for size in resolutions {
                let pairKey = "\(spec.folder)_\(size)"
                for (role, suffix, channels) in [
                    (MapRole.diffuse, "diff", 3),
                    (MapRole.normal, "nor_gl", 3),
                    (MapRole.roughness, "rough", 1),
                    (MapRole.depth, "disp", 1)
                ] {
                    let url = folder.appendingPathComponent("\(spec.folder)_\(suffix)_\(size).png")
                    let pixels = (0..<(channels * size * size)).map { Float($0 % 23) / 24.0 }
                    try ModelTestImage.writePNG(pixels, channels: channels, width: size, height: size, to: url)
                    try ImageMetadataStore.write(
                        ImageMetadata(pairingKey: pairKey, role: role, category: spec.category, normalConvention: role == .normal ? "opengl" : nil),
                        to: url
                    )
                }
            }
        }
        return root
    }

    private func readUncompressedEXR(_ url: URL) throws -> (width: Int, height: Int, channelNames: [String], channelTypes: [UInt32], planes: [[UInt32]]) {
        let data = try Data(contentsOf: url)
        var cursor = 0
        func integer<T: FixedWidthInteger>(_ type: T.Type, at offset: Int) throws -> T {
            return data.withUnsafeBytes { T(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: T.self)) }
        }
        func text() throws -> String {
            let end = data[cursor...].firstIndex(of: 0)!
            let value = String(decoding: data[cursor..<end], as: UTF8.self); cursor = end + 1; return value
        }
        XCTAssertEqual(try integer(UInt32.self, at: 0), 20_000_630)
        cursor = 8
        var width = 0, height = 0, names: [String] = [], types: [UInt32] = []
        while data[cursor] != 0 {
            let name = try text(), _ = try text()
            let size = Int(try integer(UInt32.self, at: cursor)); cursor += 4
            let end = cursor + size
            if name == "channels" {
                while data[cursor] != 0 {
                    names.append(try text()); types.append(try integer(UInt32.self, at: cursor)); cursor += 16
                }
            } else if name == "dataWindow" {
                width = Int(try integer(Int32.self, at: cursor + 8)) + 1
                height = Int(try integer(Int32.self, at: cursor + 12)) + 1
            }
            cursor = end
        }
        cursor += 1
        var planes = Array(repeating: [UInt32](repeating: 0, count: width * height), count: names.count)
        for y in 0..<height {
            let chunk = Int(try integer(UInt64.self, at: cursor + y * 8))
            for channel in names.indices {
                for x in 0..<width {
                    planes[channel][y * width + x] = try integer(UInt32.self, at: chunk + 8 + (channel * width + x) * 4)
                }
            }
        }
        return (width, height, names, types, planes)
    }
}
