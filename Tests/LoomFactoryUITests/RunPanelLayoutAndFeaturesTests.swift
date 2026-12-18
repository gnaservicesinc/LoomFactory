import AppKit
import Foundation
import ImageIO
import LoomCore
import Metal
import SwiftUI
import Testing
import UniformTypeIdentifiers
@testable import LoomFactory

@Suite(.serialized)
struct RunPanelLayoutAndFeaturesTests {
    @Test
    func trainingRunMetricsIncludesStepLossAndHasLiveMetricsFlag() {
        let empty = TrainingRunMetrics(events: [])
        #expect(!empty.hasLiveMetrics)

        let metrics = TrainingRunMetrics(events: [
            .init(type: "started", message: "Starting", parameterCount: 120_000, effectiveBatchSize: 4),
            .init(type: "progress", message: "Step", epoch: 1, loss: 0.25, learningRate: 0.0002,
                  stepLoss: 0.19, rollingLoss: 0.22, update: 3, totalUpdates: 10,
                  gradientNorm: 0.45, gradientClipThreshold: 1.0)
        ])
        #expect(metrics.hasLiveMetrics)
        #expect(metrics.trainingLoss == 0.25)
        #expect(metrics.stepLoss == 0.19)
        #expect(metrics.rollingLoss == 0.22)
        #expect(metrics.learningRate == 0.0002)
        #expect(metrics.update == 3)
        #expect(metrics.totalUpdates == 10)
        #expect(metrics.gradientNorm == 0.45)
        #expect(metrics.gradientClipThreshold == 1.0)
        #expect(metrics.parameterCount == 120_000)
        #expect(metrics.effectiveBatchSize == 4)
    }

    @Test @MainActor
    func trainingProgressViewGroupsLiveMetricsAndOmitsStaticSectionsWhenRequested() async throws {
        let app = NSApplication.shared
        let previousEnhancedUI = app.value(forKey: "accessibilityEnhancedUserInterface") ?? false
        app.setValue(true, forKey: "accessibilityEnhancedUserInterface")
        defer { app.setValue(previousEnhancedUI, forKey: "accessibilityEnhancedUserInterface") }

        let progress = TrainingProgress(
            stage: .training, currentImage: "stone / diff.png",
            epoch: 2, totalEpochs: 5, imageIndex: 1, imagesPerEpoch: 2,
            completedImages: 3, stepInEpoch: 1, stepsPerEpoch: 2,
            completedSteps: 3, totalSteps: 10, elapsedSeconds: 12, epochElapsedSeconds: 3,
            lastCycleSeconds: 2.1, averageCycleSeconds: 2.0,
            priorEpochs: 1, priorSteps: 2, priorElapsedSeconds: 8,
            stepLoss: 0.19, rollingLoss: 0.21, latestGradientNorm: 0.45
        )
        let metrics = TrainingRunMetrics(events: [
            .init(type: "started", message: "Start", parameterCount: 100_000, effectiveBatchSize: 2),
            .init(type: "progress", message: "Step", epoch: 2, loss: 0.24, learningRate: 0.0003,
                  stepLoss: 0.19, rollingLoss: 0.21, update: 3, totalUpdates: 10,
                  gradientNorm: 0.45, gradientClipThreshold: 1.0)
        ])

        let view = TrainingProgressView(progress: progress, isRunning: true, metrics: metrics, showStaticSections: false)
            .frame(width: 300).padding(12)
        let host = NSHostingView(rootView: view)
        let window = NSWindow(contentRect: NSRect(x: -20_000, y: -20_000, width: 324, height: 800),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.orderFrontRegardless()
        defer { window.close() }

        try await Task.sleep(for: .milliseconds(100))
        host.layoutSubtreeIfNeeded()
        #expect(findElement(in: host, identifier: "training.progress.trainingLoss") != nil)
        #expect(findElement(in: host, identifier: "training.progress.stepLoss") != nil)
        #expect(findElement(in: host, identifier: "training.progress.rollingLoss") != nil)
        #expect(findElement(in: host, identifier: "training.progress.learningRate") != nil)
        #expect(findElement(in: host, identifier: "training.progress.cycleCount") != nil)
        #expect(findElement(in: host, identifier: "training.progress.gradientNorm") != nil)
        #expect(findElement(in: host, identifier: "training.progress.gradientClipThreshold") != nil)
        // Prior training card is omitted here because RunPanel puts static details under the collapsed dropdown.
        #expect(findElement(in: host, identifier: "training.progress.priorSteps") == nil)
    }

    @Test @MainActor
    func materialsTrainingTabsAndRunPanelExposeExclusionsPerResVisitsAuditAndCollapsedStaticDetails() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ui-features-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        for (folderName, category) in [("stone_01", "Stone"), ("wood_01", "Wood")] {
            let matDir = root.appendingPathComponent(folderName, isDirectory: true)
            try FileManager.default.createDirectory(at: matDir, withIntermediateDirectories: true)
            for size in [64, 128] {
                for (role, suffix) in [(MapRole.diffuse, "diff"), (.depth, "disp"), (.normal, "nor_gl"), (.roughness, "rough")] {
                    let file = matDir.appendingPathComponent("\(folderName)_\(suffix)_\(size).png")
                    let pixels = Data(repeating: 128, count: size * size * 4)
                    let provider = try #require(CGDataProvider(data: pixels as CFData))
                    let image = try #require(CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                        bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
                    let dst = try #require(CGImageDestinationCreateWithURL(file as CFURL, UTType.png.identifier as CFString, 1, nil))
                    CGImageDestinationAddImage(dst, image, nil)
                    #expect(CGImageDestinationFinalize(dst))
                    try ImageMetadataStore.write(.init(pairingKey: "\(folderName)_\(size)", role: role, category: category,
                        normalConvention: role == .normal ? "opengl" : nil), to: file)
                }
            }
        }

        let model = FactoryModel(rememberSourceFolder: false)
        model.openFolder(root)
        for _ in 0..<200 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        let snapshot = try #require(model.snapshot)
        let stoneID = ImageMetadataStore.categoryID("Stone")
        model.selectedDatasetID = stoneID
        model.settings.training.imageSize = 64
        model.settings.training.sourceResolutionLevels = 0

        let app = NSApplication.shared
        let previousEnhancedUI = app.value(forKey: "accessibilityEnhancedUserInterface") ?? false
        app.setValue(true, forKey: "accessibilityEnhancedUserInterface")
        defer { app.setValue(previousEnhancedUI, forKey: "accessibilityEnhancedUserInterface") }

        let window = NSWindow(contentRect: NSRect(x: -20_000, y: -20_000, width: 1120, height: 900),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        defer { window.close() }

        // 1. Materials tab: MaterialSelectionViewer has all 4 trainer exclusion checkboxes and toggling updates source counts.
        #expect(model.selectedMaterialBrowserRow != nil)
        let selectedImages = try #require(model.selectedMaterialBrowserRow?.images)
        let initialPBRCount = model.selectedDatasetSourceCounts
        #expect(initialPBRCount.images > 0)
        let materialsHost = try await hostView(MaterialSelectionViewer(model: model), size: NSSize(width: 720, height: 640), in: window)
        #expect(findElement(in: materialsHost, identifier: "materials.markReviewed") != nil)
        for type in TrainingModelType.allCases {
            #expect(findElement(in: materialsHost, identifier: "materials.exclude.\(type.rawValue)") != nil)
        }
        model.setMaterialExcludedTrainers(imageIDs: selectedImages.map(\.id), modelType: .pbr, excluded: true)
        for _ in 0..<200 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.errorMessage == nil)
        #expect(model.selectedDatasetSourceCounts.images < initialPBRCount.images)
        model.setMaterialExcludedTrainers(imageIDs: selectedImages.map(\.id), modelType: .pbr, excluded: false)
        for _ in 0..<200 {
            if !model.busy { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(model.selectedDatasetSourceCounts.images == initialPBRCount.images)

        // 2. Training tab: Per-resolution visit controls for native 64x64 and 128x128.
        let trainingHost = try await hostView(TrainingPanel(model: model), size: NSSize(width: 720, height: 2200), in: window)
        #expect(findElement(in: trainingHost, identifier: "training.visits.64x64") != nil)
        #expect(findElement(in: trainingHost, identifier: "training.visits.128x128") != nil)

        // 3. All training tabs show RunPanel (including dataset audit button) even when idle.
        for tabView in [
            AnyView(DiffuseGeneratorWorkspace(model: model, snapshot: snapshot)),
            AnyView(MissingMapsWorkspace(model: model, snapshot: snapshot)),
            AnyView(ClassifierWorkspace(model: model)),
            AnyView(PhotoTrainingWorkspace(model: model, train: { _ in }, generatePairs: { _ in }))
        ] {
            let tabHost = try await hostView(tabView, size: NSSize(width: 1120, height: 900), in: window)
            #expect(findElement(in: tabHost, identifier: "training.datasetAudit") != nil)
        }

        // 4. Arm dataset audit, run a fast 1-epoch PBR run on Metal, and verify RunPanel layout.
        if MTLCreateSystemDefaultDevice() != nil {
            model.settings.training = TrainingSettings(
                imageSize: 64, sourceResolutionLevels: 1, epochs: 1, batchSize: 1,
                shuffleEachEpoch: false, seed: 13, modelWidth: 8, modelBlocks: 1,
                validationFraction: 0, modelArchitecture: TrainingNetwork.compactNAFV2Shared.rawValue
            )
            model.setTrainingStartMode(.fresh)
            model.toggleDatasetAudit()
            #expect(model.datasetAuditArmedForNextRun)

            model.trainMap()
            await model.waitForTrainingToFinish()
            #expect(model.errorMessage == nil)
            let auditDir = try #require(model.lastDatasetAuditDirectory)
            #expect(FileManager.default.fileExists(atPath: auditDir.appendingPathComponent("epoch-0001").path))

            let runPanelHost = try await hostView(RunPanel(model: model), size: NSSize(width: 340, height: 900), in: window)
            #expect(findElement(in: runPanelHost, identifier: "training.datasetAudit") != nil)
            #expect(findElement(in: runPanelHost, identifier: "training.revealDatasetAudit") != nil)
            #expect(findElement(in: runPanelHost, identifier: "training.progress.trainingLoss") != nil)
            #expect(findElement(in: runPanelHost, identifier: "training.progress.rollingLoss") != nil)
            #expect(findElement(in: runPanelHost, identifier: "training.progress.learningRate") != nil)
            #expect(findElement(in: runPanelHost, identifier: "training.progress.cycleCount") != nil)
            #expect(findElement(in: runPanelHost, identifier: "training.staticDetails") != nil)
            // Static details are collapsed by default, so parameterCount is not exposed until expanded.
            #expect(findElement(in: runPanelHost, identifier: "training.progress.parameterCount") == nil)
        }
    }

    @MainActor
    private func hostView<V: View>(_ rootView: V, size: NSSize, in window: NSWindow) async throws -> NSHostingView<V> {
        let host = NSHostingView(rootView: rootView)
        window.setContentSize(size)
        window.contentView = host
        host.frame = NSRect(origin: .zero, size: size)
        window.orderFrontRegardless()
        try await Task.sleep(for: .milliseconds(150))
        window.layoutIfNeeded()
        host.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
        if let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) {
            host.cacheDisplay(in: host.bounds, to: bitmap)
        }
        try await Task.sleep(for: .milliseconds(50))
        return host
    }

    @MainActor
    private func findElement(in root: AnyObject, identifier: String) -> AnyObject? {
        if let view = root as? NSView, let found = findNSView(in: view, identifier: identifier) {
            return found
        }
        var visited = Set<ObjectIdentifier>()
        return search(root, identifier: identifier, visited: &visited)
    }

    @MainActor
    private func findNSView(in view: NSView, identifier: String) -> NSView? {
        if view.accessibilityIdentifier() == identifier { return view }
        for subview in view.subviews {
            if let found = findNSView(in: subview, identifier: identifier) { return found }
        }
        return nil
    }

    @MainActor
    private func search(_ node: AnyObject, identifier: String, visited: inout Set<ObjectIdentifier>) -> AnyObject? {
        let oid = ObjectIdentifier(node)
        guard visited.insert(oid).inserted else { return nil }
        if let obj = node as? NSObject, obj.responds(to: #selector(NSAccessibilityProtocol.accessibilityIdentifier)) {
            let imp = obj.method(for: #selector(NSAccessibilityProtocol.accessibilityIdentifier))
            typealias Getter = @convention(c) (AnyObject, Selector) -> Unmanaged<AnyObject>?
            if let value = unsafeBitCast(imp, to: Getter.self)(obj, #selector(NSAccessibilityProtocol.accessibilityIdentifier))?.takeUnretainedValue() as? String,
               value == identifier {
                return node
            }
        }
        var children: [Any] = []
        if let obj = node as? NSObject, obj.responds(to: #selector(NSAccessibilityProtocol.accessibilityChildren)) {
            let imp = obj.method(for: #selector(NSAccessibilityProtocol.accessibilityChildren))
            typealias Getter = @convention(c) (AnyObject, Selector) -> Unmanaged<AnyObject>?
            if let listed = unsafeBitCast(imp, to: Getter.self)(obj, #selector(NSAccessibilityProtocol.accessibilityChildren))?.takeUnretainedValue() as? [Any] {
                children.append(contentsOf: listed)
            }
        }
        if let view = node as? NSView {
            children.append(contentsOf: view.subviews)
        }
        for child in children {
            if let found = search(child as AnyObject, identifier: identifier, visited: &visited) {
                return found
            }
        }
        return nil
    }
}
