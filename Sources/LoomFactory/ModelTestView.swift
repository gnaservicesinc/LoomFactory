import LoomCore
import SwiftUI
import UniformTypeIdentifiers

struct ModelTestView: View {
    @Bindable var model: FactoryModel
    @State private var imageZoom: ComparisonImageZoom = .fit
    @State private var choosingSource = false
    @State private var choosingBlenderExport = false
    @State private var inspectingCheckpoint = false
    @State private var comparingModels = false

    private var originalMap: ModelTestOriginalMap {
        model.testOriginalMap
    }

    var body: some View {
        VStack(alignment: .leading, spacing: FactoryStyle.spacing) {
            FactoryPanel("Test a model", subtitle: "Test images are center-cropped as needed to fit within 2,048 × 2,048 pixels. Originals stay unchanged.") {
                modelSelection
                inputSelection
                if model.selectedTestVersion?.settings?.modelArchitecture != "loom-factory-material-compact-naf-v1" {
                    Picker("Edge handling", selection: $model.testBoundaryHandling) {
                        Text("Use context; discard tile borders").tag(ModelTestBoundaryHandling.context)
                        Text("Legacy overlap blend (comparison)").tag(ModelTestBoundaryHandling.legacy)
                    }.disabled(model.testControlsLocked).accessibilityIdentifier("modelTest.boundaryHandling")
                }
                HStack(spacing: 12) {
                    Button("Run Model", systemImage: "play.fill") { model.testModel() }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(!model.canTestModel)
                        .accessibilityIdentifier("modelTest.run")
                    Button("Run This Run's Checkpoints", systemImage: "square.stack.3d.down.right") { model.testAllCheckpoints() }
                        .controlSize(.large).disabled(!model.canTestAllCheckpoints)
                        .accessibilityIdentifier("modelTest.runAllCheckpoints")
                    Button("Compare Two Runs…", systemImage: "rectangle.split.2x1") {
                        model.prepareModelComparison(from: model.selectedTestVersion, inputURL: model.testInputURL)
                        comparingModels = true
                    }.disabled(model.testControlsLocked || model.selectedTestVersion?.artifact == nil ||
                               model.testableModelVersions.filter { $0.artifact?.weightsPath != nil }.count < 2)
                        .accessibilityIdentifier("modelTest.compareRuns")
                    if model.isTesting {
                        ProgressView(value: model.testProgress).frame(width: 170)
                        Text(model.testStatus).font(.callout).foregroundStyle(.secondary)
                            .lineLimit(2).frame(maxWidth: .infinity, alignment: .leading)
                        Button("Stop Test") { model.cancelTest() }
                            .disabled(model.isStoppingTest)
                            .accessibilityIdentifier("modelTest.stop")
                    }
                }
                if let issue = model.modelTestIssue {
                    Text(issue).font(.callout).foregroundStyle(.secondary)
                        .accessibilityIdentifier("modelTest.issue")
                }
                HStack {
                    Button("Export to Blender…", systemImage: "cube.transparent") { choosingBlenderExport = true }
                        .disabled(model.testControlsLocked || model.blenderTestMaps.isEmpty)
                        .accessibilityIdentifier("modelTest.exportBlender")
                    Text("Test any saved model or checkpoint, then export its native maps. Test other map types on the same input to combine them.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let output = model.lastBlenderExportURL {
                    HStack {
                        Button("Open Blender Project") { NSWorkspace.shared.open(output) }
                        Button("Show Export") { model.reveal(output) }
                        Text(output.path).font(.caption).textSelection(.enabled)
                    }.accessibilityIdentifier("modelTest.blenderExportResult")
                }
            }
            if let progression = model.checkpointProgression {
                CheckpointProgressionView(progression: progression, busy: model.testControlsLocked,
                    viewOutput: {
                        model.viewCheckpointOutput($0)
                        inspectingCheckpoint = true
                    }, reveal: model.reveal, version: model.snapshot?.modelVersions.first {
                        $0.id == progression.outputs.first?.checkpoint.directory.lastPathComponent
                    })
            }
            if let result = model.modelTestResult {
                if let previous = model.previousTestResult {
                    ModelTestCheckpointComparison(first: previous, second: result)
                }
                ModelTestResultView(result: result, imageZoom: $imageZoom,
                                    saveOutput: { model.saveModelTestOutput(format: .float32EXR) },
                                    savePNGPreview: { model.saveModelTestOutput(format: .png16) },
                                    showOutput: { model.reveal(result.outputURL) },
                                    showFolder: { model.reveal(result.directory) },
                                    originalMap: originalMap,
                                    originalMapRevision: originalMap.image.map(model.imagePreviewRevision))
            } else {
                FactoryPanel("Preview") {
                    HStack(alignment: .top, spacing: 18) {
                        if let input = model.testInputURL {
                            VStack(alignment: .leading, spacing: 7) {
                                Text("Diffuse input").font(.subheadline.weight(.medium))
                                FactoryImage(url: input, revision: inputRevision(input), applyOrientationTransform: false).frame(height: 350)
                                    .clipShape(RoundedRectangle(cornerRadius: 7))
                            }.frame(maxWidth: .infinity)
                        }
                        if let target = originalMap.image {
                            VStack(alignment: .leading, spacing: 7) {
                                Text("Original \(target.role.displayName.lowercased()) map").font(.subheadline.weight(.medium))
                                FactoryImage(url: target.url, revision: model.imagePreviewRevision(target), applyOrientationTransform: false).frame(height: 350)
                                    .clipShape(RoundedRectangle(cornerRadius: 7))
                                Text(target.url.lastPathComponent).font(.caption).foregroundStyle(.secondary)
                            }.frame(maxWidth: .infinity).accessibilityIdentifier("modelTest.originalMapPreview")
                        } else {
                            ContentUnavailableView("Your model output appears here", systemImage: "photo.on.rectangle",
                                               description: Text("Choose one saved run and a diffuse image, then run the model."))
                            .frame(maxWidth: .infinity, minHeight: 350)
                        }
                    }
                    if let issue = originalMap.issue { Text(issue).font(.caption).foregroundStyle(.secondary) }
                }
            }
        }.accessibilityIdentifier("modelTest.workspace")
            .sheet(isPresented: $comparingModels) { ModelComparisonView(model: model) }
            .sheet(isPresented: $choosingSource) {
                ModelTestSourcePicker(images: model.testDiffuseImages) { model.setModelTestInput($0.url) }
            }
            .sheet(isPresented: $choosingBlenderExport) {
                BlenderExportOptions(maps: model.blenderTestMaps) { maps, includeSource in
                    choosingBlenderExport = false
                    model.exportModelTestsToBlender(maps, includeSource: includeSource)
                }
            }
            .sheet(isPresented: $inspectingCheckpoint) {
                VStack(alignment: .trailing) {
                    Button("Done") { inspectingCheckpoint = false }.keyboardShortcut(.cancelAction)
                    if let result = model.modelTestResult {
                        ScrollView {
                            ModelTestResultView(result: result, imageZoom: $imageZoom,
                                saveOutput: { model.saveModelTestOutput(format: .float32EXR) },
                                savePNGPreview: { model.saveModelTestOutput(format: .png16) },
                                showOutput: { model.reveal(result.outputURL) }, showFolder: { model.reveal(result.directory) },
                                originalMap: originalMap, originalMapRevision: originalMap.image.map(model.imagePreviewRevision))
                        }
                    }
                }.padding(20).frame(width: 1100, height: 820)
            }
    }

    private func inputRevision(_ url: URL) -> String {
        model.snapshot?.images.first { $0.url == url }.map(model.imagePreviewRevision) ?? url.path
    }

    private var modelSelection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 20) {
                VStack(alignment: .leading, spacing: 7) {
                    Text("Category").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Picker("Category", selection: Binding(get: { model.testDatasetID }, set: { model.setModelTestDataset($0) })) {
                        ForEach(model.snapshot?.datasets ?? []) { dataset in Text(dataset.name).tag(dataset.id) }
                    }.labelsHidden().accessibilityIdentifier("modelTest.category")
                }.frame(maxWidth: .infinity, alignment: .leading)
                VStack(alignment: .leading, spacing: 7) {
                    Text("Map").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Picker("Map", selection: Binding(get: { model.testMap }, set: { model.setModelTestMap($0) })) {
                        ForEach(MapRole.targets, id: \.self) { Text($0.displayName).tag($0) }
                    }.labelsHidden().accessibilityIdentifier("modelTest.map")
                }.frame(width: 210, alignment: .leading)
            }
            VStack(alignment: .leading, spacing: 7) {
                Text("Saved run").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                Picker("Saved run", selection: Binding(get: { model.selectedTestVersionID.isEmpty ? model.selectedTestVersion?.id ?? "" : model.selectedTestVersionID },
                                                        set: { model.selectedTestVersionID = $0 })) {
                    if model.testableModelVersions.isEmpty { Text("No saved models or checkpoints").tag("") }
                    if !model.selectedTestVersionID.isEmpty, model.selectedTestVersion == nil {
                        Text("Selected run is unavailable").tag(model.selectedTestVersionID)
                    }
                    ForEach(model.testableModelVersions) { version in
                        Text("\(version.datasetName) · \(version.map.displayName) · \(ModelVersionPresentation.title(version))")
                            .tag(version.id)
                    }
                }.labelsHidden().accessibilityIdentifier("modelTest.version")
            }.frame(maxWidth: .infinity, alignment: .leading)
            if model.selectedTestVersion != nil {
                VStack(alignment: .leading, spacing: 7) {
                    Text("Saved model and checkpoint history").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Picker("Saved weights", selection: Binding(get: {
                        model.effectiveTestWeightSource == .model ? "exported-model" : model.testCheckpointID ?? ""
                    }, set: {
                        if $0 == "exported-model" { model.testWeightSource = .model }
                        else { model.setModelTestCheckpoint($0.isEmpty ? nil : $0) }
                    })) {
                        if model.availableTestWeightSources.contains(.model) { Text("Exported model").tag("exported-model") }
                        if !model.testCheckpointVersions.isEmpty { Text("Latest saved checkpoint").tag("") }
                        ForEach(model.testCheckpointVersions.filter { $0.revisionID != nil }) { checkpoint in
                            Text("Epoch \(checkpoint.totalEpochsCompleted) · update \(checkpoint.totalUpdatesCompleted) · \(checkpoint.modifiedAt.formatted(date: .abbreviated, time: .shortened)) · \(checkpoint.revisionID?.prefix(8) ?? "latest")")
                                .tag(checkpoint.revisionID ?? "")
                        }
                    }.labelsHidden().accessibilityIdentifier("modelTest.checkpoint")
                    HStack(spacing: 12) {
                        Text("\(model.testCheckpointVersions.count.formatted()) saved checkpoints in this run")
                            .font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        if let version = model.selectedTestVersion {
                            Button("Show Checkpoint Files", systemImage: "folder") { model.reveal(version.directory) }
                            Button("Use selected checkpoint as model", systemImage: "checkmark.circle") {
                                model.useCheckpointAsModel(version, checkpointID: model.testCheckpointID)
                            }.disabled(model.busy || model.effectiveTestWeightSource != .checkpoint).controlSize(.small)
                                .accessibilityIdentifier("modelTest.useCheckpoint")
                        }
                    }
                    if model.selectedTestVersion?.settings?.modelArchitecture == TrainingNetwork.compactNAFV2.rawValue {
                        HStack {
                            Button("Create v2.1 Copy") { model.createCompactV21Copy() }
                                .disabled(model.busy || model.effectiveTestWeightSource == nil)
                                .accessibilityIdentifier("modelTest.createCompactV21Copy")
                            Text("Reduce repeating stripes by sharing the upsampling weights. The original stays unchanged.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Text("Run Model tests the selected weights. Run This Run's Checkpoints shows one training history. Compare Two Runs compares different saved models on the same input crop.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if let version = model.selectedTestVersion {
                ModelComparisonRunDetails(version: version)
                    .padding(10).frame(maxWidth: .infinity, alignment: .leading)
                    .background(.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 7))
                    .accessibilityIdentifier("modelTest.runIdentity")
                HStack(spacing: 16) {
                    if version.artifact != nil {
                        Text("Exported model: \(version.exportedEpochsCompleted.formatted()) completed epochs")
                    }
                    if let checkpoint = model.selectedTestCheckpoint {
                        Text("Checkpoint: \(checkpoint.totalEpochsCompleted.formatted()) completed epochs")
                    }
                }.font(.caption).foregroundStyle(.secondary)
                    .accessibilityIdentifier("modelTest.savedEpochs")
            }
        }.disabled(model.testControlsLocked)
    }

    private var inputSelection: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Diffuse input").font(.caption.weight(.medium)).foregroundStyle(.secondary)
            HStack(spacing: 12) {
                Button("Choose Image…", systemImage: "photo.badge.plus") { model.chooseModelTestInput() }
                    .accessibilityIdentifier("modelTest.chooseImage")
                if !model.testDiffuseImages.isEmpty {
                    Button("Use Source Image…", systemImage: "folder") { choosingSource = true }
                        .accessibilityIdentifier("modelTest.sourceImage")
                }
            }
            if let input = model.testInputURL {
                Text(input.path).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    .textSelection(.enabled).accessibilityIdentifier("modelTest.inputPath")
            }
            Text("You can test any material, including an image outside this project. Original files remain untouched; no paired target is needed.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.disabled(model.testControlsLocked)
    }
}

struct BlenderExportOptions: View {
    let maps: [BlenderTestMap]
    let export: ([BlenderTestMap], Bool) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var includeSource = false
    @State private var omitted: Set<MapRole> = []

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Export to Blender").font(.title2)
            Text("Choose tested maps for the generated plane. The exact model/checkpoint names are stored on its object, material and texture nodes.")
            ForEach(maps, id: \.result.map) { map in
                Toggle(map.modelName, isOn: Binding(get: { !omitted.contains(map.result.map) }, set: {
                    if $0 { omitted.remove(map.result.map) } else { omitted.insert(map.result.map) }
                }))
            }
            Toggle("Add source material on a second plane", isOn: $includeSource)
                .accessibilityIdentifier("modelTest.blenderIncludeSource")
            Text("Uses uniquely paired source maps at the same native dimensions. Missing maps are labeled and use flat height/normal or roughness .85. Images are packed without resizing. Cycles and Eevee comparison scenes are included; export does not render.")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Export…") { export(maps.filter { !omitted.contains($0.result.map) }, includeSource) }
                    .keyboardShortcut(.defaultAction).disabled(maps.allSatisfy { omitted.contains($0.result.map) })
            }
        }.padding(24).frame(width: 620)
    }
}

struct ModelTestCheckpointComparison: View {
    let first: ModelTestResult
    let second: ModelTestResult

    var body: some View {
        FactoryPanel("Output A/B", subtitle: "Previous and current results on the same unchanged input, shown at the same scale. Saved-weight and edge-handling identities are listed below.") {
            HStack(alignment: .top, spacing: 18) {
                output(first, label: "A · Previous")
                output(second, label: "B · Current")
            }
        }.accessibilityIdentifier("modelTest.checkpointComparison")
    }

    private func output(_ result: ModelTestResult, label: String) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(label).font(.subheadline.weight(.medium))
            Text(result.source == .model ? "Exported model" : "Checkpoint \(result.checkpointID?.prefix(12) ?? "latest")")
                .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            Text(result.boundaryHandling).font(.caption).foregroundStyle(.secondary)
            FactoryImage(url: result.previewURL, revision: result.directory.path, maximumPixels: max(result.width, result.height),
                interpolation: .none, applyOrientationTransform: false)
                .frame(height: 400).clipShape(RoundedRectangle(cornerRadius: 7))
            Text(result.imageCaption).font(.caption.weight(.medium)).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("modelTest.comparisonCaption")
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

enum ModelTestExportFormat: Equatable {
    case float32EXR, png16
    var fileExtension: String { self == .float32EXR ? "exr" : "png" }
    var displayName: String { self == .float32EXR ? "32-bit float EXR" : "16-bit PNG" }
    var contentType: UTType {
        self == .float32EXR ? (UTType(filenameExtension: "exr") ?? UTType(importedAs: "com.ilm.openexr-image")) : .png
    }
}

enum ModelTestOutputExport {
    static func save(_ result: ModelTestResult, to destination: URL, sourceImageURLs: [URL],
                     format: ModelTestExportFormat = .float32EXR) throws {
        let resolved = destination.standardizedFileURL.resolvingSymlinksInPath()
        let originals = [result.inputURL] + sourceImageURLs
        guard !originals.contains(where: { $0.standardizedFileURL.resolvingSymlinksInPath() == resolved }) else {
            throw LoomError("Choose another output filename. Saving here would overwrite an original source image.")
        }
        let source = format == .float32EXR ? result.outputURL : result.previewURL
        guard source.pathExtension.lowercased() == format.fileExtension else {
            throw LoomError(format == .float32EXR
                ? "This saved result has no 32-bit float EXR. Run the model again to create one."
                : "This saved result has no PNG preview to export.")
        }
        guard destination.pathExtension.lowercased() == format.fileExtension else {
            throw LoomError("Choose an .\(format.fileExtension) filename for \(format.displayName).")
        }
        let resolvedSource = source.standardizedFileURL.resolvingSymlinksInPath()
        guard resolved != resolvedSource else { return }
        let resultFiles = [result.outputURL, result.previewURL].map { $0.standardizedFileURL.resolvingSymlinksInPath() }
        guard !resultFiles.contains(resolved) else {
            throw LoomError("Choose another output filename. Saving here would replace another saved result format.")
        }
        try Data(contentsOf: source, options: .mappedIfSafe).write(to: destination, options: .atomic)
    }
}

struct ModelTestResultView: View {
    let result: ModelTestResult
    @Binding var imageZoom: ComparisonImageZoom
    let saveOutput: () -> Void
    let savePNGPreview: (() -> Void)?
    let showOutput: () -> Void
    let showFolder: () -> Void
    let originalMap: ModelTestOriginalMap
    let originalMapRevision: String?

    init(result: ModelTestResult, imageZoom: Binding<ComparisonImageZoom>, saveOutput: @escaping () -> Void,
         savePNGPreview: (() -> Void)? = nil, showOutput: @escaping () -> Void, showFolder: @escaping () -> Void,
         originalMap: ModelTestOriginalMap = .resolve(inputURL: nil, map: nil, images: []),
         originalMapRevision: String? = nil) {
        self.result = result; self._imageZoom = imageZoom
        self.saveOutput = saveOutput; self.savePNGPreview = savePNGPreview
        self.showOutput = showOutput; self.showFolder = showFolder
        self.originalMap = originalMap
        self.originalMapRevision = originalMapRevision
    }

    var body: some View {
        FactoryPanel("\(result.map.displayName) output", subtitle: "\(result.width.formatted()) × \(result.height.formatted()) pixels · \(result.outputURL.pathExtension.lowercased() == "exr" ? "32-bit float EXR" : "PNG output")") {
            HStack {
                Picker("Image zoom", selection: $imageZoom) {
                    ForEach(ComparisonImageZoom.allCases) { Text($0.displayName).tag($0) }
                }.pickerStyle(.segmented).frame(width: 260).accessibilityIdentifier("modelTest.zoom")
                Spacer()
                Button("Save 32-bit EXR…", systemImage: "square.and.arrow.up", action: saveOutput)
                    .accessibilityIdentifier("modelTest.saveOutput")
                if let savePNGPreview {
                    Button("Export 16-bit PNG…", action: savePNGPreview)
                        .accessibilityIdentifier("modelTest.savePNGPreview")
                }
                Button("Show Output", action: showOutput)
                Button("Show Test Folder", action: showFolder)
            }
            HStack(alignment: .top, spacing: 18) {
                if let target = originalMap.image {
                    imagePanel("Original \(result.map.displayName.lowercased()) map", url: target.url, revision: originalMapRevision)
                        .accessibilityIdentifier("modelTest.originalMap")
                } else { imagePanel("Diffuse input", url: result.inputURL) }
                imagePanel("Generated \(result.map.displayName.lowercased())", url: result.previewURL, caption: result.imageCaption)
            }
            if let target = originalMap.image {
                Text("Original: \(target.url.path)\(target.normalConvention.map { " · " + $0 + " normals" } ?? "")")
                    .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                DisclosureGroup("Diffuse input") { imagePanel("Original diffuse input", url: result.inputURL) }
            }
            if let issue = originalMap.issue { Text(issue).font(.caption).foregroundStyle(.secondary) }
            Text("The display uses a PNG preview. Save the EXR to keep the model's 32-bit floating-point output; exporting PNG reduces it to 16-bit integer values.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Text("Run \(result.runID.prefix(8)) · \(result.source == .model ? "Exported model" : "Saved checkpoint") · \(result.tileCount.formatted()) native \(result.tileSize) px tiles")
                .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            if let checkpointID = result.checkpointID {
                Text("Checkpoint \(checkpointID)").font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            }
            Text(result.note).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.accessibilityIdentifier("modelTest.result")
    }

    private func imagePanel(_ title: String, url: URL, revision: String? = nil, caption: String? = nil) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(title).font(.subheadline.weight(.medium))
            if let scale = imageZoom.scale {
                ScrollView([.horizontal, .vertical]) {
                    FactoryImage(url: url, revision: revision ?? result.directory.path,
                                 maximumPixels: max(result.width, result.height), interpolation: .none,
                                 applyOrientationTransform: false)
                        .frame(width: CGFloat(result.width) * scale, height: CGFloat(result.height) * scale)
                }.frame(height: 480).clipShape(RoundedRectangle(cornerRadius: 7))
            } else {
                FactoryImage(url: url, revision: revision ?? result.directory.path, maximumPixels: 1600, applyOrientationTransform: false)
                    .frame(height: 480).clipShape(RoundedRectangle(cornerRadius: 7))
            }
            Text(caption ?? "Source · " + url.lastPathComponent)
                .font(.caption.weight(.medium)).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier(caption == nil ? "modelTest.sourceCaption" : "modelTest.generatedCaption")
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}
