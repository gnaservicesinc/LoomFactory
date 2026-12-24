import LoomCore
import LoomNative
import SwiftUI

struct ClassifierWorkspace: View {
    @Bindable var model: FactoryModel

    var body: some View {
        HStack(alignment: .top, spacing: FactoryStyle.spacing) {
            ScrollView {
                ClassifierTrainingPanel(model: model, settings: $model.settings.classifier)
            }
            ScrollView {
                VStack(spacing: FactoryStyle.spacing) {
                    if model.primaryBusy { RunPanel(model: model, classifier: true) }
                    ClassifierModelPanel(model: model)
                    ClassifierDatasetPanel(model: model)
                    if !model.primaryBusy { RunPanel(model: model, classifier: true) }
                }
            }.frame(width: 416)
        }
        .padding(22)
        .frame(maxWidth: 1500)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }
}

private struct ClassifierTrainingPanel: View {
    @Bindable var model: FactoryModel
    @Binding var settings: ClassifierSettings

    private var networkDescription: String {
        switch settings.network {
        case .texturePatch:
            "V4 learns from patterns across 576 patches and the whole surface. It downloads Meta’s DINOv2 Small encoder once (88 MB) from Hugging Face and trains locally. Each saved Core ML model includes the encoder."
        case .textureStatistics:
            "V3 measures grain, edge direction and contrast across the whole material at eight scales from 2 to 256 pixels. It learns category scores from these measurements. Start with a learning rate of 0.005."
        case .textureCNN:
            "V2 learns five convolution layers at 3–31 pixel scales and averages their responses over the full image."
        case .textureV1, .legacy:
            "Choose a trainable classifier to start a new run."
        }
    }

    var body: some View {
        let plan = model.classifierPlan
        FactoryPanel("Loom Classifier", subtitle: "Learn surface detail from native diffuse maps in this source folder.") {
            HStack(spacing: 18) {
                metric("Categories", plan.categories.count)
                metric("Materials", plan.materialCount)
                metric("Training", plan.trainingCount)
                metric("Validation", plan.validationCount)
                metric("Views / epoch", plan.examplesPerEpoch)
            }
            Divider()
            Picker("Classifier", selection: $settings.network) {
                Text("V4 · Texture patches").tag(ClassifierNetwork.texturePatch)
                Text("V3 · Multiscale texture statistics").tag(ClassifierNetwork.textureStatistics)
                Text("V2 · Texture CNN").tag(ClassifierNetwork.textureCNN)
            }.disabled(model.busy)
            Text(networkDescription)
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if settings.network.usesFixedFeatures {
                Button(settings.network == .texturePatch ? "Apply V4 training settings" : "Apply V3 training settings") {
                    var preset = ClassifierSettings()
                    preset.network = settings.network
                    preset.imageSize = settings.imageSize
                    preset.validationPercent = settings.validationPercent
                    preset.seed = settings.seed
                    preset.width = settings.width
                    preset.patience = 0
                    preset.transform = false
                    settings = preset
                }
                .disabled(model.busy)
                .help("Use 50 epochs, batches of 16, learning rate 0.005, decay 0.01, balancing and one unmodified view. Keep minimum size, validation percentage and seed.")
            }
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 12) {
                GridRow {
                    Text("Minimum side")
                    Picker("Minimum side", selection: $settings.imageSize) {
                        ForEach([1024, 2048], id: \.self) { Text("\($0) px").tag($0) }
                    }.labelsHidden()
                    if settings.network == .textureCNN {
                        Text("Model width")
                        Picker("Model width", selection: $settings.width) {
                            ForEach([8, 16, 32], id: \.self) { width in
                                Text("\(width) channels").tag(width)
                            }
                        }.labelsHidden()
                    }
                }
                GridRow {
                    number("Epochs", $settings.epochs)
                    number("Batch size", $settings.batchSize)
                }
                GridRow {
                    number("Learning rate", $settings.learningRate)
                    number("Weight decay", $settings.weightDecay)
                }
                GridRow {
                    number("Views per material", $settings.views)
                    number("Seed", $settings.seed)
                }
                GridRow {
                    number("Validation %", $settings.validationPercent)
                    number("Patience", $settings.patience)
                }
            }.disabled(model.busy)
            HStack(spacing: 22) {
                Toggle("Balance categories", isOn: $settings.balance)
                    .help("Repeat materials from smaller categories up to eight times to even out the training set.")
                Toggle("Random flips and rotations", isOn: $settings.transform)
            }.disabled(model.busy)
            Text("AdamW with cosine decay and no gradient clipping. Use seed −1 for a fresh random seed each run. Each view covers the whole material.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if settings.views > 1 && !settings.transform {
                Text("With transforms off, extra views repeat the same pixels. Use one view for a single pass.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if settings.validationPercent > 0 {
                HStack {
                    Text("Reserve about \(settings.validationPercent)% for validation. Identical files stay together in training.")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Train on all \(plan.materialCount)") { settings.validationPercent = 0 }.disabled(model.busy)
                }
            }
            if let issue = settings.validationIssue {
                warning(issue)
            } else if plan.categories.count < 2 {
                warning("Tag diffuse images in at least two categories in Materials to start training.")
            } else if plan.validationCount == 0 {
                warning("No held-out materials. The last epoch will be saved without a validation score.")
            } else {
                Text(settings.patience == 0
                    ? "Save both the best and final epochs."
                    : "Save the best and final epochs. Stop after \(settings.patience) epochs without improvement. Set patience to 0 to run all epochs.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if let folder = model.sourceFolder?.appendingPathComponent(".loom-factory/classifier-checkpoints") {
                HStack {
                    Text("The last completed update is saved even if you stop.").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Show Checkpoints") { model.reveal(folder) }
                        .disabled(!FileManager.default.fileExists(atPath: folder.path))
                }
            }
            FactoryActionButton(title: "Train Classifier", symbol: "play.fill", prominent: true) { model.trainClassifier() }
                .disabled(model.busy || settings.validationIssue != nil || plan.categories.count < 2)
                .accessibilityIdentifier("classifier.train")
        }
    }

    private func metric(_ label: String, _ count: Int) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(count, format: .number).font(.title2.weight(.semibold)).monospacedDigit()
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func warning(_ message: String) -> some View {
        Label(message, systemImage: "exclamationmark.triangle").font(.callout).foregroundStyle(.orange)
            .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder private func number(_ name: String, _ value: Binding<Int>) -> some View {
        Text(name)
        TextField(name, value: value, format: .number.grouping(.never)).textFieldStyle(.roundedBorder)
    }

    @ViewBuilder private func number(_ name: String, _ value: Binding<Double>) -> some View {
        Text(name)
        TextField(name, value: value, format: .number.precision(.fractionLength(0...8))).textFieldStyle(.roundedBorder)
    }
}

private struct ClassifierDatasetPanel: View {
    @Bindable var model: FactoryModel

    var body: some View {
        let plan = model.classifierPlan
        let missing = (model.snapshot?.datasets ?? []).filter { dataset in !plan.categories.contains { $0.id == dataset.id } }
        FactoryPanel("Classifier dataset", subtitle: "One original per folder. Choose the smallest tagged diffuse that meets the minimum on both sides.") {
            HStack {
                Button("Export Dataset…", systemImage: "square.and.arrow.up") { model.exportClassifierData() }
                    .disabled(model.busy || plan.exportCount == 0)
                    .accessibilityIdentifier("classifier.exportDataset")
                Text(plan.exportCount == 0 ? "No eligible images." : "\(plan.exportCount) native links by category.").font(.caption).foregroundStyle(.secondary)
            }
            if !missing.isEmpty {
                Text("Missing training data for \(missing.map(\.name).joined(separator: ", ")). A package needs every category.")
                    .font(.callout).foregroundStyle(.orange)
            }
            if !plan.skippedFolders.isEmpty {
                DisclosureGroup("\(plan.skippedFolders.count) folders with missing, conflicting or undersized data") {
                    ForEach(plan.skippedFolders, id: \.self) { folder in
                        Button(folder.lastPathComponent) { model.reveal(folder) }.buttonStyle(.link).help(folder.path)
                    }
                }
            }
            if !plan.categories.isEmpty {
                Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 8) {
                    GridRow {
                        Text("Category").frame(maxWidth: .infinity, alignment: .leading)
                        Text("Training")
                        Text("Validation")
                    }.foregroundStyle(.secondary)
                    ForEach(plan.categories.sorted { $0.name < $1.name }) { category in
                        GridRow {
                            Text(category.name)
                            Text(category.training, format: .number)
                            Text(category.validation, format: .number)
                        }
                    }
                }.font(.callout).monospacedDigit()
            }
        }
    }
}

struct ClassifierModelPanel: View {
    @Bindable var model: FactoryModel
    var inPackage = false

    var body: some View {
        let entry = model.modelCoverage.first { $0.slot.product == .classifier }
        let candidates = entry?.candidates ?? []
        FactoryPanel("Active classifier", subtitle: "Used by Categorize and Texture Loom export.") {
            if !candidates.isEmpty || entry?.selectedRunID != nil {
                Picker("Active model", selection: Binding(get: { entry?.selectedRunID ?? "" },
                    set: { model.chooseClassifier($0.isEmpty ? nil : $0) })) {
                    Text("Use latest saved model").tag("")
                    if let id = entry?.selectedRunID, !candidates.contains(where: { $0.id == id }) {
                        Text("Missing model · \(id.prefix(8))").tag(id)
                    }
                    ForEach(candidates) { choice in
                        Text(title(choice.artifact)).tag(choice.id).disabled(!choice.canChoose)
                    }
                }.labelsHidden().frame(maxWidth: .infinity).disabled(model.busy)
                    .accessibilityIdentifier("classifier.activeModel")
                if let detail = entry?.detail { Text(detail).font(.callout).foregroundStyle(.orange) }
                if let artifact = entry?.selectedArtifact {
                    if entry?.selectedRunID == nil {
                        Text(title(artifact)).font(.callout.weight(.medium)).textSelection(.enabled)
                    } else if !inPackage {
                        Text("This version stays active when you train a new model.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if let report = artifact.classifierReport { results(report) }
                    HStack {
                        Button("Show Model", systemImage: "folder") { model.reveal(artifact.directory) }
                        if !inPackage, let report = artifact.classifierReport, report.settings.network.trainable {
                            Button("Reuse Settings") { model.settings.classifier = report.settings }.disabled(model.busy)
                        }
                    }
                }
            } else {
                Text("Categorize uses the bundled starter until you train or import a model. A package needs a saved classifier.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if inPackage {
                Button("Open Classifier", systemImage: "arrow.right") { model.workspaceSection = .classifier }
            } else {
                Button("Import Core ML Model…", systemImage: "square.and.arrow.down") { model.importClassifier() }
                    .disabled(model.busy)
            }
        }
    }

    private func title(_ artifact: ModelArtifact) -> String {
        let date = artifact.createdAt.formatted(.dateTime.month(.abbreviated).day().hour().minute())
        let score = artifact.classifierReport?.validationAccuracy.map { " · \($0.formatted(.percent.precision(.fractionLength(1))))" } ?? ""
        let name = artifact.classifierReport.map { report in
            switch report.settings.network {
            case .texturePatch: "V4 · " + (report.savedEpoch == report.completedEpochs ? "Final" : "Best")
            case .textureStatistics: "V3 · " + (report.savedEpoch == report.completedEpochs ? "Final" : "Best")
            case .textureCNN: "V2 · " + (report.savedEpoch == report.completedEpochs ? "Final" : "Best")
            case .textureV1: "Texture CNN V1"
            case .legacy: "Legacy"
            }
        } ?? "Imported"
        return "\(name)\(score) · \(artifact.id.prefix(6)) · \(date)"
    }

    @ViewBuilder private func results(_ report: ClassifierReport) -> some View {
        let total = report.categories.reduce(0) { $0 + $1.validation }
        let correct = report.correctByCategory.values.reduce(0, +)
        let size = report.settings.imageSize
        let details = report.settings.network == .texturePatch ? "\(size) px min · 24 × 24 texture patches"
            : report.settings.network == .textureStatistics ? "\(size) px min · 8 texture scales"
            : report.settings.network == .textureCNN ? "\(size) px min · \(report.settings.width) channels" : "Legacy model"
        VStack(alignment: .leading, spacing: 8) {
            Text("\(details) · epoch \(report.savedEpoch) of \(report.completedEpochs)")
                .foregroundStyle(.secondary)
            if report.settings.network.trainable {
                let seedLabel = report.requestedSeed == -1 ? "\(report.settings.seed) (from −1)" : String(report.settings.seed)
                LabeledContent("Run seed", value: seedLabel).textSelection(.enabled)
            }
            LabeledContent("Training accuracy", value: report.trainingAccuracy.formatted(.percent.precision(.fractionLength(1))))
            if let score = report.validationAccuracy {
                LabeledContent("Validation accuracy", value: "\(score.formatted(.percent.precision(.fractionLength(1)))) (\(correct)/\(total))")
                DisclosureGroup("Validation by category") {
                    ForEach(report.categories.sorted { $0.name < $1.name }) { category in
                        LabeledContent(category.name, value: category.validation == 0 ? "No holdout" :
                            "\(report.correctByCategory[category.id, default: 0]) / \(category.validation)")
                    }
                }
            } else { Text("No validation set").foregroundStyle(.secondary) }
        }.font(.callout).monospacedDigit()
    }
}
