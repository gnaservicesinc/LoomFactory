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
                    if !model.primaryBusy && !model.events.isEmpty { RunPanel(model: model, classifier: true) }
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

    var body: some View {
        let plan = model.classifierPlan
        FactoryPanel("Train a material classifier", subtitle: "Use the tagged diffuse images in this folder. Each run saves a new model.") {
            HStack(spacing: 28) {
                metric("Categories", plan.categories.count)
                metric("Training materials", plan.trainingCount)
                metric("Validation materials", plan.validationCount)
                metric("Views per epoch", plan.examplesPerEpoch)
            }
            Divider()
            Picker("Network", selection: $settings.network) {
                ForEach(ClassifierNetwork.allCases, id: \.self) { Text($0.name).tag($0) }
            }.pickerStyle(.segmented).disabled(model.busy).accessibilityIdentifier("classifier.network")
            Text(settings.network == .visionMLP
                ? "Train two dense layers on fixed Vision features. Each crop is prepared once and reused across epochs."
                : "Train all five convolution stages from scratch. Fresh crops are sampled every epoch.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 12) {
                GridRow {
                    Text("RGB input")
                    if settings.network == .textureCNN {
                        Picker("RGB input", selection: $settings.imageSize) {
                            ForEach([64, 128, 192, 256], id: \.self) { Text("\($0) × \($0)") }
                        }.labelsHidden()
                    } else {
                        Text("360 × 360").foregroundStyle(.secondary)
                    }
                    Text("Model width")
                    Picker("Model width", selection: $settings.width) {
                        ForEach([8, 16, 32], id: \.self) { width in
                            Text(settings.network == .visionMLP ? "\(width * 8) units" : "\(width) channels").tag(width)
                        }
                    }.labelsHidden()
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
                    .disabled(settings.network == .visionMLP && settings.views == 1)
            }.disabled(model.busy)
            Text("AdamW with cosine decay. Each material contributes one full view plus any extra crops. Validation uses whole materials held out before cropping.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let issue = settings.validationIssue {
                warning(issue)
            } else if plan.categories.count < 2 {
                warning("Tag diffuse images in at least two categories in Materials to start training.")
            } else if plan.validationCount == 0 {
                warning("No held-out materials. The last epoch will be saved without a validation score.")
            } else {
                Text(settings.patience == 0
                    ? "Save the most accurate epoch after all epochs finish."
                    : "Save the most accurate epoch. Stop after \(settings.patience) epochs without improvement. Set patience to 0 to run all epochs.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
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
        FactoryPanel("Classifier dataset", subtitle: "One tagged diffuse image per material folder. Training prefers 1K and can use another resolution.") {
            HStack {
                Button("Export Dataset…", systemImage: "square.and.arrow.up") { model.exportClassifierData() }
                    .disabled(model.busy || plan.exportCount == 0)
                    .accessibilityIdentifier("classifier.exportDataset")
                Text(plan.exportCount == 0 ? "No tagged 1K images to link." : "\(plan.exportCount) native 1K links by category.").font(.caption).foregroundStyle(.secondary)
            }
            if !missing.isEmpty {
                Text("Missing training data for \(missing.map(\.name).joined(separator: ", ")). A package needs every category.")
                    .font(.callout).foregroundStyle(.orange)
            }
            if !plan.skippedFolders.isEmpty {
                DisclosureGroup("\(plan.skippedFolders.count) folders without a consistently tagged diffuse image") {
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
                        if !inPackage, let report = artifact.classifierReport {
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
        let name = artifact.classifierReport?.settings.network.name ?? "Imported"
        return "\(name)\(score) · \(artifact.id.prefix(6)) · \(date)"
    }

    @ViewBuilder private func results(_ report: ClassifierReport) -> some View {
        let total = report.categories.reduce(0) { $0 + $1.validation }
        let correct = report.correctByCategory.values.reduce(0, +)
        let size = report.settings.inputSize
        let width = report.settings.network == .visionMLP ? "\(report.settings.width * 8) units" : "\(report.settings.width) channels"
        VStack(alignment: .leading, spacing: 8) {
            Text("\(size) × \(size) · \(width) · epoch \(report.savedEpoch) of \(report.completedEpochs)")
                .foregroundStyle(.secondary)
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
