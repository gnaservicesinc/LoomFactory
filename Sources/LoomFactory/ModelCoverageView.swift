import LoomCore
import SwiftUI

enum ModelCoverageFilter: String, CaseIterable, Identifiable {
    case all, missing, needsApproval, needsSelection, ready
    var id: String { rawValue }
    var title: String {
        switch self {
        case .all: "All groups"
        case .missing: "Need models"
        case .needsApproval: "Need approval"
        case .needsSelection: "Need a choice"
        case .ready: "Ready for use"
        }
    }

    func includes(_ entry: ModelCoverageEntry) -> Bool {
        if self == .all { return true }
        guard entry.isRequired else { return false }
        let state = ModelCoveragePresentation(entry)
        switch self {
        case .all: return true
        case .missing: return entry.availableCount == 0
        case .needsApproval: return state.needsApproval
        case .needsSelection: return entry.availableCount > 0 && (entry.selectedRunID == nil || state.chosen?.isAvailable != true)
        case .ready: return state.isReady
        }
    }
}

/// Approval describes a reviewed artifact; selection describes what the system uses.
/// Keeping these facts separate also accommodates later products with several requirements.
struct ModelCoveragePresentation {
    let entry: ModelCoverageEntry

    init(_ entry: ModelCoverageEntry) { self.entry = entry }

    var chosen: ModelCoverageCandidate? {
        entry.candidates.first { $0.id == entry.selectedRunID }
    }
    var actionCandidate: ModelCoverageCandidate? {
        chosen ?? entry.candidates.first { $0.id == entry.effectiveRunID } ?? entry.candidates.first
    }
    var isReady: Bool {
        guard let chosen else { return false }
        return chosen.isAvailable && chosen.isApproved && !chosen.approvalIsStale
    }
    var needsApproval: Bool {
        guard entry.availableCount > 0 else { return false }
        if let chosen, chosen.isAvailable { return !chosen.isApproved || chosen.approvalIsStale }
        return entry.approvedCount == 0
    }
    var modelCounts: String {
        "\(entry.availableCount) completed \(entry.availableCount == 1 ? "model" : "models") · \(entry.approvedCount) approved"
    }
    var checkpointCounts: String? {
        guard entry.checkpointCount > 0 else { return nil }
        return "\(entry.checkpointCount) \(entry.checkpointCount == 1 ? "run" : "runs") with saved checkpoints"
    }
    var detailCounts: String {
        [modelCounts, checkpointCounts].compactMap { $0 }.joined(separator: " · ")
    }
    var title: String {
        if entry.selectedRunID != nil && chosen?.isAvailable != true { return "Chosen model unavailable" }
        if isReady { return "Ready for use" }
        if chosen?.approvalIsStale == true { return "Review changed model" }
        if chosen != nil { return "Needs approval" }
        if entry.availableCount == 0 { return entry.checkpointCount > 0 ? "Training unfinished" : "Missing model" }
        return entry.approvedCount > 0 ? "Choose approved model" : "Needs approval"
    }
    var symbol: String {
        if isReady { return "checkmark.seal.fill" }
        if entry.selectedRunID != nil && chosen?.isAvailable != true { return "exclamationmark.triangle.fill" }
        if entry.availableCount == 0 { return entry.checkpointCount > 0 ? "pause.circle" : "circle.dashed" }
        return needsApproval ? "checkmark.seal" : "hand.point.up.left"
    }
    var color: Color {
        if isReady { return .green }
        if entry.availableCount == 0 || (entry.selectedRunID != nil && chosen?.isAvailable != true) { return .red }
        return needsApproval ? .orange : .accentColor
    }
}

struct ModelCoverageView: View {
    @Bindable var model: FactoryModel
    @State private var filter: ModelCoverageFilter = .all
    @State private var search = ""
    @State private var comparingModels = false
    @State private var cleanupPreview: CheckpointCleanupSummary?
    @State private var preparingCleanup = false

    private var entries: [ModelCoverageEntry] { model.modelCoverage }
    private var requiredEntries: [ModelCoverageEntry] { entries.filter(\.isRequired) }
    private var matchingEntries: [ModelCoverageEntry] {
        entries.filter { entry in
            filter.includes(entry) && (search.isEmpty ||
                entry.groupName.localizedCaseInsensitiveContains(search) ||
                entry.slot.product.displayName.localizedCaseInsensitiveContains(search))
        }
    }
    private var visibleDatasetIDs: [String] {
        let matchingIDs = Set(matchingEntries.compactMap { $0.slot.datasetID })
        return model.snapshot?.datasets.filter { matchingIDs.contains($0.id) }.map(\.id) ?? []
    }
    private var selectedEntry: ModelCoverageEntry? {
        entries.first { $0.id == model.coverageEntryID } ??
            matchingEntries.first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: FactoryStyle.spacing) {
            FactoryPanel("Models", subtitle: "Approve & Use accepts the displayed version and chooses it for your package. Test output opens any saved version for inspection.") {
                if let selectedEntry { selectedModelActions(selectedEntry) }
                summary
                HStack {
                    Text("Approval keeps each approved model's latest checkpoint. Clean approved checkpoints removes older checkpoints inside approved models, plus unapproved models and unfinished checkpoint runs in approved slots.")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Clean approved checkpoints…", systemImage: "internaldrive") {
                        preparingCleanup = true
                        Task { @MainActor in
                            defer { preparingCleanup = false }
                            do { cleanupPreview = try await model.approvedCheckpointCleanupPreview() }
                            catch { model.errorMessage = error.localizedDescription }
                        }
                    }.disabled(model.busy || preparingCleanup || model.snapshot == nil)
                        .accessibilityIdentifier("coverage.cleanupApprovedCheckpoints")
                }
                HStack(spacing: 16) {
                    Picker("Show groups", selection: $filter) {
                        ForEach(ModelCoverageFilter.allCases) { Text($0.title).tag($0) }
                    }.frame(width: 245).accessibilityIdentifier("coverage.filter")
                    Spacer()
                    TextField("Find a group or product", text: $search)
                        .textFieldStyle(.roundedBorder).frame(width: 240)
                        .accessibilityIdentifier("coverage.search")
                }
            }
            if matchingEntries.isEmpty {
                    ContentUnavailableView("No matching requirements", systemImage: "checklist",
                        description: Text(entries.isEmpty ? "Add categorized source images to see the models needed for each group." : "Change the filter to see other groups and products."))
                        .frame(maxWidth: .infinity).padding(.vertical, 24)
            } else {
                VSplitView {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 12) {
                            coverageMatrix
                            if let classifier = matchingEntries.first(where: { $0.slot.product == .classifier }) {
                                sharedClassifier(classifier)
                            }
                            diffuseModelsSection
                        }.padding(12)
                    }.frame(minHeight: 150, idealHeight: 210)
                        .accessibilityIdentifier("coverage.groups")
                    ScrollView {
                        if let selectedEntry { requirementDetail(selectedEntry).padding(12) }
                    }.frame(minHeight: 180).accessibilityIdentifier("coverage.inspector")
                    }
            }
        }
        .accessibilityIdentifier("loom.modelCoverage")
        .onChange(of: model.snapshot?.projectID) { model.coverageEntryID = nil; model.coverageCandidateRunID = nil; cleanupPreview = nil }
        .onChange(of: filter) { model.coverageEntryID = nil; model.coverageCandidateRunID = nil }
        .onChange(of: search) { model.coverageEntryID = nil; model.coverageCandidateRunID = nil }
        .onChange(of: model.coverageEntryID) { model.coverageCandidateRunID = nil }
        .sheet(isPresented: $comparingModels) { ModelComparisonView(model: model) }
        .confirmationDialog("Clean checkpoints for approved models?", isPresented: Binding(
            get: { cleanupPreview != nil }, set: { if !$0 { cleanupPreview = nil } }), titleVisibility: .visible) {
                Button(cleanupActionTitle(cleanupPreview), role: .destructive) {
                    cleanupPreview = nil
                    model.cleanupApprovedCheckpoints()
                }.disabled(!(cleanupPreview?.hasWork ?? false))
                Button("Cancel", role: .cancel) { cleanupPreview = nil }
            } message: {
                Text(cleanupDialogMessage(cleanupPreview))
            }
    }

    private func cleanupActionTitle(_ preview: CheckpointCleanupSummary?) -> String {
        guard let preview, preview.hasWork else { return "Nothing to clean" }
        var parts: [String] = []
        if preview.unapprovedModelCount > 0 {
            parts.append("\(preview.unapprovedModelCount) unapproved \(preview.unapprovedModelCount == 1 ? "model" : "models")")
        }
        if preview.unfinishedRunCount > 0 {
            parts.append("\(preview.unfinishedRunCount) checkpoint \(preview.unfinishedRunCount == 1 ? "run" : "runs")")
        }
        if preview.checkpointCount > 0 {
            parts.append("\(preview.checkpointCount) \(preview.checkpointCount == 1 ? "checkpoint" : "checkpoints")")
        }
        if !parts.isEmpty {
            return "Remove \(parts.joined(separator: ", ")) (\(preview.formattedSize))"
        }
        if preview.fileCount > 0 {
            return "Compact training logs (\(preview.formattedSize))"
        }
        return "Nothing to clean"
    }

    private func cleanupDialogMessage(_ preview: CheckpointCleanupSummary?) -> String {
        guard let preview, preview.hasWork else {
            return "No older checkpoints, unapproved models, or unfinished checkpoint runs to clean for currently approved models."
        }
        return "Reclaims approximately \(preview.formattedSize) across \(preview.runCount) \(preview.runCount == 1 ? "run" : "runs") in approved slots. Removes older checkpoints inside approved models, unapproved models, and unfinished checkpoint runs in approved slots. Keeps approved models (with each model's latest checkpoint, optimizer, best-validation state, and training history), selected models, stale-approved models, saved tests, and runs in unapproved slots. Deleted files cannot be recovered."
    }

    private var summary: some View {
        HStack(spacing: 0) {
            metric("Required models", count: requiredEntries.count, symbol: "checklist", color: .primary)
            metric("Need a model", count: requiredEntries.filter { $0.availableCount == 0 }.count, symbol: "circle.dashed", color: .red)
            metric("Need approval", count: requiredEntries.filter { ModelCoveragePresentation($0).needsApproval }.count, symbol: "checkmark.seal", color: .orange)
            metric("Ready for use", count: requiredEntries.filter { ModelCoveragePresentation($0).isReady }.count, symbol: "checkmark.seal.fill", color: .green)
        }.padding(.vertical, 6)
            .accessibilityIdentifier("coverage.summary")
    }

    private func metric(_ label: String, count: Int, symbol: String, color: Color) -> some View {
        HStack(spacing: 6) {
                Image(systemName: symbol).foregroundStyle(color)
                Text(count, format: .number).font(.callout.weight(.semibold)).monospacedDigit()
                Text(label).font(.caption).foregroundStyle(.secondary)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private var coverageMatrix: some View {
        if !visibleDatasetIDs.isEmpty {
            LazyVStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 12) {
                    Text("Group").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        .frame(width: 165, alignment: .leading)
                    ForEach(ModelProductID.categoryProducts, id: \.self) { product in
                        Text(product.displayName).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                ForEach(visibleDatasetIDs, id: \.self) { datasetID in
                    HStack(alignment: .top, spacing: 12) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(groupName(datasetID)).font(.callout.weight(.semibold))
                            Text("\(groupImageCount(datasetID).formatted()) images").font(.caption).foregroundStyle(.secondary)
                            CategoryLifecycleControl(model: model, datasetID: datasetID)
                        }.frame(width: 165, alignment: .leading)
                        ForEach(ModelProductID.categoryProducts, id: \.self) { product in
                            if let entry = entries.first(where: { $0.slot.datasetID == datasetID && $0.slot.product == product }) {
                                coverageCell(entry)
                            } else { Text("—").foregroundStyle(.secondary) }
                        }
                    }
                }
            }.accessibilityIdentifier("coverage.matrix")
        }
    }

    private func coverageCell(_ entry: ModelCoverageEntry) -> some View {
        let state = ModelCoveragePresentation(entry)
        let selected = selectedEntry?.id == entry.id
        return VStack(alignment: .leading, spacing: 8) {
            Button { model.coverageEntryID = entry.id } label: {
            VStack(alignment: .leading, spacing: 5) {
                Label(state.title, systemImage: state.symbol)
                    .font(.caption.weight(.semibold)).foregroundStyle(state.color)
                    .fixedSize(horizontal: false, vertical: true)
                Text(state.modelCounts)
                    .font(.caption).foregroundStyle(.secondary)
                if let checkpoints = state.checkpointCounts {
                    Text(checkpoints).font(.caption).foregroundStyle(.secondary)
                }
                Text(entry.isRequired ? (entry.usesLatestByDefault ? "Latest default" : (entry.selectedRunID == nil ? "Required" : "Model chosen")) : "Optional")
                    .font(.caption2).foregroundStyle(.secondary)
            }.frame(maxWidth: .infinity, minHeight: 66, alignment: .leading)
                .contentShape(RoundedRectangle(cornerRadius: 9))
            }.buttonStyle(.plain)
            .help("Manage \(entry.groupName) · \(entry.slot.product.displayName)")
            .accessibilityLabel("\(entry.groupName), \(entry.slot.product.displayName), \(state.title), \(state.detailCounts)")
            .accessibilityIdentifier("coverage.slot.\(entry.id)")
            if let candidate = state.actionCandidate {
                Button(state.isReady ? "Approved & chosen" : "Approve & Use", systemImage: "checkmark.seal.fill") {
                    model.approveAndUseCoverageModel(artifact: candidate.artifact)
                }.buttonStyle(.borderedProminent).controlSize(.small)
                    .disabled(model.busy || state.isReady || !candidate.isAvailable || !candidate.canChoose)
                    .accessibilityIdentifier("coverage.quickApprove.\(entry.id)")
                if entry.slot.product != .classifier {
                    Button("Test output", systemImage: "play") { model.testCoverageModel(artifact: candidate.artifact) }.disabled(model.testControlsLocked)
                        .controlSize(.small)
                        .accessibilityIdentifier("coverage.quickTest.\(entry.id)")
                }
            } else {
                Button("Train model…") { model.trainCoverageSlot(slot: entry.slot) }
                    .controlSize(.small).disabled(model.busy)
            }
        }.padding(11).frame(maxWidth: .infinity, alignment: .leading)
            .background(selected ? Color.accentColor.opacity(0.09) : Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
            .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(selected ? Color.accentColor.opacity(0.6) : Color.primary.opacity(0.08)))
    }

    private func selectedModelActions(_ entry: ModelCoverageEntry) -> some View {
        let state = ModelCoveragePresentation(entry)
        let candidate = entry.candidates.first { $0.id == model.coverageCandidateRunID } ?? state.actionCandidate
        let ready = candidate.map { $0.isSelected && $0.isApproved && !$0.approvalIsStale && $0.isAvailable } ?? false
        return HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("\(entry.groupName) · \(entry.slot.product.displayName)").font(.headline)
                if let candidate {
                    Picker("Saved model", selection: Binding(
                        get: { candidate.id }, set: { model.coverageCandidateRunID = $0 }
                    )) {
                        ForEach(entry.candidates) { value in
                            let version = model.snapshot?.modelVersions.first { $0.id == value.id }
                            Text(version.map(ModelVersionPresentation.title) ?? "Run \(value.id.prefix(8))").tag(value.id)
                        }
                    }.labelsHidden().controlSize(.small).accessibilityIdentifier("coverage.primaryVersion")
                } else { Text(state.title).font(.caption).foregroundStyle(state.color) }
            }.frame(maxWidth: .infinity, alignment: .leading)
            if let candidate {
                Button(ready ? "Approved & chosen" : "Approve & Use", systemImage: "checkmark.seal.fill") {
                    model.approveAndUseCoverageModel(artifact: candidate.artifact)
                }.buttonStyle(.borderedProminent)
                    .disabled(model.busy || ready || !candidate.isAvailable || !candidate.canChoose)
                    .accessibilityIdentifier("coverage.primaryApprove")
                if entry.slot.product != .classifier {
                    Button("Test output", systemImage: "play") { model.testCoverageModel(artifact: candidate.artifact) }.disabled(model.testControlsLocked)
                        .accessibilityIdentifier("coverage.primaryTest")
                }
            }
        }.padding(.bottom, 6).accessibilityIdentifier("coverage.primaryActions")
    }

    private func sharedClassifier(_ entry: ModelCoverageEntry) -> some View {
        HStack(spacing: 18) {
            VStack(alignment: .leading, spacing: 4) {
                Label("Shared category classifier", systemImage: "arrow.triangle.branch").font(.callout.weight(.semibold))
                Text("Routes material images to these groups in the Texture Loom package.")
                    .font(.caption).foregroundStyle(.secondary)
            }.frame(maxWidth: .infinity, alignment: .leading)
            coverageCell(entry).frame(width: 245)
        }.padding(.top, 6)
    }

    @ViewBuilder private var diffuseModelsSection: some View {
        let datasets = model.snapshot?.datasets ?? []
        let filteredDatasets = datasets.filter { dataset in
            search.isEmpty ||
                dataset.name.localizedCaseInsensitiveContains(search) ||
                "diffuse".localizedCaseInsensitiveContains(search)
        }
        let hasAnyDiffuse = filteredDatasets.contains { !model.completedDiffuseVersions(datasetID: $0.id).isEmpty }
        if !filteredDatasets.isEmpty && hasAnyDiffuse {
            Divider().padding(.vertical, 4)
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Label("Diffuse generator models", systemImage: "photo.artframe").font(.callout.weight(.semibold))
                    Spacer()
                    Text("\(model.diffusePackageSelections.count) selected for package")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Text("Select one or more completed diffuse models per category to include in Texture Loom. Name each model and add a description.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                ForEach(filteredDatasets) { dataset in
                    let versions = model.completedDiffuseVersions(datasetID: dataset.id)
                    if !versions.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(dataset.name).font(.callout.weight(.medium))
                            ForEach(versions) { version in
                                DiffusePackageModelRow(
                                    model: model,
                                    datasetID: dataset.id,
                                    version: version,
                                    selection: model.diffusePackageSelection(datasetID: dataset.id, runID: version.id)
                                )
                            }
                        }
                        .padding(10)
                        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 9))
                        .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(Color.primary.opacity(0.08)))
                    }
                }
            }.accessibilityIdentifier("coverage.diffuseModels")
        }
    }

    private func requirementDetail(_ entry: ModelCoverageEntry) -> some View {
        FactoryPanel("\(entry.groupName) · \(entry.slot.product.displayName)", subtitle: detailSubtitle(entry)) {
            HStack(spacing: 16) {
                if entry.slot.product != .classifier {
                    Toggle("Required in this system", isOn: Binding(
                        get: { entry.isRequired }, set: { model.setModelRequirement(slot: entry.slot, required: $0) }
                    )).toggleStyle(.checkbox).disabled(model.busy)
                        .accessibilityIdentifier("coverage.required.\(entry.id)")
                    Text("\(entry.pairCount.formatted()) paired teaching \(entry.pairCount == 1 ? "example" : "examples")")
                        .font(.caption).foregroundStyle(.secondary)
                } else {
                    Label("Required shared model", systemImage: "checkmark.circle").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button(entry.slot.product == .classifier ? "Set up classifier…" : (entry.availableCount == 0 ? "Train model…" : "Train another version…"), systemImage: "sparkles") {
                    model.trainCoverageSlot(slot: entry.slot)
                }.disabled(model.busy)
                    .accessibilityIdentifier("coverage.train.\(entry.id)")
                if comparisonVersions(entry).count >= 2 {
                    Button("Compare Two Runs…", systemImage: "rectangle.split.2x1") {
                        model.prepareModelComparison(from: comparisonVersions(entry).first)
                        comparingModels = true
                    }.disabled(model.testControlsLocked).accessibilityIdentifier("coverage.compare.\(entry.id)")
                }
            }
            if let detail = entry.detail {
                Label(detail, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if entry.slot.product == .classifier {
                Text("A classifier can categorize new images before all groups are ready. Package approval requires its labels to match the current groups.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if entry.usesLatestByDefault {
                Label("Using the latest available model by default. Choose a version to keep that choice when new models are trained.", systemImage: "clock.arrow.circlepath")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("coverage.latestDefault.\(entry.id)")
            }
            if entry.candidates.isEmpty {
                Text(entry.checkpointCount > 0 ? "Choose a saved checkpoint as the model, continue training, or train a new model." : "This group has no saved model for this product. Open training to create one.")
                    .font(.callout).foregroundStyle(.secondary).padding(.vertical, 10)
            } else {
                LazyVStack(spacing: 10) {
                    ForEach(entry.candidates) { candidate in
                        ModelCoverageCandidateRow(model: model, entry: entry, candidate: candidate)
                    }
                }
            }
            let checkpoints = unfinishedVersions(entry)
            if !checkpoints.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Unfinished runs with checkpoints (\(checkpoints.count))").font(.callout.weight(.semibold))
                    Text("Open Test checkpoints to choose an epoch, compare its output and select it as a model. Continue uses the latest checkpoint in each run.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    ForEach(checkpoints) { version in
                        ModelCoverageCheckpointRow(model: model, version: version)
                    }
                }.accessibilityIdentifier("coverage.checkpoints.\(entry.id)")
            }
        }.accessibilityIdentifier("coverage.detail.\(entry.id)")
    }

    private func detailSubtitle(_ entry: ModelCoverageEntry) -> String {
        let state = ModelCoveragePresentation(entry)
        return "\(state.title) · \(state.detailCounts)"
    }
    private func groupName(_ datasetID: String) -> String {
        model.snapshot?.datasets.first { $0.id == datasetID }?.name ?? datasetID
    }
    private func groupImageCount(_ datasetID: String) -> Int {
        model.snapshot?.datasets.first { $0.id == datasetID }?.imageCount ?? 0
    }
    private func comparisonVersions(_ entry: ModelCoverageEntry) -> [ModelVersion] {
        model.snapshot?.modelVersions.filter {
            $0.datasetID == entry.slot.datasetID && $0.map == entry.slot.product.map && $0.artifact?.weightsPath != nil
        } ?? []
    }
    private func unfinishedVersions(_ entry: ModelCoverageEntry) -> [ModelVersion] {
        model.snapshot?.modelVersions.filter {
            $0.datasetID == entry.slot.datasetID && $0.map == entry.slot.product.map && $0.artifact == nil && $0.checkpoint != nil
        } ?? []
    }
}

struct ModelCoverageCheckpointRow: View {
    @Bindable var model: FactoryModel
    let version: ModelVersion

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(ModelVersionPresentation.title(version)).font(.callout.weight(.semibold)).textSelection(.enabled)
                    Text("\(version.status.capitalized) · \((version.checkpoint?.totalEpochsCompleted ?? 0).formatted()) saved epochs · \(version.checkpointVersions.count.formatted()) checkpoints")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                FactoryStatus(text: "Saved checkpoint", symbol: "pause.circle", color: .secondary)
            }
            if let settings = version.settings {
                Text(ModelVersionPresentation.summary(settings, map: version.map)).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            ModelVersionMetadataEditor(model: model, version: version)
            HStack(spacing: 10) {
                Button("Use latest checkpoint as model", systemImage: "checkmark.circle") { model.useCheckpointAsModel(version) }
                    .disabled(model.busy)
                    .accessibilityIdentifier("coverage.useCheckpoint.\(version.id)")
                Button("Continue latest checkpoint", action: continueTraining).disabled(model.busy)
                    .accessibilityIdentifier("coverage.continueCheckpoint.\(version.id)")
                Button("Test checkpoints") { model.showModelTesting(version) }.disabled(model.testControlsLocked)
                    .accessibilityIdentifier("coverage.testCheckpoint.\(version.id)")
                Spacer(minLength: 0)
                Button("Show folder") { model.reveal(version.directory) }
                    .accessibilityIdentifier("coverage.revealCheckpoint.\(version.id)")
                Button("Delete run…", role: .destructive) { model.confirmDeleteTrainingRun(version) }
                    .disabled(model.busy)
                    .accessibilityIdentifier("coverage.deleteCheckpoint.\(version.id)")
            }.controlSize(.small)
        }.padding(13).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
            .accessibilityIdentifier("coverage.checkpoint.\(version.id)")
    }

    @MainActor func continueTraining() {
        model.selectedDatasetID = version.datasetID
        model.selectedMap = version.map
        model.continueModelVersion(version, source: .checkpoint)
        model.workspaceSection = .training
    }
}

struct ModelCoverageCandidateRow: View {
    @Bindable var model: FactoryModel
    let entry: ModelCoverageEntry
    let candidate: ModelCoverageCandidate

    private var version: ModelVersion? { model.snapshot?.modelVersions.first { $0.id == candidate.id } }
    private var removesApproval: Bool { candidate.isApproved || (candidate.approvalIsStale && !candidate.isAvailable) }
    private var title: String {
        if let version { return ModelVersionPresentation.title(version) }
        return "Run \(candidate.id.prefix(8)) · \(candidate.artifact.createdAt.formatted(date: .abbreviated, time: .shortened))"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.callout.weight(.semibold)).textSelection(.enabled)
                    Text("\((version?.exportedEpochsCompleted ?? candidate.artifact.epochs).formatted()) epochs · \(candidate.artifact.architecture)")
                        .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                }
                Spacer()
                if candidate.isSelected {
                    FactoryStatus(text: "Chosen for use", symbol: "checkmark.circle.fill", color: .accentColor)
                        .accessibilityIdentifier("coverage.chosen.\(candidate.id)")
                } else if candidate.id == entry.effectiveRunID && entry.usesLatestByDefault {
                    FactoryStatus(text: "Latest default", symbol: "clock", color: .secondary)
                }
                FactoryStatus(text: candidate.approvalIsStale ? "Review changed model" : (candidate.isApproved ? "Approved" : "Not approved"),
                    symbol: candidate.isApproved && !candidate.approvalIsStale ? "checkmark.seal.fill" : "checkmark.seal",
                    color: candidate.isApproved && !candidate.approvalIsStale ? .green : .orange)
                    .accessibilityIdentifier("coverage.approval.\(candidate.id)")
            }
            if let issue = candidate.availabilityIssue {
                Label(issue, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let settings = version?.settings {
                Text(ModelVersionPresentation.summary(settings, map: version?.map)).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let version { ModelVersionMetadataEditor(model: model, version: version) }
            HStack(spacing: 10) {
                Button(candidate.isApproved && candidate.isSelected && !candidate.approvalIsStale ? "Approved & chosen" : "Approve & Use", systemImage: "checkmark.seal.fill") {
                    model.approveAndUseCoverageModel(artifact: candidate.artifact)
                }.buttonStyle(.borderedProminent)
                    .disabled(model.busy || (candidate.isApproved && candidate.isSelected && !candidate.approvalIsStale) || !candidate.isAvailable || !candidate.canChoose)
                    .accessibilityIdentifier("coverage.approveAndUse.\(candidate.id)")
                if entry.slot.product != .classifier {
                    Button("Test output") { model.testCoverageModel(artifact: candidate.artifact) }.disabled(model.testControlsLocked)
                        .accessibilityIdentifier("coverage.test.\(candidate.id)")
                }
                if let version, version.artifact?.weightsPath != nil {
                    Button("Continue training") {
                        model.selectedDatasetID = version.datasetID
                        model.selectedMap = version.map
                        model.continueModelVersion(version, source: .exportedModel)
                        model.workspaceSection = .training
                    }.disabled(model.busy)
                        .accessibilityIdentifier("coverage.continue.\(candidate.id)")
                }
                Spacer(minLength: 0)
                Button("Show folder") { model.reveal(candidate.artifact.directory) }
                if let version {
                    Button("Delete run…", role: .destructive) { model.confirmDeleteTrainingRun(version) }
                        .disabled(model.busy)
                        .accessibilityIdentifier("coverage.deleteCandidate.\(candidate.id)")
                }
            }.controlSize(.small)
            HStack(spacing: 10) {
                Button(candidate.isSelected ? "Chosen for use" : "Use without changing approval", systemImage: "checkmark.circle") {
                    model.useCoverageModel(artifact: candidate.artifact)
                }.disabled(model.busy || candidate.isSelected || !candidate.canChoose)
                    .accessibilityIdentifier("coverage.use.\(candidate.id)")
                Button(removesApproval ? "Remove approval" : "Mark approved only", systemImage: "checkmark.seal") {
                    model.setModelApproval(runID: candidate.id, approved: !removesApproval)
                }.disabled(model.busy || (!candidate.isAvailable && !removesApproval))
                    .help(removesApproval ? "Removes approval. Previously deleted checkpoints cannot be restored."
                        : "Records your review and permanently removes older checkpoints, keeping the latest resumable checkpoint and exported model.")
                    .accessibilityIdentifier("coverage.approve.\(candidate.id)")
            }.controlSize(.small)
            if let version, version.checkpoint != nil {
                Button("Use latest checkpoint as model", systemImage: "square.stack.3d.up") { model.useCheckpointAsModel(version) }
                    .disabled(model.busy).controlSize(.small)
                    .help("Exports this run's checkpoint separately, preserving its existing model and continuation state.")
                    .accessibilityIdentifier("coverage.useCheckpoint.\(candidate.id)")
            }
        }.padding(13).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
            .accessibilityIdentifier("coverage.candidate.\(candidate.id)")
    }
}

struct DiffusePackageModelRow: View {
    @Bindable var model: FactoryModel
    let datasetID: String
    let version: DiffuseGeneratorVersion
    let selection: DiffusePackageSelection?

    @State private var name = ""
    @State private var descriptionText = ""

    private var isSelected: Bool { selection != nil }
    private var defaultName: String {
        if !version.label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return version.label
        }
        return "\(version.category) · \(version.run?.resolvedArchitectureMode.shortName ?? "Diffuse")"
    }
    private var isDirty: Bool {
        guard let selection else { return false }
        return name.trimmingCharacters(in: .whitespacesAndNewlines) != selection.name ||
            descriptionText.trimmingCharacters(in: .whitespacesAndNewlines) != selection.description
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 10) {
                Toggle(isOn: Binding(
                    get: { isSelected },
                    set: { enabled in
                        model.setDiffusePackageModelSelected(
                            datasetID: datasetID,
                            runID: version.id,
                            selected: enabled,
                            name: enabled ? (name.isEmpty ? defaultName : name) : nil,
                            description: enabled ? (descriptionText.isEmpty ? version.notes : descriptionText) : nil
                        )
                    }
                )) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(isSelected && !(selection?.name.isEmpty ?? true) ? (selection?.name ?? defaultName) : defaultName)
                            .font(.callout.weight(.semibold))
                        Text(summaryText)
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .toggleStyle(.checkbox)
                .disabled(model.busy)
                .accessibilityIdentifier("coverage.diffuse.toggle.\(version.id)")
                Spacer()
                if isSelected {
                    FactoryStatus(text: "In package", symbol: "shippingbox.fill", color: .accentColor)
                }
            }
            if isSelected {
                VStack(alignment: .leading, spacing: 6) {
                    TextField("Model name for Texture Studio", text: $name)
                        .textFieldStyle(.roundedBorder)
                        .disabled(model.busy)
                        .accessibilityIdentifier("coverage.diffuse.name.\(version.id)")
                    TextField("Description (shown under the button in Texture Studio)", text: $descriptionText)
                        .textFieldStyle(.roundedBorder)
                        .disabled(model.busy)
                        .accessibilityIdentifier("coverage.diffuse.description.\(version.id)")
                    HStack {
                        Text("Run \(version.id.prefix(8)) · defaults: seed -1, \(selection?.defaultSteps ?? 32) steps, \(selection?.defaultSize ?? version.settings.imageSize) px")
                            .font(.caption2).foregroundStyle(.secondary)
                        Spacer()
                        Button("Save") {
                            model.updateDiffusePackageModelMetadata(
                                datasetID: datasetID,
                                runID: version.id,
                                name: name,
                                description: descriptionText
                            )
                        }
                        .controlSize(.small)
                        .disabled(model.busy || !isDirty || name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        .accessibilityIdentifier("coverage.diffuse.save.\(version.id)")
                    }
                }
                .padding(.leading, 22)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(isSelected ? Color.accentColor.opacity(0.08) : Color.primary.opacity(0.025), in: RoundedRectangle(cornerRadius: 8))
        .onAppear(perform: syncFields)
        .onChange(of: selection?.id) { syncFields() }
        .onChange(of: selection?.name) { syncFields() }
        .onChange(of: selection?.description) { syncFields() }
    }

    private func syncFields() {
        name = selection?.name ?? defaultName
        descriptionText = selection?.description ?? version.notes
    }

    private var summaryText: String {
        let mode = version.run?.resolvedArchitectureMode.shortName ?? version.settings.architectureMode.shortName
        let target = version.run?.resolvedTargetMode.shortName ?? version.settings.targetMode.shortName
        let epochs = version.totalEpochsCompleted
        let size = version.settings.imageSize
        return "\(mode) · \(target) · \(size) px · \(epochs.formatted()) \(epochs == 1 ? "epoch" : "epochs")"
    }
}
