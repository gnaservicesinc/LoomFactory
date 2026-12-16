import AppKit
import LoomCore
import LoomNative
import SwiftUI
import UniformTypeIdentifiers

struct MissingMapsWorkspace: View {
    @Bindable var model: FactoryModel
    let snapshot: ProjectSnapshot

    @State private var diffuseURL: URL?
    @State private var normalURL: URL?
    @State private var roughnessURL: URL?
    @State private var depthURL: URL?
    @State private var managedRunID = ""

    private var versions: [MissingMapsVersion] {
        model.scopedMissingMapsVersions
    }
    private var usableVersions: [MissingMapsVersion] {
        versions.filter(\.canReplace)
    }
    private var current: MissingMapsVersion? {
        usableVersions.first { $0.id == model.missingMapsRunID } ?? usableVersions.first
    }
    private var suppliedCount: Int {
        [diffuseURL, normalURL, roughnessURL, depthURL].compactMap { $0 }.count
    }
    private var scopeTitle: String {
        snapshot.datasets.first(where: { $0.id == model.missingMapsCategory })?.name ?? "All categories"
    }

    private var continuableTitles: [(id: String, title: String)] {
        model.continuableMissingMapsVersions.map { version in
            let clean = version.label.trimmingCharacters(in: .whitespacesAndNewlines)
            let base = clean.isEmpty ? "Run \(version.id.prefix(8))" : clean
            return (version.id, "\(base) · \(version.totalUpdatesCompleted.formatted()) updates · \(version.createdAt.formatted(date: .abbreviated, time: .shortened))")
        }
    }

    private var savedRunSummaries: [ExperimentalSavedRunSummary] {
        versions.map { version in
            let s = version.settings
            let summary = "\(s.optimizer.displayName) · \(s.mode.displayName) · LR \(ModelVersionPresentation.number(s.learningRate)) · batch \(s.batchSize) × \(s.gradientAccumulationSteps) · \(s.imageSize) px · \(s.width) channels"
            return ExperimentalSavedRunSummary(
                id: version.id,
                directory: version.directory,
                label: version.label,
                notes: version.notes,
                status: version.status,
                createdAt: version.createdAt,
                epochsCompleted: version.totalEpochsCompleted,
                updatesCompleted: version.totalUpdatesCompleted,
                settingsSummary: summary,
                hasModel: version.run != nil,
                hasCheckpoint: version.checkpoint != nil,
                checkpointRevisions: version.checkpointVersions,
                history: version.history,
                lineage: version.lineage,
                showValidation: true
            )
        }
    }

    private var effectiveWeightSource: TrainingWeightSource? {
        guard let current else { return nil }
        let available: [TrainingWeightSource] = (current.run == nil ? [] : [.model]) + (current.checkpointVersions.isEmpty ? [] : [.checkpoint])
        if let chosen = model.missingMapsWeightSource, available.contains(chosen) { return chosen }
        return available.first
    }

    private var startButtonTitle: String {
        if model.continuingMissingMaps { return "Continue Replacer Training" }
        return versions.isEmpty ? "Train Replacer" : "Train Replacement Model"
    }

    var body: some View {
        let plan = model.missingMapsPlan(for: model.missingMapsCategory)
        let configured = model.effectiveMissingMapsSettings
        let issue = model.missingMapsOptionsIssue(plan: plan)

        HStack(alignment: .top, spacing: FactoryStyle.spacing) {
            ScrollView {
                FactoryPanel("Missing maps replacer", subtitle: "Compact NAF v2.1 · infer any missing diffuse, normal, roughness, or height maps.") {
                    VStack(alignment: .leading, spacing: 7) {
                        Text("Category").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                        Picker("Category", selection: $model.missingMapsCategory) {
                            Text("All categories").tag("")
                            ForEach(snapshot.datasets) { Text($0.name).tag($0.id) }
                        }.labelsHidden().frame(maxWidth: 260, alignment: .leading)
                            .accessibilityIdentifier("missingMaps.category")
                    }.disabled(model.busy)

                    if model.missingMapsCategoryIsClosed {
                        Label("This category is closed. Reopen it from Models to restore its sources before training.", systemImage: "archivebox")
                            .font(.callout).foregroundStyle(.orange)
                    }

                    ExperimentalSavedRunsSection(
                        runs: savedRunSummaries,
                        managedRunID: $managedRunID,
                        reviewLocked: model.reviewLocked,
                        busy: model.busy,
                        identifierPrefix: "missingMaps",
                        onSaveMetadata: { runID, name, notes in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.updateMissingMapsVersionMetadata(target, name: name, notes: notes)
                            }
                        },
                        onLoadModel: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.continueMissingMapsVersion(target, source: .exportedModel)
                            }
                        },
                        onLoadCheckpoint: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.continueMissingMapsVersion(target, source: .checkpoint)
                            }
                        },
                        onSelectForInference: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.missingMapsRunID = target.id
                                model.missingMapsWeightSource = target.run != nil ? .model : .checkpoint
                            }
                        },
                        onExportCheckpoint: { runID, checkpointID, preferBest in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.useMissingMapsCheckpointAsModel(
                                    target, checkpointID: checkpointID, preferBestValidation: preferBest
                                )
                            }
                        },
                        onReveal: { model.reveal($0) },
                        onDelete: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.confirmDeleteMissingMapsRun(target)
                            }
                        }
                    )

                    readinessCard(plan: plan)

                    TrainingFormSection(title: "Model", symbol: "cube", disabled: model.busy) {
                        ExperimentalStartAndLabelControls(
                            startMode: Binding(
                                get: { model.missingMapsStartMode },
                                set: { model.setMissingMapsStartMode($0) }
                            ),
                            selectedVersionID: Binding(
                                get: { model.selectedMissingMapsContinueVersion?.id ?? "" },
                                set: { model.selectedMissingMapsContinueID = $0 }
                            ),
                            runLabel: $model.missingMapsRunLabel,
                            continuableVersions: continuableTitles,
                            emptyChoiceText: "No saved replacer weights in this category",
                            namePrompt: "Name this run, e.g. Bricks 4-map · 50 epochs",
                            freshHelp: "Starts new weights and keeps every previous replacer run for this scope.",
                            identifierPrefix: "missingMaps",
                            onRestoreSettings: { model.restoreSelectedMissingMapsSettings() }
                        )

                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                            TrainingGridRow(title: "Training pattern", detail: "Chooses which combinations of missing maps are sampled at each training step.") {
                                Picker("Training pattern", selection: $model.missingMapsSettings.mode) {
                                    ForEach(MissingMapsTrainingMode.allCases) { mode in
                                        Text(mode.displayName).tag(mode)
                                    }
                                }.labelsHidden().accessibilityIdentifier("missingMaps.mode")
                            }
                        }
                        CompactModelArchitectureControls(
                            width: Binding(
                                get: { configured.width },
                                set: { model.missingMapsSettings.width = $0 }
                            ),
                            identifierPrefix: "missingMaps",
                            locked: model.continuingMissingMaps,
                            parameterCountForWidth: { w in
                                var copy = configured; copy.width = w
                                return copy.parameterCount()
                            })
                    }

                    TrainingFormSection(title: "Optimizer and batches", symbol: "slider.horizontal.3", disabled: model.busy) {
                        OptimizerAndBatchesControls(
                            optimizer: $model.missingMapsSettings.optimizer,
                            learningRate: $model.missingMapsSettings.learningRate,
                            batchSize: $model.missingMapsSettings.batchSize,
                            gradientAccumulationSteps: $model.missingMapsSettings.gradientAccumulationSteps,
                            gradientClipPolicy: $model.missingMapsSettings.gradientClipPolicy,
                            gradientClipNorm: $model.missingMapsSettings.gradientClipNorm,
                            gradientClipWarmupStartNorm: $model.missingMapsSettings.gradientClipWarmupStartNorm,
                            gradientClipWarmupUpdates: $model.missingMapsSettings.gradientClipWarmupUpdates,
                            weightDecay: $model.missingMapsSettings.weightDecay,
                            excludeNormAndBiasFromWeightDecay: $model.missingMapsSettings.excludeNormAndBiasFromWeightDecay,
                            beta1: $model.missingMapsSettings.beta1,
                            beta2: $model.missingMapsSettings.beta2,
                            momentum: $model.missingMapsSettings.momentum,
                            useEMA: $model.missingMapsSettings.useEMA,
                            emaDecay: $model.missingMapsSettings.emaDecay,
                            exportEMAWeights: $model.missingMapsSettings.exportEMAWeights,
                            identifierPrefix: "missingMaps",
                            batchItemPlural: "4-map sets")
                    }

                    TrainingFormSection(title: "Run", symbol: "play.circle", disabled: model.busy) {
                        RunSettingsControls(
                            imageSize: $model.missingMapsSettings.imageSize,
                            sourceResolutionLevels: $model.missingMapsSettings.sourceResolutionLevels,
                            cacheImagesInMemory: $model.missingMapsSettings.cacheImagesInMemory,
                            imageCacheLimitMB: $model.missingMapsSettings.imageCacheLimitMB,
                            epochs: $model.missingMapsSettings.epochs,
                            device: $model.missingMapsSettings.device,
                            seed: $model.missingMapsSettings.seed,
                            identifierPrefix: "missingMaps",
                            seedDetail: "-1 chooses a new system seed on every start or resume, with a fresh optimizer and image order. Set a fixed seed to resume compatible checkpoint optimizer state.",
                            onPrepareSources: { model.prepareMissingMapsSources() },
                            prepareSourcesDisabled: model.missingMapsCategory.isEmpty || model.missingMapsCategoryIsClosed || model.busy || issue != nil,
                            prepareSourcesDetail: model.missingMapsCategory.isEmpty
                                ? "Choose a specific category above to check and download missing Poly Haven diffuse, normal, roughness and displacement maps."
                                : "Check and download missing Poly Haven diffuse, normal, roughness and displacement maps for this category, then refresh counts.")
                    }

                    TrainingFormSection(title: "Crops and image order", symbol: "crop.rotate", disabled: model.busy) {
                        CropsAndOrderControls(
                            cropsPerHighResImage: $model.missingMapsSettings.cropsPerHighResImage,
                            shuffleEachEpoch: $model.missingMapsSettings.shuffleEachEpoch,
                            flipCrops: $model.missingMapsSettings.flipCrops,
                            augmentationRefresh: $model.missingMapsSettings.augmentationRefresh,
                            flipNote: "Random flips choose horizontal and vertical directions; OpenGL normal-map vectors follow the same transforms.",
                            identifierPrefix: "missingMaps")
                    }

                    TrainingFormSection(title: "Learning-rate schedule", symbol: "chart.xyaxis.line", disabled: model.busy) {
                        LearningRateScheduleControls(
                            schedule: $model.missingMapsSettings.learningRateSchedule,
                            warmupEpochs: $model.missingMapsSettings.warmupEpochs,
                            warmupUpdates: $model.missingMapsSettings.warmupUpdates,
                            minimumLearningRateRatio: $model.missingMapsSettings.minimumLearningRateRatio,
                            identifierPrefix: "missingMaps")
                    }

                    TrainingFormSection(title: "Validation and checkpoints", symbol: "checkmark.seal", disabled: model.busy) {
                        ValidationAndCheckpointsControls(
                            validationFraction: $model.missingMapsSettings.validationFraction,
                            validationSeed: $model.missingMapsSettings.validationSeed,
                            validationCropsPerImage: $model.missingMapsSettings.validationCropsPerImage,
                            earlyStoppingPatience: $model.missingMapsSettings.earlyStoppingPatience,
                            exportBestWeights: $model.missingMapsSettings.exportBestWeights,
                            checkpointEveryEpochs: $model.missingMapsSettings.checkpointEveryEpochs,
                            validationCount: plan.validationCount,
                            itemPlural: "aligned sets",
                            identifierPrefix: "missingMaps")
                    }

                    NextRunSummaryCard(
                        optimizer: configured.optimizer,
                        batchSize: configured.batchSize,
                        accumulation: configured.gradientAccumulationSteps,
                        epochs: configured.epochs,
                        trainingCount: plan.trainingCount,
                        trainingMaterials: plan.trainingMaterialCount,
                        validationCount: plan.validationCount,
                        validationMaterials: plan.validationMaterialCount,
                        batchesPerEpoch: plan.batchesPerEpoch,
                        optimizerStepsPerEpoch: plan.optimizerStepsPerEpoch,
                        trainingSampleVisits: plan.trainingSampleVisits,
                        validationSampleVisits: plan.validationSampleVisits,
                        totalBatches: plan.totalBatches,
                        totalOptimizerUpdates: plan.totalOptimizerUpdates,
                        validationFraction: configured.validationFraction,
                        shuffleEachEpoch: configured.shuffleEachEpoch,
                        flipCrops: configured.flipCrops,
                        augmentationRefresh: configured.augmentationRefresh,
                        itemSingular: "aligned set",
                        itemPlural: "aligned sets",
                        identifierPrefix: "missingMaps",
                        batchItemSingular: "4-map set",
                        batchItemPlural: "4-map sets")

                    if let issue {
                        Label(issue, systemImage: "exclamationmark.triangle")
                            .font(.callout).foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("missingMaps.optionsIssue")
                    }

                    FactoryActionButton(title: startButtonTitle, symbol: "play.fill", prominent: true) {
                        model.trainMissingMaps()
                    }
                    .disabled(!model.canTrainMissingMaps(plan: plan))
                    .accessibilityIdentifier("missingMaps.train")

                    ExperimentalRunDeletionControl(
                        runCount: model.missingMapsRunCount,
                        nounSingular: "missing-maps run",
                        nounPlural: "missing-maps runs",
                        busy: model.busy,
                        identifierPrefix: "missingMaps",
                        onDeleteAll: { model.confirmDeleteAllMissingMapsRuns() }
                    )
                }.frame(maxWidth: .infinity)
            }

            ScrollView {
                VStack(alignment: .leading, spacing: FactoryStyle.spacing) {
                    if model.primaryBusy || model.trainingProgress != nil || !model.events.isEmpty
                        || model.checkpointStatus != nil || model.lastCheckpointDirectory != nil {
                        RunPanel(model: model)
                    }

                    FactoryPanel("Replace missing maps", subtitle: "Supply any 1–3 aligned maps at native resolution to generate the missing ones.") {
                        if let version = current, let source = effectiveWeightSource {
                            Picker("Model", selection: Binding(get: { version.id }, set: { model.missingMapsRunID = $0 })) {
                                ForEach(usableVersions) { choice in
                                    let clean = choice.label.trimmingCharacters(in: .whitespacesAndNewlines)
                                    let name = clean.isEmpty ? choice.category : clean
                                    Text("\(name) · \(choice.settings.mode.displayName) · \(choice.id.prefix(6))").tag(choice.id)
                                }
                            }
                            .disabled(model.testControlsLocked)
                            let seedText = version.requestedSeed == -1 ? "\(version.settings.seed) (from −1)" : String(version.settings.seed)
                            Text("\(version.materialCount) materials · \(version.settings.imageSize.formatted()) px · width \(version.settings.width) · seed \(seedText)")
                                .font(.caption).textSelection(.enabled)

                            ExperimentalWeightSourcePicker(
                                hasModel: version.run != nil,
                                checkpoints: version.checkpointVersions,
                                weightSource: $model.missingMapsWeightSource,
                                checkpointID: $model.missingMapsCheckpointID,
                                identifierPrefix: "missingMaps"
                            )
                            .disabled(model.testControlsLocked)

                            Divider()
                            Group {
                                slotRow(title: "Diffuse", url: $diffuseURL)
                                slotRow(title: "Normal (OpenGL)", url: $normalURL)
                                slotRow(title: "Roughness", url: $roughnessURL)
                                slotRow(title: "Height / Depth", url: $depthURL)
                            }
                            .disabled(model.testControlsLocked)
                            Text("All supplied maps must have identical dimensions (at least 32 px, up to 16K, and multiples of 8). Leave at least one slot empty.")
                                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                            FactoryActionButton(title: "Generate Missing Maps", symbol: "wand.and.stars", prominent: true) {
                                model.replaceMissingMaps(
                                    version: version, source: source,
                                    checkpointID: model.missingMapsCheckpointID,
                                    diffuse: diffuseURL, normal: normalURL,
                                    roughness: roughnessURL, depth: depthURL
                                )
                            }
                            .disabled(model.testControlsLocked || suppliedCount < 1 || suppliedCount >= 4)
                            .accessibilityIdentifier("missingMaps.generate")

                            if model.isTesting {
                                HStack(spacing: 8) {
                                    ProgressView().controlSize(.small)
                                    Text(model.testStatus).font(.caption).foregroundStyle(.secondary)
                                    Spacer()
                                    Button("Stop") { model.cancelTest() }
                                        .disabled(model.isStoppingTest)
                                        .accessibilityIdentifier("missingMaps.stop")
                                }
                            }

                            if let result = model.missingMapsResult,
                               result.outputDirectory.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent == version.id {
                                Divider()
                                Text("Generated \(result.generatedFiles.count) map(s) · \(result.width) × \(result.height)")
                                    .font(.callout.weight(.medium))
                                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                                    ForEach([MapRole.diffuse, .normal, .roughness, .depth], id: \.self) { role in
                                        if let preview = result.previewFiles[role], let nsImage = NSImage(contentsOf: preview) {
                                            VStack(alignment: .leading, spacing: 4) {
                                                Image(nsImage: nsImage).resizable().aspectRatio(contentMode: .fit).frame(maxHeight: 140)
                                                Text(result.generatedFiles[role]?.lastPathComponent ?? role.displayName)
                                                    .font(.caption).lineLimit(1)
                                            }
                                        }
                                    }
                                }
                                Button("Show Output Folder in Finder") { model.reveal(result.outputDirectory) }
                            }
                            Button("Show Model Files") {
                                model.reveal(version.directory)
                            }
                        } else {
                            ContentUnavailableView("No saved replacer model", systemImage: "square.stack.3d.down.right",
                                description: Text("Choose a category (or All categories) with aligned 4-map materials and train its model, or save a checkpoint."))
                        }
                    }
                }
            }.frame(width: 410)
        }
        .padding(22)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private func readinessCard(plan: MissingMapsPlan) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 9) {
                Image(systemName: "square.stack.3d.up").foregroundStyle(FactoryStyle.accent)
                Text("\(plan.totalSampleCount.formatted()) aligned 4-map \(plan.totalSampleCount == 1 ? "set" : "sets") ready in \(scopeTitle)")
                    .font(.callout.weight(.medium))
            }
            Text("Requires paired diffuse, OpenGL normal, roughness and depth maps at matching native dimensions; originals are preserved.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Divider().padding(.vertical, 4)
            SourceResolutionBreakdownView(
                sourceMaterialCount: plan.sourceMaterialCount,
                sourceImageCount: plan.categoryImageCount,
                trainingCount: plan.trainingCount,
                trainingMaterialCount: plan.trainingMaterialCount,
                validationCount: plan.validationCount,
                validationMaterialCount: plan.validationMaterialCount,
                excludedCount: plan.excludedCount,
                unavailableMaterialCount: plan.unavailableMaterialCount,
                resolutions: plan.resolutions,
                itemSingular: "aligned set",
                itemPlural: "aligned sets",
                footer: "Image files include all tagged maps in scope. An aligned set needs diffuse, OpenGL normal, roughness and depth maps at matching native dimensions.",
                identifierPrefix: "missingMaps")
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(FactoryStyle.accent.opacity(0.06), in: RoundedRectangle(cornerRadius: 9))
    }


    @ViewBuilder
    private func slotRow(title: String, url: Binding<URL?>) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.callout.weight(.medium))
                Text(url.wrappedValue?.lastPathComponent ?? "Missing — will generate")
                    .font(.caption)
                    .foregroundStyle(url.wrappedValue == nil ? .orange : .secondary)
                    .lineLimit(1)
            }
            Spacer()
            if url.wrappedValue != nil {
                Button("Clear") { url.wrappedValue = nil }
            }
            Button("Choose…") { pickMap(title: title, target: url) }
        }
    }

    private func pickMap(title: String, target: Binding<URL?>) {
        let panel = NSOpenPanel()
        panel.title = "Choose \(title) Map"
        panel.allowedContentTypes = [.image]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = snapshot.sourceURL
        if panel.runModal() == .OK { target.wrappedValue = panel.url }
    }
}
