import AppKit
import LoomCore
import LoomNative
import SwiftUI

struct DiffuseGeneratorWorkspace: View {
    @Bindable var model: FactoryModel
    let snapshot: ProjectSnapshot
    @State private var seed = -1
    @State private var size = 1024
    @State private var steps = 32
    @State private var managedRunID = ""

    private var versions: [DiffuseGeneratorVersion] { model.scopedGeneratorVersions }
    private var usableVersions: [DiffuseGeneratorVersion] { versions.filter(\.canGenerate) }
    private var current: DiffuseGeneratorVersion? {
        usableVersions.first { $0.id == model.generatorRunID } ?? usableVersions.first
    }
    private var selectedDataset: DatasetCategory? { snapshot.datasets.first { $0.id == model.generatorCategory } }

    private var continuableTitles: [(id: String, title: String)] {
        model.continuableGeneratorVersions.map { version in
            let clean = version.label.trimmingCharacters(in: .whitespacesAndNewlines)
            let base = clean.isEmpty ? "Run \(version.id.prefix(8))" : clean
            return (version.id, "\(base) · \(version.totalUpdatesCompleted.formatted()) updates · \(version.createdAt.formatted(date: .abbreviated, time: .shortened))")
        }
    }

    private var savedRunSummaries: [ExperimentalSavedRunSummary] {
        versions.map { version in
            let s = version.settings
            let summary = "\(s.optimizer.displayName) · LR \(ModelVersionPresentation.number(s.learningRate)) · batch \(s.batchSize) × \(s.gradientAccumulationSteps) · \(s.imageSize) px · \(s.width) channels"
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
                showValidation: false
            )
        }
    }

    private var effectiveWeightSource: TrainingWeightSource? {
        guard let current else { return nil }
        let available: [TrainingWeightSource] = (current.run == nil ? [] : [.model]) + (current.checkpointVersions.isEmpty ? [] : [.checkpoint])
        if let chosen = model.generatorWeightSource, available.contains(chosen) { return chosen }
        return available.first
    }

    private var startButtonTitle: String {
        if model.continuingGenerator { return "Continue Generator Training" }
        return versions.isEmpty ? "Train Generator" : "Train Replacement Generator"
    }

    var body: some View {
        let plan = model.generatorCategory.isEmpty ? nil : model.generatorPlan(for: model.generatorCategory)
        let configured = model.effectiveGeneratorSettings
        let issue = model.generatorOptionsIssue

        HStack(alignment: .top, spacing: FactoryStyle.spacing) {
            ScrollView {
                FactoryPanel("Category diffuse generator", subtitle: "Experimental · Compact NAF v2.1 flow matching on one material category.") {
                    VStack(alignment: .leading, spacing: 7) {
                        Text("Category").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                        Picker("Category", selection: $model.generatorCategory) {
                            Text("Choose a category").tag("")
                            ForEach(snapshot.datasets) { Text($0.name).tag($0.id) }
                        }.labelsHidden().frame(maxWidth: 260, alignment: .leading)
                            .accessibilityIdentifier("diffuse.category")
                    }.disabled(model.busy)

                    if model.generatorCategoryIsClosed {
                        Label("This category is closed. Reopen it from Models to restore its sources before training.", systemImage: "archivebox")
                            .font(.callout).foregroundStyle(.orange)
                    }

                    ExperimentalSavedRunsSection(
                        runs: savedRunSummaries,
                        managedRunID: $managedRunID,
                        reviewLocked: model.reviewLocked,
                        busy: model.busy,
                        identifierPrefix: "diffuse",
                        onSaveMetadata: { runID, name, notes in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.updateGeneratorVersionMetadata(target, name: name, notes: notes)
                            }
                        },
                        onLoadModel: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.continueGeneratorVersion(target, source: .exportedModel)
                            }
                        },
                        onLoadCheckpoint: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.continueGeneratorVersion(target, source: .checkpoint)
                            }
                        },
                        onSelectForInference: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.generatorRunID = target.id
                                model.generatorWeightSource = target.run != nil ? .model : .checkpoint
                            }
                        },
                        onExportCheckpoint: { runID, checkpointID, _ in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.useGeneratorCheckpointAsModel(target, checkpointID: checkpointID)
                            }
                        },
                        onReveal: { model.reveal($0) },
                        onDelete: { runID in
                            if let target = versions.first(where: { $0.id == runID }) {
                                model.confirmDeleteGeneratorRun(target)
                            }
                        }
                    )

                    readinessCard(plan: plan)

                    TrainingFormSection(title: "Model", symbol: "cube", disabled: model.busy) {
                        ExperimentalStartAndLabelControls(
                            startMode: Binding(
                                get: { model.generatorStartMode },
                                set: { model.setGeneratorStartMode($0) }
                            ),
                            selectedVersionID: Binding(
                                get: { model.selectedGeneratorContinueVersion?.id ?? "" },
                                set: { model.selectedGeneratorContinueID = $0 }
                            ),
                            runLabel: $model.generatorRunLabel,
                            continuableVersions: continuableTitles,
                            emptyChoiceText: "No saved generator weights in this category",
                            namePrompt: "Name this run, e.g. Bricks flow · 100 epochs",
                            freshHelp: "Starts new weights and keeps every previous generator run for this category.",
                            identifierPrefix: "diffuse",
                            onRestoreSettings: { model.restoreSelectedGeneratorSettings() }
                        )

                        CompactModelArchitectureControls(
                            width: Binding(
                                get: { configured.width },
                                set: { model.generatorSettings.width = $0 }
                            ),
                            identifierPrefix: "diffuse",
                            locked: model.continuingGenerator,
                            parameterCountForWidth: { w in
                                var copy = configured; copy.width = w
                                return copy.parameterCount()
                            })
                    }

                    TrainingFormSection(title: "Optimizer and batches", symbol: "slider.horizontal.3", disabled: model.busy) {
                        OptimizerAndBatchesControls(
                            optimizer: $model.generatorSettings.optimizer,
                            learningRate: $model.generatorSettings.learningRate,
                            batchSize: $model.generatorSettings.batchSize,
                            gradientAccumulationSteps: $model.generatorSettings.gradientAccumulationSteps,
                            gradientClipPolicy: $model.generatorSettings.gradientClipPolicy,
                            gradientClipNorm: $model.generatorSettings.gradientClipNorm,
                            gradientClipWarmupStartNorm: $model.generatorSettings.gradientClipWarmupStartNorm,
                            gradientClipWarmupUpdates: $model.generatorSettings.gradientClipWarmupUpdates,
                            weightDecay: $model.generatorSettings.weightDecay,
                            excludeNormAndBiasFromWeightDecay: $model.generatorSettings.excludeNormAndBiasFromWeightDecay,
                            beta1: $model.generatorSettings.beta1,
                            beta2: $model.generatorSettings.beta2,
                            momentum: $model.generatorSettings.momentum,
                            useEMA: $model.generatorSettings.useEMA,
                            emaDecay: $model.generatorSettings.emaDecay,
                            exportEMAWeights: $model.generatorSettings.exportEMAWeights,
                            identifierPrefix: "diffuse",
                            supportsValidation: false,
                            batchItemPlural: "diffuse maps")
                    }

                    TrainingFormSection(title: "Run", symbol: "play.circle", disabled: model.busy) {
                        RunSettingsControls(
                            imageSize: $model.generatorSettings.imageSize,
                            sourceResolutionLevels: $model.generatorSettings.sourceResolutionLevels,
                            cacheImagesInMemory: $model.generatorSettings.cacheImagesInMemory,
                            imageCacheLimitMB: $model.generatorSettings.imageCacheLimitMB,
                            epochs: $model.generatorSettings.epochs,
                            device: $model.generatorSettings.device,
                            seed: $model.generatorSettings.seed,
                            identifierPrefix: "diffuse",
                            seedTitle: "Training seed",
                            seedDetail: "-1 chooses a new system seed on every start or resume, with a fresh optimizer and image order. Set a fixed seed to resume compatible checkpoint optimizer state. Separate from Draw seed.",
                            onPrepareSources: { model.prepareGeneratorSources() },
                            prepareSourcesDisabled: model.generatorCategory.isEmpty || model.generatorCategoryIsClosed || model.busy || issue != nil,
                            prepareSourcesDetail: "Check and download missing Poly Haven diffuse maps for this category, then refresh counts.")
                    }

                    TrainingFormSection(title: "Crops and image order", symbol: "crop.rotate", disabled: model.busy) {
                        CropsAndOrderControls(
                            cropsPerHighResImage: $model.generatorSettings.cropsPerHighResImage,
                            shuffleEachEpoch: $model.generatorSettings.shuffleEachEpoch,
                            flipCrops: $model.generatorSettings.flipCrops,
                            augmentationRefresh: $model.generatorSettings.augmentationRefresh,
                            flipNote: "Random flips choose horizontal and vertical directions per sample.",
                            identifierPrefix: "diffuse")
                    }

                    TrainingFormSection(title: "Learning-rate schedule", symbol: "chart.xyaxis.line", disabled: model.busy) {
                        LearningRateScheduleControls(
                            schedule: $model.generatorSettings.learningRateSchedule,
                            warmupEpochs: $model.generatorSettings.warmupEpochs,
                            warmupUpdates: $model.generatorSettings.warmupUpdates,
                            minimumLearningRateRatio: $model.generatorSettings.minimumLearningRateRatio,
                            identifierPrefix: "diffuse")
                    }

                    TrainingFormSection(title: "Checkpoints", symbol: "square.and.arrow.down", disabled: model.busy) {
                        CheckpointsOnlyControls(
                            checkpointEveryEpochs: $model.generatorSettings.checkpointEveryEpochs,
                            identifierPrefix: "diffuse")
                    }

                    if let plan {
                        NextRunSummaryCard(
                            optimizer: configured.optimizer,
                            batchSize: configured.batchSize,
                            accumulation: configured.gradientAccumulationSteps,
                            epochs: configured.epochs,
                            trainingCount: plan.trainingCount,
                            trainingMaterials: plan.trainingMaterialCount,
                            validationCount: 0,
                            validationMaterials: 0,
                            batchesPerEpoch: plan.batchesPerEpoch,
                            optimizerStepsPerEpoch: plan.optimizerStepsPerEpoch,
                            trainingSampleVisits: plan.trainingSampleVisits,
                            validationSampleVisits: 0,
                            totalBatches: plan.totalBatches,
                            totalOptimizerUpdates: plan.totalOptimizerUpdates,
                            validationFraction: 0,
                            shuffleEachEpoch: configured.shuffleEachEpoch,
                            flipCrops: configured.flipCrops,
                            augmentationRefresh: configured.augmentationRefresh,
                            itemSingular: "diffuse map",
                            itemPlural: "diffuse maps",
                            identifierPrefix: "diffuse",
                            showValidation: false,
                            batchItemSingular: "diffuse map",
                            batchItemPlural: "diffuse maps")
                    }

                    if let issue {
                        Label(issue, systemImage: "exclamationmark.triangle")
                            .font(.callout).foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("diffuse.optionsIssue")
                    }

                    FactoryActionButton(title: startButtonTitle, symbol: "play.fill", prominent: true) {
                        model.trainGenerator()
                    }
                    .disabled(!model.canTrainGenerator)
                    .accessibilityIdentifier("diffuse.train")

                    ExperimentalRunDeletionControl(
                        runCount: model.generatorRunCount,
                        nounSingular: "diffuse generator run",
                        nounPlural: "diffuse generator runs",
                        busy: model.busy,
                        identifierPrefix: "diffuse",
                        onDeleteAll: { model.confirmDeleteAllGeneratorRuns() }
                    )
                }.frame(maxWidth: .infinity)
            }

            ScrollView {
                VStack(alignment: .leading, spacing: FactoryStyle.spacing) {
                    if model.primaryBusy || model.trainingProgress != nil || !model.events.isEmpty
                        || model.checkpointStatus != nil || model.lastCheckpointDirectory != nil {
                        RunPanel(model: model)
                    }

                    FactoryPanel("Generate a diffuse map", subtitle: "Start with noise and integrate with Heun sampling. Saves a 16-bit PNG.") {
                        if let version = current, let source = effectiveWeightSource {
                            Picker("Model", selection: Binding(get: { version.id }, set: { model.generatorRunID = $0 })) {
                                ForEach(usableVersions) { choice in
                                    let clean = choice.label.trimmingCharacters(in: .whitespacesAndNewlines)
                                    let name = clean.isEmpty ? choice.category : clean
                                    Text("\(name) · \(choice.totalUpdatesCompleted) updates · \(choice.id.prefix(6))").tag(choice.id)
                                }
                            }
                            .disabled(model.testControlsLocked)
                            let seedText = version.requestedSeed == -1 ? "\(version.settings.seed) (from −1)" : String(version.settings.seed)
                            Text("\(version.materialCount) materials · \(version.settings.imageSize.formatted()) px · width \(version.settings.width) · seed \(seedText)")
                                .font(.caption).textSelection(.enabled)

                            ExperimentalWeightSourcePicker(
                                hasModel: version.run != nil,
                                checkpoints: version.checkpointVersions,
                                weightSource: $model.generatorWeightSource,
                                checkpointID: $model.generatorCheckpointID,
                                identifierPrefix: "diffuse"
                            )
                            .disabled(model.testControlsLocked)

                            Grid(alignment: .leading) {
                                GridRow { Text("Size"); choices("Map size", [1024, 2048], $size) }
                                GridRow { Text("Steps"); number("Steps", $steps) }
                                GridRow { Text("Draw seed"); number("Draw seed", $seed) }
                            }
                            .disabled(model.testControlsLocked)
                            Text("Choose 2–128 steps. Leave Draw seed at −1 to sample a different map each time.")
                                .font(.caption).foregroundStyle(.secondary)
                            FactoryActionButton(title: "Generate Diffuse", symbol: "dice", prominent: true) {
                                model.generateDiffuse(
                                    version: version, source: source,
                                    checkpointID: model.generatorCheckpointID,
                                    seed: seed, size: size, steps: steps
                                )
                            }.disabled(model.testControlsLocked || seed < -1 || !(2...128).contains(steps)).accessibilityIdentifier("diffuse.generate")

                            if model.isTesting {
                                HStack(spacing: 8) {
                                    ProgressView().controlSize(.small)
                                    Text(model.testStatus).font(.caption).foregroundStyle(.secondary)
                                    Spacer()
                                    Button("Stop") { model.cancelTest() }
                                        .disabled(model.isStoppingTest)
                                        .accessibilityIdentifier("diffuse.stop")
                                }
                            }

                            if let file = model.generatedDiffuse,
                               file.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent == version.id,
                               let image = NSImage(contentsOf: file) {
                                Image(nsImage: image).resizable().aspectRatio(contentMode: .fit).frame(maxHeight: 320)
                                Text(file.lastPathComponent).font(.caption).textSelection(.enabled)
                                Button("Show PNG in Finder") { model.reveal(file) }
                            }
                            Button("Show Generator Files") {
                                model.reveal(version.directory)
                            }
                            Text("Inspect each result at full size. Choose Import Diffuse in Texture Studio to use a PNG. Generator models stay in this project.")
                                .font(.callout).foregroundStyle(.secondary)
                        } else {
                            ContentUnavailableView("No saved generator", systemImage: "square.grid.3x3",
                                description: Text("Choose a category and train its first model, or save a checkpoint."))
                        }
                    }
                }
            }.frame(width: 385)
        }
        .padding(22)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private func readinessCard(plan: DiffuseGeneratorPlan?) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 9) {
                Image(systemName: "square.stack.3d.up").foregroundStyle(FactoryStyle.accent)
                if let dataset = selectedDataset, let plan {
                    Text("\(plan.totalSampleCount.formatted()) diffuse \(plan.totalSampleCount == 1 ? "map" : "maps") ready in \(dataset.name)")
                        .font(.callout.weight(.medium))
                } else {
                    Text("Choose the category to train.").font(.callout).foregroundStyle(.secondary)
                }
            }
            Text("Uses current non-ignored diffuse files tagged for this category at matching or larger native dimensions; originals are preserved.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let plan {
                Divider().padding(.vertical, 4)
                SourceResolutionBreakdownView(
                    sourceMaterialCount: plan.sourceMaterialCount,
                    sourceImageCount: plan.categoryImageCount,
                    trainingCount: plan.trainingCount,
                    trainingMaterialCount: plan.trainingMaterialCount,
                    validationCount: 0,
                    validationMaterialCount: 0,
                    excludedCount: plan.excludedCount,
                    unavailableMaterialCount: plan.unavailableMaterialCount,
                    resolutions: plan.resolutions,
                    itemSingular: "diffuse map",
                    itemPlural: "diffuse maps",
                    footer: "Image files include all non-ignored and ignored maps in this category. Usable diffuse maps meet the training crop dimensions.",
                    identifierPrefix: "diffuse",
                    showValidation: false)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(FactoryStyle.accent.opacity(0.06), in: RoundedRectangle(cornerRadius: 9))
    }

    private func number(_ label: String, _ binding: Binding<Int>) -> some View {
        TextField(label, value: binding, format: .number.grouping(.never)).textFieldStyle(.roundedBorder)
    }

    private func choices(_ label: String, _ values: [Int], _ binding: Binding<Int>) -> some View {
        Picker(label, selection: binding) { ForEach(values, id: \.self) { Text(String($0)).tag($0) } }.labelsHidden()
    }
}
