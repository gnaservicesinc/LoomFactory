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

    private var runs: [DiffuseGeneratorRun] { model.generatorRuns.filter { $0.datasetID == model.generatorCategory } }
    private var current: DiffuseGeneratorRun? { runs.first { $0.id == model.generatorRunID } ?? runs.first }
    private var selectedDataset: DatasetCategory? { snapshot.datasets.first { $0.id == model.generatorCategory } }

    var body: some View {
        let plan = model.generatorCategory.isEmpty ? nil : model.generatorPlan(for: model.generatorCategory)
        let issue = optionsIssue(plan: plan)
        let canTrain = !model.busy && !model.generatorCategoryIsClosed && issue == nil && (plan?.trainingCount ?? 0) > 0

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

                    readinessCard(plan: plan)

                    TrainingFormSection(title: "Model", symbol: "cube", disabled: model.busy) {
                        CompactModelArchitectureControls(width: $model.generatorSettings.width,
                            identifierPrefix: "diffuse",
                            parameterCountForWidth: { w in
                                var copy = model.generatorSettings; copy.width = w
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
                            identifierPrefix: "diffuse")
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
                            identifierPrefix: "diffuse")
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

                    TrainingFormSection(title: "Validation and checkpoints", symbol: "checkmark.seal", disabled: model.busy) {
                        ValidationAndCheckpointsControls(
                            validationFraction: $model.generatorSettings.validationFraction,
                            validationSeed: $model.generatorSettings.validationSeed,
                            validationCropsPerImage: $model.generatorSettings.validationCropsPerImage,
                            earlyStoppingPatience: $model.generatorSettings.earlyStoppingPatience,
                            exportBestWeights: $model.generatorSettings.exportBestWeights,
                            checkpointEveryEpochs: $model.generatorSettings.checkpointEveryEpochs,
                            validationCount: plan?.validationCount ?? 0,
                            itemPlural: "diffuse maps",
                            identifierPrefix: "diffuse")
                    }

                    if let plan {
                        NextRunSummaryCard(
                            optimizer: model.generatorSettings.optimizer,
                            batchSize: model.generatorSettings.batchSize,
                            accumulation: model.generatorSettings.gradientAccumulationSteps,
                            epochs: model.generatorSettings.epochs,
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
                            validationFraction: model.generatorSettings.validationFraction,
                            shuffleEachEpoch: model.generatorSettings.shuffleEachEpoch,
                            flipCrops: model.generatorSettings.flipCrops,
                            augmentationRefresh: model.generatorSettings.augmentationRefresh,
                            itemSingular: "diffuse map",
                            itemPlural: "diffuse maps",
                            identifierPrefix: "diffuse")
                    }

                    if let issue {
                        Label(issue, systemImage: "exclamationmark.triangle")
                            .font(.callout).foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("diffuse.optionsIssue")
                    }

                    FactoryActionButton(title: "Train Generator", symbol: "play.fill", prominent: true) {
                        model.trainGenerator()
                    }
                    .disabled(!canTrain)
                    .accessibilityIdentifier("diffuse.train")
                }.frame(maxWidth: .infinity)
            }

            ScrollView {
                VStack(alignment: .leading, spacing: FactoryStyle.spacing) {
                    if model.primaryBusy || model.trainingProgress != nil || !model.events.isEmpty {
                        RunPanel(model: model)
                    }

                    FactoryPanel("Generate a diffuse map", subtitle: "Start with noise and integrate with Heun sampling. Saves a 16-bit PNG.") {
                        if let run = current {
                            Picker("Model", selection: Binding(get: { run.id }, set: { model.generatorRunID = $0 })) {
                                ForEach(runs) { choice in
                                    Text("\(choice.category) · \(choice.updates) updates · \(choice.id.prefix(6))").tag(choice.id)
                                }
                            }
                            let seedText = run.requestedSeed == -1 ? "\(run.settings.seed) (from −1)" : String(run.settings.seed)
                            Text("\(run.materialCount) materials · \(run.settings.imageSize.formatted()) px · width \(run.settings.width) · seed \(seedText)")
                                .font(.caption).textSelection(.enabled)
                            Grid(alignment: .leading) {
                                GridRow { Text("Size"); choices("Map size", [1024, 2048], $size) }
                                GridRow { Text("Steps"); number("Steps", $steps) }
                                GridRow { Text("Draw seed"); number("Draw seed", $seed) }
                            }
                            Text("Choose 2–128 steps. Leave the seed at −1 to draw a different map each time.")
                                .font(.caption).foregroundStyle(.secondary)
                            FactoryActionButton(title: "Generate Diffuse", symbol: "dice", prominent: true) {
                                model.generateDiffuse(run: run, seed: seed, size: size, steps: steps)
                            }.disabled(seed < -1 || !(2...128).contains(steps)).accessibilityIdentifier("diffuse.generate")
                            if let file = model.generatedDiffuse,
                               file.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent == run.id,
                               let image = NSImage(contentsOf: file) {
                                Image(nsImage: image).resizable().aspectRatio(contentMode: .fit).frame(maxHeight: 320)
                                Text(file.lastPathComponent).font(.caption).textSelection(.enabled)
                                Button("Show PNG in Finder") { model.reveal(file) }
                            }
                            Button("Show Generator Files") {
                                model.reveal(snapshot.sourceURL.appendingPathComponent(".loom-factory/diffuse-generators/" + run.id))
                            }
                            Text("Inspect each result at full size. Choose Import Diffuse in Texture Studio to use a PNG. Generator models stay in this project.")
                                .font(.callout).foregroundStyle(.secondary)
                        } else {
                            ContentUnavailableView("No saved generator", systemImage: "square.grid.3x3",
                                description: Text("Choose a category and train its first model."))
                        }
                    }.disabled(model.busy)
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
                    validationCount: plan.validationCount,
                    validationMaterialCount: plan.validationMaterialCount,
                    excludedCount: plan.excludedCount,
                    unavailableMaterialCount: plan.unavailableMaterialCount,
                    resolutions: plan.resolutions,
                    itemSingular: "diffuse map",
                    itemPlural: "diffuse maps",
                    footer: "Image files include all non-ignored and ignored maps in this category. Usable diffuse maps meet the training crop dimensions.",
                    identifierPrefix: "diffuse")
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(FactoryStyle.accent.opacity(0.06), in: RoundedRectangle(cornerRadius: 9))
    }

    private func optionsIssue(plan: DiffuseGeneratorPlan?) -> String? {
        if let issue = model.generatorSettings.validationIssue { return issue }
        if let plan, model.generatorSettings.earlyStoppingPatience > 0, plan.validationCount == 0 {
            return "Early stopping needs held-out pairs from another material folder. Disable early stopping or add another tagged material folder."
        }
        return nil
    }

    private func number(_ label: String, _ binding: Binding<Int>) -> some View {
        TextField(label, value: binding, format: .number.grouping(.never)).textFieldStyle(.roundedBorder)
    }

    private func choices(_ label: String, _ values: [Int], _ binding: Binding<Int>) -> some View {
        Picker(label, selection: binding) { ForEach(values, id: \.self) { Text(String($0)).tag($0) } }.labelsHidden()
    }
}
