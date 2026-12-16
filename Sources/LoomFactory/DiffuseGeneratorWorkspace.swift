import AppKit
import LoomCore
import SwiftUI

struct DiffuseGeneratorWorkspace: View {
    @Bindable var model: FactoryModel
    let snapshot: ProjectSnapshot
    @State private var seed = -1
    @State private var size = 1024
    @State private var steps = 32

    private var runs: [DiffuseGeneratorRun] { model.generatorRuns.filter { $0.datasetID == model.generatorCategory } }
    private var current: DiffuseGeneratorRun? { runs.first { $0.id == model.generatorRunID } ?? runs.first }

    var body: some View {
        let plan = model.generatorCategory.isEmpty ? nil : model.generatorPlan(for: model.generatorCategory)
        ScrollView {
            HStack(alignment: .top, spacing: FactoryStyle.spacing) {
                VStack(spacing: FactoryStyle.spacing) {
                    FactoryPanel("Category diffuse generator", subtitle: "Experimental · Compact NAF v2.1 flow matching on one material category.") {
                        Picker("Category", selection: $model.generatorCategory) {
                            Text("Choose a category").tag("")
                            ForEach(snapshot.datasets) { Text($0.name).tag($0.id) }
                        }
                        if let plan {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("\(plan.materialCount) materials · \(plan.sourceImageCount) diffuse maps · \(plan.visitsPerEpoch) crops per epoch")
                                    .font(.callout).foregroundStyle(.secondary)
                                if !plan.resolutions.isEmpty {
                                    Text(plan.resolutions.map { "\($0.displayName): \($0.count)" }.joined(separator: " · "))
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        } else {
                            Text("Choose a category to inspect available native resolutions.")
                                .font(.callout).foregroundStyle(.secondary)
                        }
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 12) {
                            GridRow {
                                Text("Training dimensions")
                                Picker("Training dimensions", selection: $model.generatorSettings.imageSize) {
                                    ForEach([1024, 2048, 4096], id: \.self) { value in
                                        Text("\(value.formatted()) × \(value.formatted())").tag(value)
                                    }
                                }.labelsHidden()
                                Text("Source resolutions")
                                resolutionPicker($model.generatorSettings.sourceResolutionLevels)
                            }
                            GridRow {
                                Text("Crops per larger image")
                                number("Crops per larger image", $model.generatorSettings.cropsPerHighResImage)
                                Text("Channels")
                                choices("Channels", [16, 24, 32, 48, 64], $model.generatorSettings.width)
                            }
                            GridRow {
                                Text("Epochs")
                                number("Epochs", $model.generatorSettings.epochs)
                                Text("Learning rate")
                                TextField("Learning rate", value: $model.generatorSettings.learningRate,
                                          format: .number.precision(.fractionLength(0...8))).textFieldStyle(.roundedBorder)
                            }
                            GridRow {
                                Text("Training seed")
                                number("Training seed", $model.generatorSettings.seed)
                                Spacer()
                                Spacer()
                            }
                        }
                        Text("Base-size sources run once per epoch; larger 2K–16K sources draw this many distinct random crops per epoch without scaling or rotation.")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        Toggle("Randomly flip crops (horizontal and vertical)", isOn: $model.generatorSettings.flipCrops)
                        Toggle("Keep decoded images in RAM", isOn: $model.generatorSettings.cacheImagesInMemory)
                        if model.generatorSettings.cacheImagesInMemory {
                            HStack {
                                Text("Image cache limit (MiB)")
                                number("Image cache limit (MiB)", $model.generatorSettings.imageCacheLimitMB)
                            }
                        }
                        Text("Trains a 7-stage Compact NAF v2.1 U-Net from isotropic noise to clean RGB velocity using native images and distinct random crops across selected 1K–16K sources. Use −1 for a new seed.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        if let issue = model.generatorSettings.validationIssue { Text(issue).foregroundStyle(.orange) }
                        FactoryActionButton(title: "Train Generator", symbol: "play.fill", prominent: true) { model.trainGenerator() }
                            .disabled((plan?.sourceImageCount ?? 0) == 0 || model.generatorSettings.validationIssue != nil)
                            .accessibilityIdentifier("diffuse.train")
                    }.disabled(model.busy)
                    if model.primaryBusy || !model.events.isEmpty { RunPanel(model: model) }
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
                        if let file = model.generatedDiffuse, file.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent == run.id,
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
                }.frame(width: 385).disabled(model.busy)
            }.padding(22)
        }
    }

    private func number(_ label: String, _ binding: Binding<Int>) -> some View {
        TextField(label, value: binding, format: .number.grouping(.never)).textFieldStyle(.roundedBorder)
    }

    private func choices(_ label: String, _ values: [Int], _ binding: Binding<Int>) -> some View {
        Picker(label, selection: binding) { ForEach(values, id: \.self) { Text(String($0)).tag($0) } }.labelsHidden()
    }

    private func resolutionPicker(_ binding: Binding<Int>) -> some View {
        Picker("Source resolution levels", selection: binding) {
            Text("1 (base)").tag(1)
            Text("2 (up to 2×)").tag(2)
            Text("3 (up to 4×)").tag(3)
            Text("4 (up to 8×)").tag(4)
            Text("5 (up to 16×, includes 16K)").tag(5)
            Text("Match category (all local)").tag(0)
        }.labelsHidden()
    }
}
