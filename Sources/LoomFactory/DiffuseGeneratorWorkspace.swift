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
        ScrollView {
            HStack(alignment: .top, spacing: FactoryStyle.spacing) {
                VStack(spacing: FactoryStyle.spacing) {
                    FactoryPanel("Category diffuse generator", subtitle: "Experimental · Compact NAF v2.1 flow matching on one material category.") {
                        Picker("Category", selection: $model.generatorCategory) {
                            Text("Choose a category").tag("")
                            ForEach(snapshot.datasets) { Text($0.name).tag($0.id) }
                        }
                        let count = model.generatorMaterialCounts[model.generatorCategory, default: 0]
                        Text("\(count) native materials · \(count * model.generatorSettings.samplesPerMaterial) updates per epoch")
                            .font(.callout).foregroundStyle(.secondary)
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 12) {
                            GridRow {
                                Text("Epochs")
                                number("Epochs", $model.generatorSettings.epochs)
                                Text("Samples / material")
                                number("Samples", $model.generatorSettings.samplesPerMaterial)
                            }
                            GridRow {
                                Text("Patch")
                                choices("Native patch size", [128, 256, 512], $model.generatorSettings.cropSize)
                                Text("Channels")
                                choices("Channels", [16, 24, 32, 48], $model.generatorSettings.width)
                            }
                            GridRow {
                                Text("Learning rate")
                                TextField("Learning rate", value: $model.generatorSettings.learningRate,
                                          format: .number.precision(.fractionLength(0...8))).textFieldStyle(.roundedBorder)
                                Text("Training seed")
                                number("Training seed", $model.generatorSettings.seed)
                            }
                        }
                        Toggle("Random horizontal flips", isOn: $model.generatorSettings.flipHorizontal)
                        Text("Trains a 7-stage Compact NAF v2.1 U-Net from isotropic noise to clean RGB velocity on native patches from tagged 1K+ diffuse maps. Use −1 for a new seed.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        if let issue = model.generatorSettings.validationIssue { Text(issue).foregroundStyle(.orange) }
                        FactoryActionButton(title: "Train Generator", symbol: "play.fill", prominent: true) { model.trainGenerator() }
                            .disabled(count == 0 || model.generatorSettings.validationIssue != nil)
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
                        Text("\(run.materialCount) materials · width \(run.settings.width) · seed \(seedText)").font(.caption).textSelection(.enabled)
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
}
