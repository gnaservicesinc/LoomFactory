import AppKit
import LoomCore
import SwiftUI
import UniformTypeIdentifiers

struct MissingMapsWorkspace: View {
    @Bindable var model: FactoryModel
    let snapshot: ProjectSnapshot

    @State private var diffuseURL: URL?
    @State private var normalURL: URL?
    @State private var roughnessURL: URL?
    @State private var depthURL: URL?

    private var runs: [MissingMapsRun] {
        model.missingMapsRuns.filter { $0.datasetID == model.missingMapsCategory }
    }
    private var current: MissingMapsRun? {
        runs.first { $0.id == model.missingMapsRunID } ?? runs.first
    }
    private var suppliedCount: Int {
        [diffuseURL, normalURL, roughnessURL, depthURL].compactMap { $0 }.count
    }

    var body: some View {
        let counts = model.missingMapsCounts
        let activeCount = model.missingMapsCategory.isEmpty
            ? counts.total
            : counts.byCategory[model.missingMapsCategory, default: 0]
        ScrollView {
            HStack(alignment: .top, spacing: FactoryStyle.spacing) {
                VStack(spacing: FactoryStyle.spacing) {
                    FactoryPanel("Missing maps replacer", subtitle: "Compact NAF v2.1 · infer any missing diffuse, normal, roughness, or height maps.") {
                        Picker("Category", selection: $model.missingMapsCategory) {
                            Text("All categories").tag("")
                            ForEach(snapshot.datasets) { Text($0.name).tag($0.id) }
                        }
                        Text("\(activeCount) aligned 4-map materials · \(activeCount * model.missingMapsSettings.samplesPerMaterial) updates per epoch")
                            .font(.callout).foregroundStyle(.secondary)
                        Picker("Training pattern", selection: $model.missingMapsSettings.mode) {
                            ForEach(MissingMapsTrainingMode.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 12) {
                            GridRow {
                                Text("Epochs")
                                number("Epochs", $model.missingMapsSettings.epochs)
                                Text("Samples / material")
                                number("Samples", $model.missingMapsSettings.samplesPerMaterial)
                            }
                            GridRow {
                                Text("Patch")
                                choices("Native patch size", [128, 256, 512], $model.missingMapsSettings.cropSize)
                                Text("Channels")
                                choices("Channels", [16, 24, 32, 48], $model.missingMapsSettings.width)
                            }
                            GridRow {
                                Text("Learning rate")
                                TextField("Learning rate", value: $model.missingMapsSettings.learningRate,
                                          format: .number.precision(.fractionLength(0...8))).textFieldStyle(.roundedBorder)
                                Text("Training seed")
                                number("Training seed", $model.missingMapsSettings.seed)
                            }
                        }
                        Toggle("Random horizontal and vertical flips", isOn: $model.missingMapsSettings.flipCrops)
                        Text("Trains a 12-to-8 channel Compact NAF v2.1 model on aligned 4-map native patches with randomly masked input maps and physical OpenGL normal flip consistency. Use −1 for a fresh seed.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        if let issue = model.missingMapsSettings.validationIssue {
                            Text(issue).foregroundStyle(.orange)
                        }
                        FactoryActionButton(title: "Train Replacer", symbol: "play.fill", prominent: true) {
                            model.trainMissingMaps()
                        }
                        .disabled(activeCount == 0 || model.missingMapsSettings.validationIssue != nil)
                        .accessibilityIdentifier("missingMaps.train")
                    }.disabled(model.busy)
                    if model.primaryBusy || !model.events.isEmpty { RunPanel(model: model) }
                }

                FactoryPanel("Replace missing maps", subtitle: "Supply any 1–3 aligned maps at native resolution to generate the missing ones.") {
                    if let run = current {
                        Picker("Model", selection: Binding(get: { run.id }, set: { model.missingMapsRunID = $0 })) {
                            ForEach(runs) { choice in
                                Text("\(choice.category) · \(choice.settings.mode.displayName) · \(choice.id.prefix(6))").tag(choice.id)
                            }
                        }
                        let seedText = run.requestedSeed == -1 ? "\(run.settings.seed) (from −1)" : String(run.settings.seed)
                        Text("\(run.materialCount) materials · width \(run.settings.width) · seed \(seedText)")
                            .font(.caption).textSelection(.enabled)
                        Divider()
                        slotRow(title: "Diffuse", url: $diffuseURL)
                        slotRow(title: "Normal (OpenGL)", url: $normalURL)
                        slotRow(title: "Roughness", url: $roughnessURL)
                        slotRow(title: "Height / Depth", url: $depthURL)
                        Text("All supplied maps must have identical dimensions (at least 32 px and multiples of 8). Leave at least one slot empty.")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        FactoryActionButton(title: "Generate Missing Maps", symbol: "wand.and.stars", prominent: true) {
                            model.replaceMissingMaps(run: run, diffuse: diffuseURL, normal: normalURL,
                                                     roughness: roughnessURL, depth: depthURL)
                        }
                        .disabled(suppliedCount < 1 || suppliedCount >= 4)
                        .accessibilityIdentifier("missingMaps.generate")

                        if let result = model.missingMapsResult,
                           result.outputDirectory.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent == run.id {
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
                            model.reveal(snapshot.sourceURL.appendingPathComponent(".loom-factory/missing-map-replacers/" + run.id))
                        }
                    } else {
                        ContentUnavailableView("No saved replacer model", systemImage: "square.stack.3d.down.right",
                            description: Text("Choose a category (or All categories) with aligned 4-map materials and train its model."))
                    }
                }.frame(width: 410).disabled(model.busy)
            }.padding(22)
        }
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

    private func number(_ label: String, _ binding: Binding<Int>) -> some View {
        TextField(label, value: binding, format: .number.grouping(.never)).textFieldStyle(.roundedBorder)
    }

    private func choices(_ label: String, _ values: [Int], _ binding: Binding<Int>) -> some View {
        Picker(label, selection: binding) { ForEach(values, id: \.self) { Text(String($0)).tag($0) } }.labelsHidden()
    }
}
