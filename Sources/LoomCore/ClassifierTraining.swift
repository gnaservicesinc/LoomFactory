import CoreML
import Foundation
import LoomNative

extension LoomProject {
    public func trainClassifier(settings requested: ClassifierSettings,
                                auditOnStart: Bool = false,
                                progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> ModelArtifact {
        guard !operationActive else { throw LoomError("Finish or stop the current operation before training a classifier.") }
        let settings = requested.resolvedForRun()
        if let issue = settings.validationIssue { throw LoomError(issue) }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let cancellation = NativeCancellation()
        let runID = UUID().uuidString.lowercased()
        let stage = projectFolder.appendingPathComponent(".classifier-" + runID, isDirectory: true)
        let checkpoints = projectFolder.appendingPathComponent("classifier-checkpoints/" + runID, isDirectory: true)
        let control = TrainingRunControl(runID: runID, lease: lease, supportsCheckpointing: false,
            auditRoot: checkpoints.appendingPathComponent("dataset-audits", isDirectory: true),
            auditOnStart: auditOnStart)
        activeTraining = cancellation
        activeTrainingControl = control
        operationActive = true
        defer {
            control.finish()
            activeTrainingControl = nil
            activeTraining = nil
            operationActive = false
        }

        let source = ClassifierSources(images: try scanImages(), minimumSize: settings.imageSize)
        let runs = projectFolder.appendingPathComponent("runs", isDirectory: true)
        let projectID = document.id
        try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: stage) }
        if auditOnStart {
            let auditDir = try control.startDatasetAudit()
            progress(.init(type: "dataset_audit", message: "Dataset audit recording EXRs to \(auditDir.lastPathComponent)"))
        }
        let result = try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await Task.detached(priority: .userInitiated) {
                let encoder = settings.network == .texturePatch
                    ? try await PatchEncoderStore.load(cancellation: cancellation, progress: progress) : nil
                let trainer = try ClassifierTraining(source: source, settings: settings, requestedSeed: requested.seed,
                    projectID: projectID, runID: runID, stage: stage, checkpoints: checkpoints, runs: runs,
                    cancellation: cancellation, control: control, patchEncoder: encoder, progress: progress)
                let artifacts = try trainer.run()
                return (artifacts, trainer.stamps)
            }.value
        } onCancel: { cancellation.cancel() }

        // Never publish training results under labels or memberships that
        // changed during the run. Review decisions do not change eligibility.
        try cancellation.check()
        let current = ClassifierSources(images: try scanImages(), minimumSize: settings.imageSize)
        guard current.samples == source.samples else {
            throw LoomError("Classifier sources or category tags changed during training. Refresh and train again.")
        }
        try ClassifierTraining.verify(result.1)
        try Task.checkCancellation()
        try cancellation.check()
        try FileManager.default.createDirectory(at: runs, withIntermediateDirectories: true)
        var published = [URL]()
        do {
            for artifact in result.0 {
                try FileManager.default.moveItem(at: stage.appendingPathComponent(artifact.id), to: artifact.directory)
                published.append(artifact.directory)
            }
        } catch {
            for directory in published { try? FileManager.default.removeItem(at: directory) }
            throw error
        }
        // When best and last differ, the best export is made last so it
        // remains the default. Either version can be explicitly selected.
        let selected = result.0.last!
        let report = selected.classifierReport!
        let score = report.validationAccuracy.map { " · validation \($0.formatted(.percent.precision(.fractionLength(1))))" } ?? " · no held-out score"
        let extra = result.0.count == 2 ? " · final epoch \(report.completedEpochs) also saved" : ""
        progress(.init(type: "summary", message: "Saved classifier from epoch \(report.savedEpoch)\(score)\(extra)", progress: 1))
        return selected
    }
}

struct ClassifierTraining {
    let settings: ClassifierSettings
    let requestedSeed: Int
    let projectID: String
    let runID: String
    let stage: URL
    let checkpoints: URL
    let runs: URL
    let cancellation: NativeCancellation
    let control: TrainingRunControl?
    let progress: @Sendable (TrainingEvent) -> Void
    let stamps: [URL: FileStamp]
    let plan: ClassifierDataPlan
    let model: NativeClassifier

    init(source: ClassifierSources, settings: ClassifierSettings, requestedSeed: Int, projectID: String,
         runID: String, stage: URL, checkpoints: URL, runs: URL, cancellation: NativeCancellation,
         control: TrainingRunControl? = nil, patchEncoder: TexturePatchEncoder? = nil,
         progress: @escaping @Sendable (TrainingEvent) -> Void) throws {
        self.settings = settings
        self.requestedSeed = requestedSeed
        self.projectID = projectID
        self.runID = runID
        self.stage = stage
        self.checkpoints = checkpoints
        self.runs = runs
        self.cancellation = cancellation
        self.control = control
        self.progress = progress
        var stamps = [URL: FileStamp]()
        for sample in source.samples {
            guard let stamp = FileStamp.stat(sample.file.path) else {
                throw LoomError("Classifier input disappeared: \(sample.file.lastPathComponent).")
            }
            stamps[sample.file] = stamp
        }
        self.stamps = stamps
        // A duplicate under another folder name must not leak into validation.
        // Only same-length files need to be hashed. Keep copies together in
        // training and fill validation from unique materials.
        var copies = Set<URL>()
        let groups = Dictionary(grouping: source.samples) { stamps[$0.file]!.size }
        for group in groups.values where group.count > 1 {
            let hashes = try Dictionary(grouping: group) { sample in
                try NativeFileHash.sha256(sample.file, checkCancellation: cancellation.check)
            }
            for matches in hashes.values where matches.count > 1 {
                guard Set(matches.map(\.categoryID)).count == 1 else {
                    throw LoomError("Identical diffuse files have conflicting categories in \(matches.map { $0.folder.lastPathComponent }.joined(separator: ", ")).")
                }
                copies.formUnion(matches.map(\.file))
            }
        }
        plan = ClassifierDataPlan(source: source, settings: settings, trainingOnly: copies)
        guard plan.categories.count >= 2 else {
            throw LoomError("Tag qualifying diffuse images in separate material folders with at least two different categories.")
        }
        model = try NativeClassifier(size: settings.imageSize, width: settings.width, labels: plan.categories.map(\.id),
                                     network: settings.network, patchEncoder: patchEncoder)
    }

    static func verify(_ stamps: [URL: FileStamp]) throws {
        for (file, stamp) in stamps {
            guard let current = FileStamp.stat(file.path), stamp.sameContent(as: current) else {
                throw LoomError("A classifier image changed during training: \(file.lastPathComponent). Refresh and train again.")
            }
        }
    }

    private struct Epoch {
        let number: Int
        let loss: Double
        let accuracy: Double
        let correct: Int
        let validationLoss: Double
        let weights: [String: NativeTensor]
    }

    func run() throws -> [ModelArtifact] {
        try cancellation.check()
        let session: ClassifierFit
        if settings.network.usesFixedFeatures {
            session = .statistics(try TextureStatisticsTraining(model: model, weightDecay: settings.weightDecay,
                training: plan.training, cancellation: cancellation, progress: progress))
        } else {
            session = .cnn(try NativeClassifierSession(model: model, seed: UInt64(settings.seed), weightDecay: settings.weightDecay))
        }
        let batchSize = settings.batchSize
        let steps = (plan.examplesPerEpoch + batchSize - 1) / batchSize
        let total = steps * settings.epochs
        let labels = Dictionary(uniqueKeysWithValues: model.labels.enumerated().map { ($1, $0) })
        var random = FactoryRandom(seed: UInt64(settings.seed))
        let images = ClassifierViews(size: model.size)
        let validation = plan.validation.map { ClassifierExample(sample: $0, label: labels[$0.categoryID]!, view: 0) }
        let heldOut = !validation.isEmpty
        let encoder = JSONEncoder()
        try FileManager.default.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        let metadata: [String: Any] = [
            "project_id": projectID, "run_id": runID, "requested_seed": requestedSeed,
            "settings": try JSONSerialization.jsonObject(with: encoder.encode(settings)),
            "categories": try JSONSerialization.jsonObject(with: encoder.encode(plan.categories))
        ]
        try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
            .write(to: checkpoints.appendingPathComponent("run.json"), options: .atomic)
        progress(.init(type: "start", message: "\(plan.materialCount) materials · \(plan.trainingCount) training · \(plan.validationCount) validation · \(plan.examplesPerEpoch) views per epoch · seed \(settings.seed)",
                       progress: 0, totalUpdates: total, effectiveBatchSize: batchSize))
        var best: Epoch?, last: Epoch?
        var history = ["epoch,training_loss,training_accuracy,validation_loss,validation_accuracy"]
        let metrics = checkpoints.appendingPathComponent("metrics.csv")
        do {
            for epoch in 1...settings.epochs {
                try cancellation.check()
                try Self.verify(stamps)
                let examples = plan.epoch(using: &random, views: settings.views)
                var loss = 0.0, batchLoss = 0.0, correct = 0
                try images.forEach(examples, transform: settings.transform, random: &random,
                                   cancellation: cancellation, cached: { file, orientation in
                    control?.activeDatasetAuditDirectory() == nil && session.cached(file, orientation)
                }) { index, example, view in
                    let remaining = examples.count - index - 1
                    let count = min(batchSize, examples.count - (index / batchSize) * batchSize)
                    if let auditSession = control?.activeDatasetAuditDirectory() {
                        let image = try view.field ?? ClassifierField(file: example.sample.file, minimum: model.size,
                            orientation: view.orientation, cancellation: cancellation)
                        try DatasetAuditWriter.recordClassifierSample(
                            sessionDir: auditSession, epoch: epoch, order: index + 1,
                            sample: example.sample, view: example.view, orientation: image.orientation,
                            rgb: image.rgb, width: image.width, height: image.height, cancellation: cancellation
                        )
                    }
                    let result = try session.run(example.sample.file, view,
                        label: example.label, batchCount: count, cancellation: cancellation)
                    loss += result.loss!
                    batchLoss += result.loss!
                    if winner(result.probabilities) == example.label { correct += 1 }
                    let fraction = (Double(epoch - 1) + Double(index + 1) / Double(examples.count)) / Double(settings.epochs)
                    let message = "Epoch \(epoch) of \(settings.epochs) · \(index + 1) of \(examples.count) views"
                    guard (index + 1).isMultiple(of: batchSize) || remaining == 0 else {
                        progress(.init(type: "image_training", message: message, progress: 0.98 * fraction, epoch: epoch))
                        return
                    }
                    let rate = NativeTrainingOptions.learningRate(base: settings.learningRate, step: session.updates,
                        totalSteps: total, stepsPerEpoch: steps, warmupEpochs: 0, schedule: "cosine", minimumRatio: 0.05)
                    try session.apply(learningRate: rate, cancellation: cancellation)
                    // Replace atomically after each finite update, including
                    // the last partial batch. An interrupted stage is never
                    // confused with a completed, selectable model.
                    try NativeWeights.write(session.weights(), to: checkpoints.appendingPathComponent("last.safetensors"),
                        metadata: ["architecture": model.identifier, "epoch": String(epoch), "step": String(session.updates),
                                   "views": String(index + 1), "seed": String(settings.seed)])
                    progress(.init(type: "step", message: message, progress: 0.98 * fraction, epoch: epoch,
                        learningRate: rate, stepLoss: batchLoss / Double(count), update: session.updates, totalUpdates: total))
                    batchLoss = 0
                }
                loss /= Double(examples.count)
                let accuracy = Double(correct) / Double(examples.count)
                var validationCorrect = 0, validationLoss = 0.0
                try images.forEach(validation, transform: false, random: &random,
                                   cancellation: cancellation, cached: session.cached) { index, example, view in
                    let scores = try session.run(example.sample.file, view,
                                                 cancellation: cancellation).probabilities
                    validationLoss -= log(max(1e-30, Double(scores[example.label])))
                    if winner(scores) == example.label { validationCorrect += 1 }
                    progress(.init(type: "validation", message: "Epoch \(epoch) · validation \(index + 1) of \(validation.count)", epoch: epoch))
                }
                validationLoss /= Double(max(1, validation.count))
                let score = Double(validationCorrect) / Double(max(1, validation.count))
                let summary = heldOut ? " · validation \(score.formatted(.percent.precision(.fractionLength(1)))) (\(validationCorrect)/\(validation.count))" : ""
                progress(.init(type: "classifier_epoch", message: "Epoch \(epoch) · training \(accuracy.formatted(.percent.precision(.fractionLength(1))))\(summary)",
                    epoch: epoch, loss: loss, validationLoss: heldOut ? validationLoss : nil))
                history.append("\(epoch),\(loss),\(accuracy)," + (heldOut ? "\(validationLoss),\(score)" : ","))
                try history.joined(separator: "\n").write(to: metrics, atomically: true, encoding: .utf8)
                last = Epoch(number: epoch, loss: loss, accuracy: accuracy, correct: validationCorrect,
                             validationLoss: validationLoss, weights: session.weights())
                if !heldOut || best == nil || validationCorrect > best!.correct ||
                    (validationCorrect == best!.correct && validationLoss < best!.validationLoss) {
                    best = last
                } else if settings.patience > 0, epoch - best!.number >= settings.patience { break }
            }
            guard let best, let last else { throw LoomError("No classifier epoch completed.") }
            let candidates = best.number == last.number ? [best] : [last, best]
            return try candidates.map { epoch in
                try cancellation.check()
                return try export(epoch, completed: last.number, metrics: metrics)
            }
        } catch is CancellationError {
            if session.updates > 0 {
                try model.export(weights: session.weights(), to: checkpoints.appendingPathComponent("last.mlmodel"))
                progress(.init(type: "summary", message: "Stopped · saved update \(session.updates) in classifier-checkpoints/\(runID)"))
            }
            throw CancellationError()
        }
    }

    private func export(_ epoch: Epoch, completed: Int, metrics: URL) throws -> ModelArtifact {
        let id = epoch.number == completed ? runID : UUID().uuidString.lowercased()
        let folder = stage.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        progress(.init(type: "export", message: "Checking Core ML classifier from epoch \(epoch.number)", progress: 0.99))
        let nativeURL = folder.appendingPathComponent("model.mlmodel")
        let weightsURL = folder.appendingPathComponent("weights.safetensors")
        try NativeWeights.write(epoch.weights, to: weightsURL, metadata: ["architecture": model.identifier])
        try model.export(weights: epoch.weights, to: nativeURL)
        let deployment = try evaluateExport(at: nativeURL)
        let report = ClassifierReport(settings: settings, categories: plan.categories, completedEpochs: completed,
            savedEpoch: epoch.number, trainingAccuracy: epoch.accuracy, validationLoss: deployment.loss,
            requestedSeed: requestedSeed, runID: runID, correctByCategory: deployment.correct)
        let artifact = ModelArtifact(id: id, kind: "classifier", datasetID: nil, datasetName: nil, map: nil,
            directory: runs.appendingPathComponent(id), epochs: epoch.number, loss: epoch.loss,
            coreMLPath: nativeURL.lastPathComponent, weightsPath: weightsURL.lastPathComponent,
            architecture: model.identifier, classifierReport: report)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var config: [String: Any] = ["id": model.identifier, "image_size": model.size]
        if model.network.usesFixedFeatures {
            config["features"] = model.featureCount
            config["normalization"] = "training-only-tanh"
            config["head"] = "linear-softmax"
            if model.network == .texturePatch {
                config["encoder"] = "facebook/dinov2-small"
                config["encoder_revision"] = TexturePatchEncoder.revision
                config["encoder_sha256"] = TexturePatchEncoder.sha256
                config["encoder_license"] = "Apache-2.0"
                config["grid"] = TexturePatchEncoder.grid
                config["pooling"] = "global-patch-mean-mad"
            } else {
                config["scales"] = NativeClassifier.scales
                config["pooling"] = "directional-haar-mean-energy-occupancy"
            }
        } else {
            config["width"] = model.width
            config["dilations"] = NativeClassifier.dilations
            config["stride"] = 1
            config["activation"] = "tanh"
            config["pooling"] = "rgb-moments-stage-mean-abs-v2"
        }
        let descriptor: [String: Any] = [
            "schema": "loom-factory-model-v1", "kind": "classifier", "status": "completed",
            "project_id": projectID, "origin": "loom-factory", "created_at": ISO8601DateFormatter().string(from: artifact.createdAt),
            "architecture": model.identifier, "architecture_config": config,
            "coreml_path": nativeURL.lastPathComponent, "coreml_sha256": try NativeFileHash.sha256(nativeURL),
            "weights_path": weightsURL.lastPathComponent, "weights_sha256": try NativeFileHash.sha256(weightsURL),
            "input_type": "multiArray", "input_layout": "NCHW", "input_name": "native_rgb", "input_color_space": "RGB",
            "input_width": model.size, "input_height": model.size, "input_shape": [1, 3, model.size, model.size],
            "output_name": "category", "labels": plan.categories.map { ["id": $0.id, "name": $0.name, "sourceLabel": $0.id] },
            "training": try JSONSerialization.jsonObject(with: encoder.encode(report))
        ]
        try JSONSerialization.data(withJSONObject: descriptor, options: [.prettyPrinted, .sortedKeys])
            .write(to: folder.appendingPathComponent("model.json"), options: .atomic)
        try encoder.encode(artifact).write(to: folder.appendingPathComponent("artifact.json"), options: .atomic)
        try FileManager.default.copyItem(at: metrics, to: folder.appendingPathComponent("metrics.csv"))
        return artifact
    }

    func evaluateExport(at url: URL) throws -> (correct: [String: Int], loss: Double?) {
        try cancellation.check()
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let classifier = try MLModel(contentsOf: compiled)
        let native = try nativeClassifierInterface(classifier.modelDescription)
        guard native.labels == model.labels, native.tensorInput, native.width == model.size,
              native.height == model.size, native.inputName == "native_rgb", native.outputName == "category" else {
            throw LoomError("The exported classifier did not retain its native RGB input and category labels.")
        }
        var counts = [String: Int]()
        var loss = 0.0
        let samples = plan.validation.isEmpty ? Array(plan.training.prefix(1)) : plan.validation
        for sample in samples {
            try cancellation.check()
            try autoreleasepool {
                let field = try ClassifierField(file: sample.file, minimum: model.size, cancellation: cancellation)
                let input = try MLDictionaryFeatureProvider(dictionary: ["native_rgb": MLFeatureValue(multiArray: field.tensor())])
                let output = try classifier.prediction(from: input)
                guard let label = output.featureValue(for: "category")?.stringValue, native.labels.contains(label),
                      let scores = output.featureValue(for: "probabilities")?.dictionaryValue,
                      scores.count == model.labels.count, let probability = scores[sample.categoryID]?.doubleValue,
                      probability.isFinite, (0...1).contains(probability) else {
                    throw LoomError("The exported classifier did not return valid category probabilities.")
                }
                if label == sample.categoryID { counts[label, default: 0] += 1 }
                loss -= log(max(1e-30, probability))
            }
        }
        if plan.validation.isEmpty { return ([:], nil) }
        return (counts, loss / Double(samples.count))
    }

    private func winner(_ scores: [Float]) -> Int { scores.indices.max { scores[$0] < scores[$1] }! }
}
