import CoreML
import CoreVideo
import Foundation
import LoomNative

extension LoomProject {
    public func trainClassifier(settings: ClassifierSettings,
                                progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> ModelArtifact {
        guard !operationActive else { throw LoomError("Finish or stop the current operation before training a classifier.") }
        if let issue = settings.validationIssue { throw LoomError(issue) }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let cancellation = NativeCancellation()
        activeTraining = cancellation
        operationActive = true
        defer { activeTraining = nil; operationActive = false }

        let plan = ClassifierDataPlan(images: try scanImages(), settings: settings)
        guard plan.categories.count >= 2 else {
            throw LoomError("Tag diffuse images in separate material folders with at least two different categories.")
        }
        let model = try NativeClassifier(size: settings.imageSize, width: settings.width, labels: plan.categories.map(\.id), network: settings.network)
        let id = UUID().uuidString.lowercased()
        let output = projectFolder.appendingPathComponent("runs/" + id, isDirectory: true)
        let stage = projectFolder.appendingPathComponent(".classifier-" + id, isDirectory: true)
        try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: stage) }
        let projectID = document.id
        let result = try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await Task.detached(priority: .userInitiated) {
                try ClassifierTraining.run(model: model, plan: plan, settings: settings, stage: stage,
                    cancellation: cancellation, progress: progress)
            }.value
        } onCancel: { cancellation.cancel() }

        try cancellation.check()
        let nativeURL = stage.appendingPathComponent("model.mlmodel")
        let weightsURL = stage.appendingPathComponent("weights.safetensors")
        var architecture: [String: Any] = ["id": model.identifier, "width": model.width, "image_size": model.size]
        if model.network == .visionMLP {
            architecture["vision_scene_version"] = 2
            architecture["hidden_units"] = model.width * 8
        }
        let report = result.report
        let artifact = ModelArtifact(id: id, kind: "classifier", datasetID: nil, datasetName: nil, map: nil,
            directory: output, epochs: report.savedEpoch, loss: result.loss, coreMLPath: nativeURL.lastPathComponent,
            weightsPath: weightsURL.lastPathComponent, architecture: model.identifier, classifierReport: report)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let descriptor: [String: Any] = [
            "schema": "loom-factory-model-v1", "kind": "classifier", "status": "completed",
            "project_id": projectID, "origin": "loom-factory", "created_at": ISO8601DateFormatter().string(from: artifact.createdAt),
            "architecture": model.identifier, "architecture_config": architecture,
            "coreml_path": nativeURL.lastPathComponent, "coreml_sha256": try NativeFileHash.sha256(nativeURL),
            "weights_path": weightsURL.lastPathComponent, "weights_sha256": try NativeFileHash.sha256(weightsURL),
            "input_type": "image", "input_layout": "image", "input_name": "image", "input_color_space": "RGB",
            "input_width": model.size, "input_height": model.size, "output_name": "category",
            "labels": plan.categories.map { ["id": $0.id, "name": $0.name, "sourceLabel": $0.id] },
            "training": try JSONSerialization.jsonObject(with: encoder.encode(report))
        ]
        try JSONSerialization.data(withJSONObject: descriptor, options: [.prettyPrinted, .sortedKeys])
            .write(to: stage.appendingPathComponent("model.json"), options: .atomic)
        try encoder.encode(artifact).write(to: stage.appendingPathComponent("artifact.json"), options: .atomic)

        // Re-enumerate physical membership, including any external metadata edits.
        // Neither review status nor notes are part of a classifier sample.
        let current = ClassifierDataPlan(images: try scanImages(), settings: settings)
        guard current.training == plan.training, current.validation == plan.validation else {
            throw LoomError("Classifier sources or category tags changed during training. Refresh and train again.")
        }
        try result.verifySources()
        try Task.checkCancellation()
        try cancellation.check()
        try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: stage, to: output)
        let score = report.validationAccuracy.map { " · validation \($0.formatted(.percent.precision(.fractionLength(1))))" } ?? " · no held-out score"
        progress(.init(type: "summary", message: "Saved classifier from epoch \(report.savedEpoch)\(score)", progress: 1))
        return artifact
    }
}

private struct ClassifierTraining {
    let report: ClassifierReport
    let loss: Double
    let sources: [URL: FileStamp]

    func verifySources() throws {
        for (file, stamp) in sources {
            guard let current = FileStamp.stat(file.path), stamp.sameContent(as: current) else {
                throw LoomError("A classifier image changed during training: \(file.lastPathComponent). Refresh and train again.")
            }
        }
    }

    static func run(model: NativeClassifier, plan: ClassifierDataPlan, settings: ClassifierSettings, stage: URL,
                    cancellation: NativeCancellation, progress: @Sendable (TrainingEvent) -> Void) throws -> Self {
        try cancellation.check()
        let session = try NativeClassifierSession(model: model, seed: UInt64(settings.seed), weightDecay: settings.weightDecay)
        let batchSize = settings.batchSize
        let steps = (plan.examplesPerEpoch + batchSize - 1) / batchSize
        let total = steps * settings.epochs
        let classes = model.labels.count
        let labels = Dictionary(uniqueKeysWithValues: model.labels.enumerated().map { ($1, $0) })
        var random = FactoryRandom(seed: UInt64(settings.seed))
        let images = ClassifierViews(size: model.size)
        var stamps = [URL: FileStamp]()
        for sample in plan.training + plan.validation {
            guard let stamp = FileStamp.stat(sample.file.path) else {
                throw LoomError("Classifier input disappeared: \(sample.file.lastPathComponent).")
            }
            stamps[sample.file] = stamp
        }
        progress(.init(type: "start", message: "\(plan.trainingCount) training materials · \(plan.validationCount) validation · \(plan.examplesPerEpoch) views per epoch",
                       progress: 0, totalUpdates: total, effectiveBatchSize: batchSize))

        if model.network == .visionMLP {
            try images.prepareFeatures(model: model, plan: plan, settings: settings, stage: stage,
                                       cancellation: cancellation, progress: progress)
        }
        let setupShare = model.network == .visionMLP ? 0.25 : 0.0
        var savedEpoch = 0, completed = 0, bestCorrect = -1
        var bestLoss = Double.infinity, savedLoss = 0.0, savedAccuracy = 0.0
        var weights = [String: NativeTensor]()
        var history = ["epoch,training_loss,training_accuracy,validation_loss,validation_accuracy"]
        for epoch in 1...settings.epochs {
            try cancellation.check()
            let examples = plan.epoch(using: &random, views: settings.views)
            var loss = 0.0, correct = 0
            for start in stride(from: 0, to: examples.count, by: batchSize) {
                let batch = examples[start..<min(start + batchSize, examples.count)]
                var inputs = [Float](), targets = [Float](repeating: 0, count: batch.count * classes)
                inputs.reserveCapacity(batch.count * model.inputCount)
                for (i, example) in batch.enumerated() {
                    try cancellation.check()
                    try images.append(example.sample.file, view: example.view, transform: settings.transform,
                                      random: &random, to: &inputs)
                    targets[i * classes + example.label] = 1
                }
                let rate = NativeTrainingOptions.learningRate(base: settings.learningRate, step: session.updates,
                    totalSteps: total, stepsPerEpoch: steps, warmupEpochs: 0, schedule: "cosine", minimumRatio: 0.05)
                try cancellation.check()
                let result = try session.run(inputs: inputs, targets: targets, learningRate: rate)
                let stepLoss = result.loss!
                loss += stepLoss * Double(batch.count)
                for (i, example) in batch.enumerated() {
                    if winner(result.probabilities, row: i, classes: classes) == example.label { correct += 1 }
                }
                progress(.init(type: "step", message: "Epoch \(epoch) of \(settings.epochs) · \(batch.endIndex) of \(examples.count) views",
                    progress: setupShare + (0.98 - setupShare) * Double(session.updates) / Double(total), epoch: epoch,
                    learningRate: rate, stepLoss: stepLoss, update: session.updates, totalUpdates: total))
            }
            loss /= Double(examples.count)
            let accuracy = Double(correct) / Double(examples.count)
            var validationCorrect = 0, validationLoss = 0.0
            for start in stride(from: 0, to: plan.validationCount, by: batchSize) {
                let batch = plan.validation[start..<min(start + batchSize, plan.validationCount)]
                var inputs = [Float]()
                for sample in batch {
                    try cancellation.check()
                    try images.append(sample.file, view: 0, transform: false, random: &random, to: &inputs)
                }
                let scores = try session.run(inputs: inputs).probabilities
                for (i, sample) in batch.enumerated() {
                    let label = labels[sample.categoryID]!
                    validationLoss -= log(max(1e-30, Double(scores[i * classes + label])))
                    if winner(scores, row: i, classes: classes) == label { validationCorrect += 1 }
                }
            }
            let heldOut = plan.validationCount > 0
            validationLoss /= Double(max(1, plan.validationCount))
            let score = Double(validationCorrect) / Double(max(1, plan.validationCount))
            let summary = heldOut ? " · validation \(score.formatted(.percent.precision(.fractionLength(1)))) (\(validationCorrect)/\(plan.validationCount))" : ""
            progress(.init(type: "classifier_epoch", message: "Epoch \(epoch) · training \(accuracy.formatted(.percent.precision(.fractionLength(1))))\(summary)",
                epoch: epoch, loss: loss, validationLoss: heldOut ? validationLoss : nil))
            history.append("\(epoch),\(loss),\(accuracy)," + (heldOut ? "\(validationLoss),\(score)" : ","))
            completed = epoch
            if !heldOut || validationCorrect > bestCorrect || (validationCorrect == bestCorrect && validationLoss < bestLoss) {
                savedEpoch = epoch
                savedLoss = loss
                savedAccuracy = accuracy
                bestLoss = validationLoss
                bestCorrect = validationCorrect
                weights = session.weights()
            } else if settings.patience > 0, epoch - savedEpoch >= settings.patience {
                break
            }
        }
        try cancellation.check()
        progress(.init(type: "export", message: "Checking Core ML classifier from epoch \(savedEpoch)", progress: 0.99))
        try NativeWeights.write(weights, to: stage.appendingPathComponent("weights.safetensors"),
                                metadata: ["architecture": model.identifier])
        let nativeURL = stage.appendingPathComponent("model.mlmodel")
        try model.export(weights: weights, to: nativeURL)
        let deployment = try evaluateExport(at: nativeURL, model: model, plan: plan, cancellation: cancellation)
        let report = ClassifierReport(settings: settings, categories: plan.categories, completedEpochs: completed,
            savedEpoch: savedEpoch, trainingAccuracy: savedAccuracy, validationLoss: deployment.loss,
            correctByCategory: deployment.correct)
        try history.joined(separator: "\n").write(to: stage.appendingPathComponent("metrics.csv"), atomically: true, encoding: .utf8)
        return Self(report: report, loss: savedLoss, sources: stamps)
    }

    // Score the compiled candidate through the same image input and Core ML
    // configuration as Categorize. Precision differences can change close calls.
    private static func evaluateExport(at url: URL, model: NativeClassifier, plan: ClassifierDataPlan,
                                       cancellation: NativeCancellation) throws -> (correct: [String: Int], loss: Double?) {
        try cancellation.check()
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let classifier = try MLModel(contentsOf: compiled)
        let native = try nativeClassifierInterface(classifier.modelDescription)
        guard native.labels == model.labels, !native.tensorInput, native.width == model.size,
              native.height == model.size, native.inputName == "image", native.outputName == "category" else {
            throw LoomError("The exported classifier did not retain its RGB input and category labels.")
        }
        var counts = [String: Int]()
        var loss = 0.0
        // Even a run with no holdout must prove it can make a prediction.
        let samples = plan.validation.isEmpty ? Array(plan.training.prefix(1)) : plan.validation
        for sample in samples {
            try cancellation.check()
            try autoreleasepool {
                let pixels = try classifierPixelBuffer(sample.file, width: model.size, height: model.size,
                                                        format: kCVPixelFormatType_32BGRA)
                let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pixels)])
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

    private static func winner(_ probabilities: [Float], row: Int, classes: Int) -> Int {
        let start = row * classes
        return (0..<classes).max { probabilities[start + $0] < probabilities[start + $1] }!
    }
}
