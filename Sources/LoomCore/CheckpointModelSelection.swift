import Foundation
import LoomNative

extension LoomProject {
    /// Exports the exact checkpoint as a separate immutable deployment version.
    /// The source run, its final export and its continuation state stay intact.
    @discardableResult
    public func selectCheckpointModelVersion(runID: String, datasetID: String, map: MapRole,
                                            checkpointID: String? = nil,
                                            progress: @escaping @Sendable (TrainingEvent) -> Void = { _ in }) async throws -> ModelArtifact {
        let artifact = try await exportCheckpointModelVersion(runID: runID, datasetID: datasetID, map: map,
            checkpointID: checkpointID, progress: progress)
        try activateModelVersion(runID: artifact.id, datasetID: datasetID, map: map)
        return artifact
    }

    /// Creates a reviewable Core ML candidate without changing the user's
    /// selected production model. Overnight queues use this non-selecting path.
    @discardableResult
    public func exportCheckpointModelVersion(runID: String, datasetID: String, map: MapRole,
                                            checkpointID: String? = nil,
                                            preferBestValidation: Bool = false,
                                            progress: @escaping @Sendable (TrainingEvent) -> Void = { _ in }) async throws -> ModelArtifact {
        try await exportSavedWeights(runID: runID, datasetID: datasetID, map: map, source: .checkpoint,
            checkpointID: checkpointID, mode: preferBestValidation ? .bestValidation : .checkpoint, progress: progress)
    }

    /// A new review candidate. Never reinterpret a v2 checkpoint, its optimizer or its scores as v2.1.
    public func createCompactV21Copy(runID: String, datasetID: String, map: MapRole,
                                     source: TrainingWeightSource, checkpointID: String? = nil) async throws -> ModelArtifact {
        try await exportSavedWeights(runID: runID, datasetID: datasetID, map: map, source: source,
            checkpointID: checkpointID, mode: .sharedUpsampling, progress: { _ in })
    }

    private func exportSavedWeights(runID: String, datasetID: String, map: MapRole, source weightSource: TrainingWeightSource,
                                    checkpointID: String?, mode: SavedModelExport.Mode,
                                    progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> ModelArtifact {
        let operationLease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(operationLease) {} }
        guard !operationActive else { throw LoomError("Finish or stop the current project operation before exporting saved weights.") }
        let source = try ModelTestSelection.load(runID: runID, source: weightSource, datasetID: datasetID,
            map: map, projectFolder: projectFolder, projectID: document.id, checkpointID: checkpointID)
        guard let version = try modelVersions(datasetID: datasetID, map: map).first(where: { $0.id == runID }),
              weightSource == .model ? version.artifact != nil :
                version.checkpointVersions.contains(where: { checkpointID == nil || $0.revisionID == checkpointID }),
              version.settings != nil else {
            throw LoomError("Choose saved weights belonging to this source project.")
        }
        let cancellation = NativeCancellation()
        operationActive = true; activeTraining = cancellation
        defer { operationActive = false; activeTraining = nil }
        let export = SavedModelExport(source: source, version: version, projectFolder: projectFolder, projectID: document.id,
            mode: mode, cancellation: cancellation, progress: progress)
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await Task.detached(priority: .userInitiated) { try export.run() }.value
        } onCancel: { cancellation.cancel() }
    }
}

private struct SavedModelExport: Sendable {
    enum Mode: Sendable { case checkpoint, bestValidation, sharedUpsampling }
    let source: ModelTestSelection
    let version: ModelVersion
    let projectFolder: URL
    let projectID: String
    let mode: Mode
    let cancellation: NativeCancellation
    let progress: @Sendable (TrainingEvent) -> Void

    private var parentLabel: String {
        version.label.isEmpty ? version.datasetName + " · " + version.map.displayName : version.label
    }

    func run() throws -> ModelArtifact {
        try cancellation.check()
        let original = try TrainingRunFiles.runDirectory(source.runID, projectFolder: projectFolder)
        let descriptor = try TrainingRunFiles.descriptor(at: original, source: source.source,
            checkpointID: source.source == .checkpoint ? source.checkpointID : nil)
        guard descriptor["weights_sha256"] as? String == source.weightsSHA256 else {
            throw LoomError("The selected weights changed before export. Choose the saved weights again.")
        }
        let key = source.source == .checkpoint ? "settings" : "training"
        guard let settings = TrainingRunFiles.settings(from: descriptor[key] as? [String: Any] ?? [:], descriptor: descriptor) else {
            throw LoomError("The selected weights have no consistent native model settings.")
        }
        if mode == .sharedUpsampling { return try convert(settings) }
        guard source.source == .checkpoint,
              let checkpoint = version.checkpointVersions.first(where: { source.checkpointID == nil || $0.revisionID == source.checkpointID }),
              checkpoint.updatesCompleted > 0 || checkpoint.epochsCompleted > 0 else {
            throw LoomError("This checkpoint has no completed training updates to use as a model.")
        }
        let history = descriptor["history"] as? [[String: Any]] ?? []
        var chosenURL = source.weightsURL, chosenHash = source.weightsSHA256
        var exportEpoch = checkpoint.epochsCompleted, bestValidation = false
        if mode == .bestValidation, descriptor["best_weights_path"] != nil || descriptor["best_weights_sha256"] != nil {
            guard let path = descriptor["best_weights_path"] as? String else {
                throw LoomError("The saved best-validation weights path is invalid. The latest checkpoint was preserved.")
            }
            let best = try TrainingRunFiles.containedFile(path, directory: original)
            let rows = history.filter { ($0["validation_loss"] as? Double)?.isFinite == true }
            guard let row = rows.min(by: { ($0["validation_loss"] as! Double) < ($1["validation_loss"] as! Double) }),
                  let epoch = descriptor["best_epoch"] as? Int ?? row["epoch"] as? Int,
                  epoch > 0, let selected = history.first(where: { $0["epoch"] as? Int == epoch }),
                  let selectedLoss = selected["validation_loss"] as? Double, selectedLoss.isFinite,
                  selectedLoss <= (row["validation_loss"] as! Double) + 1e-12,
                  descriptor["best_validation_loss"] == nil || descriptor["best_validation_loss"] as? Double == selectedLoss,
                  let hash = descriptor["best_weights_sha256"] as? String,
                  try NativeFactoryTraining.sha(best, cancellation: cancellation) == hash else {
                throw LoomError("The saved best-validation weights or their epoch are invalid. The latest checkpoint was preserved.")
            }
            chosenURL = best; chosenHash = hash; exportEpoch = epoch; bestValidation = true
        }
        let (bestTotal, overflow) = checkpoint.priorEpochsCompleted.addingReportingOverflow(exportEpoch)
        let checkpointLabel = bestValidation ? "best validation epoch \(overflow ? Int.max : bestTotal)" : source.checkpointID == nil ? "checkpoint" :
            "checkpoint epoch \(checkpoint.totalEpochsCompleted) · update \(checkpoint.totalUpdatesCompleted)"
        let label = parentLabel + " · " + checkpointLabel
        var training = descriptor["settings"] as? [String: Any] ?? [:]
        for key in ["history", "prior_history", "prior_epochs", "prior_updates", "prior_images", "prior_duration_seconds",
                    "updates", "elapsed_seconds", "completed_images"] {
            if let value = descriptor[key] { training[key] = value }
        }
        training["requested_epochs"] = settings.epochs
        training["epochs"] = checkpoint.epochsCompleted
        training["total_epochs"] = checkpoint.totalEpochsCompleted
        training["export_epoch"] = exportEpoch
        training["exported_from_checkpoint"] = true
        training["export_weight_policy"] = bestValidation ? "best-validation" : "latest-checkpoint"
        let exportedRow = bestValidation ? history.first(where: { $0["epoch"] as? Int == exportEpoch }) : history.last
        let loss = exportedRow?["loss"] as? Double
        let details: [String: Any] = ["checkpoint_status": descriptor["status"] ?? "saved",
            "checkpoint_updates": checkpoint.totalUpdatesCompleted, "checkpoint_id": source.checkpointID as Any? ?? NSNull()]
        progress(.init(type: "status", message: bestValidation ? "Preserving saved best-validation weights…" : "Preserving selected checkpoint weights…"))
        return try publish(chosenURL: chosenURL, chosenHash: chosenHash, settings: settings, label: label,
            training: training, epochs: checkpoint.epochsCompleted, loss: loss,
            validationLoss: exportedRow?["validation_loss"] as? Double, details: details)
    }

    private func convert(_ original: TrainingSettings) throws -> ModelArtifact {
        guard source.architecture.identifier == NativeArchitecture.compactV2Identifier,
              (source.updatesCompleted ?? 0) > 0 || (source.epochsCompleted ?? 0) > 0 else {
            throw LoomError("Choose a trained Compact NAF v2 model or checkpoint to create a v2.1 copy.")
        }
        var settings = original
        settings.modelArchitecture = NativeArchitecture.compactV2SharedIdentifier
        settings.continueLatestWeights = false
        var training = NativeFactoryTraining.settingsJSON(settings)
        training["requested_epochs"] = settings.epochs
        training["epochs"] = 0
        training["updates"] = 0
        training["prior_epochs"] = source.epochsCompleted ?? 0
        training["prior_updates"] = source.updatesCompleted ?? 0
        let details: [String: Any] = ["conversion": "compact-v2-mean-shuffle-weights",
            "parent_checkpoint_id": source.checkpointID as Any? ?? NSNull()]
        return try publish(chosenURL: source.weightsURL, chosenHash: source.weightsSHA256, settings: settings,
            label: parentLabel + " · v2.1 copy", training: training,
            epochs: 0, loss: nil, validationLoss: nil, details: details)
    }

    private func publish(chosenURL: URL, chosenHash: String, settings: TrainingSettings, label: String,
                         training: [String: Any], epochs: Int, loss: Double?,
                         validationLoss: Double?, details: [String: Any]) throws -> ModelArtifact {
        let conversion = mode == .sharedUpsampling
        let lineage = TrainingLineage(parentRunID: source.runID, source: source.source, weightsSHA256: chosenHash)
        let id = (conversion ? "compact-v21-" : "checkpoint-model-") + UUID().uuidString.lowercased()
        let destination = projectFolder.appendingPathComponent("runs/" + id, isDirectory: true)
        let staging = projectFolder.appendingPathComponent("checkpoint-exports/" + id, isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: staging) }
        let weightsURL = staging.appendingPathComponent("model.safetensors")
        try FileManager.default.copyItem(at: chosenURL, to: weightsURL)
        guard try NativeFactoryTraining.sha(weightsURL, cancellation: cancellation) == chosenHash,
              try NativeFactoryTraining.sha(chosenURL, cancellation: cancellation) == chosenHash,
              try NativeFactoryTraining.sha(source.weightsURL, cancellation: cancellation) == source.weightsSHA256 else {
            throw LoomError("The selected weights changed before export. Choose the saved weights again.")
        }
        try cancellation.check()
        var architecture = source.architecture
        var weights = try NativeWeights.read(from: weightsURL)
        var hash = chosenHash
        if conversion {
            (architecture, weights) = try architecture.sharingCompactUpsampling(weights)
            try NativeWeights.write(weights, to: weightsURL,
                metadata: ["schema": "loom-factory-model-v1", "architecture": architecture.identifier])
            hash = try NativeFactoryTraining.sha(weightsURL, cancellation: cancellation)
        }
        progress(.init(type: "status", message: "Exporting saved weights as a model…"))
        let compiled = try NativeCoreML.export(weights: weights, architecture: architecture,
            imageSize: source.imageSize, to: staging.appendingPathComponent("model.mlmodel"))
        defer { try? FileManager.default.removeItem(at: compiled) }
        try cancellation.check()
        let createdAt = Date()
        try TrainingRunFiles.writeMetadata(.init(projectID: projectID, runID: id, datasetID: source.datasetID,
            map: source.map, label: label, createdAt: createdAt, settings: settings, lineage: lineage,
            status: conversion ? "completed" : "checkpoint_export"), at: staging)
        let lineageJSON: [String: Any] = ["parent_run_id": source.runID, "source": source.source.rawValue, "weights_sha256": chosenHash]
        var model: [String: Any] = ["schema": "loom-factory-model-v1", "status": "completed", "kind": "map",
            "project_id": projectID, "dataset_id": source.datasetID, "dataset_name": version.datasetName,
            "map": source.map.rawValue, "architecture": architecture.identifier,
            "architecture_config": architecture.descriptor, "image_size": source.imageSize,
            "input_name": "rgb", "output_name": "material_map", "input_type": "multiarray",
            "input_shape": [1, 3, source.imageSize, source.imageSize], "weights_path": "model.safetensors",
            "coreml_path": "model.mlmodel", "weights_sha256": hash,
            "coreml_sha256": try NativeFactoryTraining.sha(staging.appendingPathComponent("model.mlmodel"), cancellation: cancellation),
            "parameter_count": settings.parameterCount(map: source.map), "training": training,
            "final_loss": loss as Any? ?? NSNull(), "lineage": lineageJSON,
            "final_validation_loss": validationLoss ?? NSNull(),
            "run_id": id, "run_label": label, "created_at": ISO8601DateFormatter().string(from: createdAt),
            "quality_note": "Saved weight export for human review. Export completion does not qualify prediction quality."]
        model.merge(details) { original, _ in original }
        try NativeFactoryTraining.writeJSON(model, to: staging.appendingPathComponent("model.json"))
        // An export sees no new training images. Membership follows the immutable parent lineage.
        try NativeFactoryTraining.writeJSON(["schema": "loom-factory-checkpoint-export-v1", "project_id": projectID,
            "dataset_id": source.datasetID, "map_kind": source.map.rawValue, "samples": [], "lineage": lineageJSON],
            to: staging.appendingPathComponent("request.json"))
        let artifact = ModelArtifact(id: id, kind: "map", datasetID: source.datasetID, datasetName: version.datasetName,
            map: source.map, directory: destination, createdAt: createdAt, epochs: epochs,
            loss: loss, coreMLPath: "model.mlmodel", weightsPath: "model.safetensors", architecture: architecture.identifier)
        try JSONEncoder().encode(artifact).write(to: staging.appendingPathComponent("artifact.json"), options: .atomic)
        try cancellation.check()
        try FileManager.default.moveItem(at: staging, to: destination)
        progress(.init(type: "completed", message: "Checkpoint saved as a separate model version", progress: 1))
        return artifact
    }
}
