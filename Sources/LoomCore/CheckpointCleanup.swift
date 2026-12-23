import Foundation

public struct CheckpointCleanupSummary: Sendable, Equatable {
    public var runCount: Int = 0
    public var checkpointCount: Int = 0
    public var unfinishedRunCount: Int = 0
    public var unapprovedModelCount: Int = 0
    public var fileCount: Int = 0
    public var byteCount: Int64 = 0
    public var hasWork: Bool { fileCount > 0 || unfinishedRunCount > 0 || unapprovedModelCount > 0 }
    public var formattedSize: String { ByteCountFormatter.string(fromByteCount: byteCount, countStyle: .file) }
    public var message: String {
        var parts: [String] = []
        if unapprovedModelCount > 0 {
            parts.append("\(unapprovedModelCount) unapproved \(unapprovedModelCount == 1 ? "model" : "models")")
        }
        if unfinishedRunCount > 0 {
            parts.append("\(unfinishedRunCount) unfinished checkpoint \(unfinishedRunCount == 1 ? "run" : "runs")")
        }
        if checkpointCount > 0 {
            parts.append("\(checkpointCount) older \(checkpointCount == 1 ? "checkpoint" : "checkpoints")")
        }
        if !parts.isEmpty {
            let summaryList: String
            switch parts.count {
            case 1: summaryList = parts[0]
            case 2: summaryList = "\(parts[0]) and \(parts[1])"
            default: summaryList = "\(parts[0]), \(parts[1]), and \(parts[2])"
            }
            if unapprovedModelCount == 0 && unfinishedRunCount == 0 {
                return "Removed \(summaryList) from \(runCount) approved \(runCount == 1 ? "model" : "models") (\(formattedSize))."
            }
            if unapprovedModelCount == 0 && checkpointCount == 0 {
                return "Removed \(summaryList) for approved models (\(formattedSize))."
            }
            return "Removed \(summaryList) (\(formattedSize))."
        }
        if fileCount > 0 {
            return "Compacted training logs for \(runCount) approved models (\(formattedSize))."
        }
        return "Removed 0 older checkpoints from \(runCount) approved models (\(formattedSize))."
    }
}

extension LoomProject {
    /// A read-only estimate. Execution always rebuilds the plan under the project lease.
    public func approvedCheckpointCleanupPreview() throws -> CheckpointCleanupSummary {
        CheckpointCleanup.summary(try approvedCheckpointCleanupPlans())
    }

    /// Permanently removes only obsolete checkpoint revisions of currently approved
    /// exports. Trash would keep consuming the same disk space.
    public func cleanupApprovedCheckpoints() throws -> CheckpointCleanupSummary {
        guard !operationActive, activeTraining == nil, activeProcess?.isRunning != true else {
            throw LoomError("Finish or save and stop the current operation before cleaning checkpoints.")
        }
        try CheckpointCleanup.validateRoot(projectFolder)
        let lease = try TrainingQueueLease.requireExclusive(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        return try CheckpointCleanup.execute(approvedCheckpointCleanupPlans())
    }

    private func approvedCheckpointCleanupPlans() throws -> [CheckpointCleanup.Plan] {
        let management = try loadModelManagement()
        let selection = try loadModelSelection()
        let artifacts = try loadArtifacts()
        let approvedMapArtifacts = artifacts.filter {
            $0.kind == "map" && modelApprovalState(for: $0, management: management).approved
        }
        var plans = try approvedMapArtifacts.map {
            try CheckpointCleanup.plan(artifact: $0, projectFolder: projectFolder, projectID: document.id)
        }
        let approvedSlots = Set(approvedMapArtifacts.compactMap { modelSlot(for: $0) })
        guard !approvedSlots.isEmpty else { return plans }

        var protectedRunIDs: Set<String> = []
        protectedRunIDs.formUnion(management.approvals.map(\.runID))
        protectedRunIDs.formUnion(selection.models.map(\.runID))
        if let classifierRunID = management.classifierRunID { protectedRunIDs.insert(classifierRunID) }
        let approvedArtifactPaths = Set(approvedMapArtifacts.map { $0.directory.standardizedFileURL.resolvingSymlinksInPath().path })
        let allArtifactPaths = Set(artifacts.map { $0.directory.standardizedFileURL.resolvingSymlinksInPath().path })

        var seenPaths: Set<String> = []
        let unapprovedModels = artifacts
            .filter { artifact in
                guard artifact.kind == "map",
                      let slot = modelSlot(for: artifact),
                      approvedSlots.contains(slot) else {
                    return false
                }
                let resolvedPath = artifact.directory.standardizedFileURL.resolvingSymlinksInPath().path
                guard !protectedRunIDs.contains(artifact.directory.lastPathComponent),
                      !approvedArtifactPaths.contains(resolvedPath),
                      seenPaths.insert(resolvedPath).inserted else {
                    return false
                }
                return true
            }
            .sorted { $0.directory.path < $1.directory.path }

        for artifact in unapprovedModels {
            plans.append(try CheckpointCleanup.planUnapprovedModel(artifact: artifact, projectFolder: projectFolder, projectID: document.id))
        }

        let unfinished = try loadCheckpoints()
            .filter { checkpoint in
                guard let product = ModelProductID.categoryProducts.first(where: { $0.map == checkpoint.map }),
                      approvedSlots.contains(ModelSlot(group: .dataset(checkpoint.datasetID), product: product)) else {
                    return false
                }
                let resolvedPath = checkpoint.directory.standardizedFileURL.resolvingSymlinksInPath().path
                guard !protectedRunIDs.contains(checkpoint.directory.lastPathComponent),
                      !allArtifactPaths.contains(resolvedPath),
                      seenPaths.insert(resolvedPath).inserted else {
                    return false
                }
                return true
            }
            .sorted { $0.directory.path < $1.directory.path }

        for checkpoint in unfinished {
            plans.append(try CheckpointCleanup.planUnfinishedRun(checkpoint: checkpoint, projectFolder: projectFolder, projectID: document.id))
        }
        return plans
    }
}

enum CheckpointCleanup {
    enum RunRemoval {
        case none
        case unfinishedRun
        case unapprovedModel
    }

    struct Plan {
        let directory: URL
        let checkpointCount: Int
        let files: [URL]
        let byteCount: Int64
        var historyData: Data? = nil
        var compactedLogURL: URL? = nil
        var compactedLogData: Data? = nil
        var compactedLogSavedBytes: Int64 = 0
        var runRemoval: RunRemoval = .none
        var removedRunFileCount: Int = 0
    }

    static func validateRoot(_ directory: URL) throws {
        let values = try directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink != true,
              directory.standardizedFileURL == directory.standardizedFileURL.resolvingSymlinksInPath() else {
            throw LoomError("The checkpoint folder was replaced by a link. Reopen the source folder.")
        }
    }

    static func plan(artifact: ModelArtifact, projectFolder: URL, projectID: String) throws -> Plan {
        try validateRoot(projectFolder)
        try validateRoot(projectFolder.appendingPathComponent("runs", isDirectory: true))
        let directory = try TrainingRunFiles.ownedRun(artifact.directory, projectFolder: projectFolder)
        let archives = try CheckpointArchive.descriptors(in: directory).filter { $0.lastPathComponent != "checkpoint.json" }
        let logCandidate = directory.appendingPathComponent("training.log")
        let logExists = FileManager.default.fileExists(atPath: logCandidate.path)
            || ((try? logCandidate.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true)
        let hasOversizedLog = ((try? logCandidate.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) > TrainingLogCompactor.retainedByteLimit
        guard !archives.isEmpty || hasOversizedLog else { return Plan(directory: directory, checkpointCount: 0, files: [], byteCount: 0) }
        let latest = try TrainingRunFiles.descriptor(at: directory, source: .checkpoint)
        try validateIdentity(latest, artifact: artifact, projectID: projectID)
        // Hash every retained tensor, including optimizer and best-validation state,
        // before removing any recovery point. Never fall back to an older checkpoint.
        var protected = try referencedFiles(latest, directory: directory)
        let model = try TrainingRunFiles.descriptor(at: directory, source: .model)
        for key in ["weights_path", "coreml_path", "optimizer_path", "best_weights_path", "ema_weights_path"] {
            if let path = model[key] as? String {
                let file = directory.appendingPathComponent(path).standardizedFileURL
                if key == "coreml_path", (try file.resourceValues(forKeys: [.isDirectoryKey])).isDirectory == true {
                    try validateRoot(file)
                    guard file.path.hasPrefix(directory.path + "/") else { throw LoomError("The native model is outside its run.") }
                    protected.insert(file)
                } else { protected.insert(try TrainingRunFiles.containedFile(path, directory: directory)) }
            }
        }
        return try planRevisions(directory: directory, archives: archives, latest: latest,
            protected: protected, compactLog: logExists) { descriptor in
            try validateIdentity(descriptor, artifact: artifact, projectID: projectID)
        }
    }

    /// Only a completed export with a complete latest recovery point is eligible.
    /// Keep all logs, samples, base files and incoming refiner state intact.
    static func diffusePlan(run: DiffuseGeneratorRun, directory: URL) throws -> Plan {
        try validateRoot(directory)
        let archives = try CheckpointArchive.descriptors(in: directory).filter { $0.lastPathComponent != "checkpoint.json" }
        guard archives.count > 1 else { return Plan(directory: directory, checkpointCount: 0, files: [], byteCount: 0) }
        let latest = try NativeFactoryTraining.json(TrainingRunFiles.containedFile("checkpoint.json", directory: directory))
        guard let id = latest["checkpoint_id"] as? String,
              archives.contains(where: { $0.lastPathComponent == "checkpoint-\(id).json" }),
              latest["status"] as? String == "completed",
              latest["optimizer_path"] as? String != nil,
              (latest["optimizer_updates"] as? Int ?? 0) > 0,
              let settings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: latest["settings"]),
              settings.normalized(forRecordedArchitecture: run.architecture) == run.normalizedSettings,
              !run.settings.useEMA || latest["ema_weights_path"] as? String != nil,
              latest["architecture"] as? String == run.architecture,
              latest["product"] as? String == run.product,
              latest["updates"] as? Int == run.updates - (run.priorUpdates ?? 0),
              run.updates > 0, run.id == directory.lastPathComponent else {
            throw LoomError("The latest checkpoint is incomplete or differs from the published generator.")
        }
        if run.resolvedArchitectureMode == .cascaded {
            guard latest["stage"] as? String == "refiner",
                  latest["base_weights_path"] as? String == "base-weights.safetensors",
                  latest["base_coreml_path"] as? String == "base.mlmodel",
                  latest["base_weights_sha256"] as? String == run.baseWeightsSHA256,
                  latest["base_coreml_sha256"] as? String == run.baseCoreMLSHA256 else {
                throw LoomError("The refiner checkpoint is missing its matching base model.")
            }
        }
        let protected = try referencedFiles(latest, directory: directory)
        return try planRevisions(directory: directory, archives: archives, latest: latest,
            protected: protected, compactLog: false) { d in
            guard d["schema"] as? String == "loom-factory-checkpoint-v1", d["kind"] as? String == "experimental",
                  d["project_id"] as? String == run.projectID, d["dataset_id"] as? String == run.datasetID,
                  d["run_id"] as? String == run.id,
                  let updates = d["updates"] as? Int, updates > 0,
                  let revision = d["checkpoint_id"] as? String, UUID(uuidString: revision) != nil,
                  let arch = d["architecture"] as? String, arch == run.architecture || arch == run.baseArchitecture else {
                throw LoomError("A checkpoint does not belong to this published generator.")
            }
            for (key, prefix) in [("weights", "checkpoint"), ("optimizer", "optimizer"), ("ema_weights", "ema"), ("best_weights", "best")] {
                if let path = d[key + "_path"] as? String, path != "\(prefix)-\(revision).safetensors" {
                    throw LoomError("A diffuse checkpoint points outside its own revision.")
                }
            }
        }
    }

    private static func planRevisions(directory: URL, archives: [URL], latest: [String: Any],
                                      protected: Set<URL>, compactLog: Bool,
                                      validate: ([String: Any]) throws -> Void) throws -> Plan {
        let latestID = latest["checkpoint_id"] as? String
        var tensors: Set<URL> = [], descriptors: [URL] = []
        let historyURL = directory.appendingPathComponent("pruned-checkpoints.json")
        var history: [String: Any] = [:]
        var previousHistoryBytes = 0
        if FileManager.default.fileExists(atPath: historyURL.path) {
            let file = try TrainingRunFiles.containedFile(historyURL.lastPathComponent, directory: directory)
            let data = try Data(contentsOf: file)
            guard let existing = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw LoomError("The saved checkpoint history cannot be read safely.")
            }
            history = existing; previousHistoryBytes = data.count
        }
        for archive in archives {
            let file = try TrainingRunFiles.containedFile(archive.lastPathComponent, directory: directory)
            guard let descriptor = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any],
                  let id = descriptor["checkpoint_id"] as? String,
                  try CheckpointArchive.filename(id) == archive.lastPathComponent else {
                throw LoomError("A checkpoint revision has an invalid identity; no checkpoints were removed.")
            }
            try validate(descriptor)
            if id == latestID {
                guard NSDictionary(dictionary: descriptor).isEqual(to: latest) else {
                    throw LoomError("The latest checkpoint and its saved revision disagree; no checkpoints were removed.")
                }
                continue
            }
            guard (descriptor["updates"] as? Int ?? 0) <= (latest["updates"] as? Int ?? 0) else {
                throw LoomError("A checkpoint is newer than the latest checkpoint alias; no checkpoints were removed.")
            }
            descriptors.append(file)
            // Keep compact display metadata so existing A/B progressions reopen
            // after their inference tensors have been removed.
            var metadata = descriptor
            for key in ["history", "prior_history", "resume_cursor"] { metadata.removeValue(forKey: key) }
            history[id] = metadata
            // Already removed files are allowed so an interrupted cleanup can retry.
            // Only conventional checkpoint tensor names are eligible for deletion.
            for key in ["weights_path", "optimizer_path", "best_weights_path", "ema_weights_path"] {
                guard let path = descriptor[key] as? String else { continue }
                guard isCheckpointTensor(path) else {
                    throw LoomError("A checkpoint references an unexpected tensor file; no checkpoints were removed.")
                }
                let candidate = directory.appendingPathComponent(path)
                if FileManager.default.fileExists(atPath: candidate.path) {
                    tensors.insert(try TrainingRunFiles.containedFile(path, directory: directory))
                } else if (try? candidate.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true {
                    throw LoomError("A checkpoint tensor was replaced by a link.")
                }
            }
        }
        var compactedLogURL: URL?
        var compactedLogData: Data?
        var compactedLogSavedBytes: Int64 = 0
        if compactLog {
            let logFile = try TrainingRunFiles.containedFile("training.log", directory: directory)
            let preservingSteps = (latest["updates"] as? Int).map { $0 + (latest["prior_updates"] as? Int ?? 0) }
            if let compacted = try TrainingLogCompactor.compactedData(for: logFile, preservingCompletedSteps: preservingSteps) {
                compactedLogURL = logFile
                compactedLogData = compacted.data
                compactedLogSavedBytes = compacted.savedBytes
            }
        }
        // Tensor files first: on interruption the descriptor still identifies any
        // remaining files, allowing a subsequent cleanup to finish the same work.
        let files = tensors.subtracting(protected).sorted { $0.path < $1.path } + descriptors
        let bytes = try files.reduce(Int64(0)) { $0 + Int64(try $1.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) }
        let historyData = descriptors.isEmpty ? nil : try JSONSerialization.data(withJSONObject: history, options: [.sortedKeys])
        let historyGrowth = (historyData?.count ?? previousHistoryBytes) - previousHistoryBytes
        return Plan(directory: directory, checkpointCount: descriptors.count, files: files,
            byteCount: max(0, bytes - Int64(historyGrowth)), historyData: historyData,
            compactedLogURL: compactedLogURL, compactedLogData: compactedLogData, compactedLogSavedBytes: compactedLogSavedBytes)
    }

    static func planUnapprovedModel(artifact: ModelArtifact, projectFolder: URL, projectID: String) throws -> Plan {
        try validateRoot(projectFolder)
        try validateRoot(projectFolder.appendingPathComponent("runs", isDirectory: true))
        let directory = try TrainingRunFiles.ownedRun(artifact.directory, projectFolder: projectFolder)
        guard artifact.kind == "map", let map = artifact.map, MapRole.targets.contains(map),
              let datasetID = artifact.datasetID else {
            throw LoomError("Only map-training models can be cleaned here; no models were removed.")
        }
        _ = try TrainingRunFiles.containedFile("artifact.json", directory: directory)
        let modelFile = try TrainingRunFiles.containedFile("model.json", directory: directory)
        guard let modelDescriptor = try JSONSerialization.jsonObject(with: Data(contentsOf: modelFile)) as? [String: Any],
              modelDescriptor["project_id"] as? String == projectID,
              modelDescriptor["kind"] as? String == "map",
              modelDescriptor["dataset_id"] as? String == datasetID,
              modelDescriptor["map"] as? String == map.rawValue else {
            throw LoomError("An unapproved model does not belong to this slot or project; no models were removed.")
        }
        _ = try validateOptionalMetadataFiles(
            ["checkpoint.json", "request.json", "run-version.json"],
            in: directory, projectID: projectID, datasetID: datasetID, map: map,
            subject: "An unapproved model"
        )
        let (fileCount, totalBytes) = try measureDirectoryFiles(directory, subject: "An unapproved model")
        return Plan(directory: directory, checkpointCount: 0, files: [], byteCount: totalBytes,
            runRemoval: .unapprovedModel, removedRunFileCount: max(1, fileCount))
    }

    static func planUnfinishedRun(checkpoint: TrainingCheckpoint, projectFolder: URL, projectID: String) throws -> Plan {
        try validateRoot(projectFolder)
        try validateRoot(projectFolder.appendingPathComponent("runs", isDirectory: true))
        let directory = try TrainingRunFiles.ownedRun(checkpoint.directory, projectFolder: projectFolder)
        guard !hasCompletedModelFiles(in: directory) else {
            throw LoomError("A checkpoint run contains a completed model; no checkpoints were removed.")
        }
        let verifiedCheckpointIdentity = try validateOptionalMetadataFiles(
            ["checkpoint.json", "request.json", "run-version.json"],
            in: directory, projectID: projectID, datasetID: checkpoint.datasetID, map: checkpoint.map,
            subject: "An unfinished checkpoint run"
        )
        if !verifiedCheckpointIdentity {
            let archives = try CheckpointArchive.descriptors(in: directory).filter { $0.lastPathComponent != "checkpoint.json" }
            guard let first = archives.first else {
                throw LoomError("An unfinished checkpoint run is missing its descriptor; no checkpoints were removed.")
            }
            let file = try TrainingRunFiles.containedFile(first.lastPathComponent, directory: directory)
            guard let descriptor = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any] else {
                throw LoomError("An unfinished checkpoint run's descriptor could not be read safely; no checkpoints were removed.")
            }
            try validateRunIdentity(descriptor, projectID: projectID, datasetID: checkpoint.datasetID, map: checkpoint.map,
                subject: "An unfinished checkpoint run")
        }
        let (fileCount, totalBytes) = try measureDirectoryFiles(directory, subject: "An unfinished checkpoint run")
        return Plan(directory: directory, checkpointCount: 0, files: [], byteCount: totalBytes,
            runRemoval: .unfinishedRun, removedRunFileCount: max(1, fileCount))
    }

    private static func validateOptionalMetadataFiles(_ names: [String], in directory: URL, projectID: String,
                                                      datasetID: String, map: MapRole, subject: String) throws -> Bool {
        var verifiedCheckpointIdentity = false
        for name in names {
            let candidate = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: candidate.path)
                    || ((try? candidate.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true) else {
                continue
            }
            let file = try TrainingRunFiles.containedFile(name, directory: directory)
            guard let descriptor = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any] else {
                throw LoomError("\(subject)'s metadata could not be read safely; nothing was removed.")
            }
            try validateRunIdentity(descriptor, projectID: projectID, datasetID: datasetID, map: map, subject: subject)
            if name == "checkpoint.json" { verifiedCheckpointIdentity = true }
        }
        return verifiedCheckpointIdentity
    }

    private static func measureDirectoryFiles(_ directory: URL, subject: String) throws -> (fileCount: Int, totalBytes: Int64) {
        guard let entries = FileManager.default.enumerator(at: directory,
            includingPropertiesForKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey], options: []) else {
            throw LoomError("\(subject) could not be inspected before removal.")
        }
        var fileCount = 0
        var totalBytes: Int64 = 0
        for case let entry as URL in entries {
            let values = try entry.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey])
            guard values.isSymbolicLink != true else {
                throw LoomError("\(subject) contains a link; nothing was removed.")
            }
            if values.isRegularFile == true {
                fileCount += 1
                totalBytes += Int64(values.fileSize ?? 0)
            }
        }
        return (fileCount, totalBytes)
    }

    private static func hasCompletedModelFiles(in directory: URL) -> Bool {
        for name in ["model.json", "artifact.json"] {
            let url = directory.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path)
                || ((try? url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true) {
                return true
            }
        }
        return false
    }

    private static func validateRunIdentity(_ descriptor: [String: Any], projectID: String,
                                            datasetID: String, map: MapRole, subject: String) throws {
        if let owner = descriptor["project_id"] as? String ?? descriptor["projectID"] as? String {
            guard owner == projectID else {
                throw LoomError("\(subject) belongs to another source project; nothing was removed.")
            }
        } else if descriptor["schema"] as? String == "loom-factory-checkpoint-v1" {
            throw LoomError("\(subject) is missing its project identity; nothing was removed.")
        }
        if let kind = descriptor["kind"] as? String, kind != "map" {
            throw LoomError("Only map-training runs can be cleaned here; nothing was removed.")
        }
        if let dataset = descriptor["dataset_id"] as? String ?? descriptor["datasetID"] as? String {
            guard dataset == datasetID else {
                throw LoomError("\(subject) dataset does not match; nothing was removed.")
            }
        }
        if let mapValue = descriptor["map"] as? String ?? descriptor["map_kind"] as? String {
            guard mapValue == map.rawValue else {
                throw LoomError("\(subject) map role does not match; nothing was removed.")
            }
        }
    }

    private static func validateIdentity(_ descriptor: [String: Any], artifact: ModelArtifact, projectID: String) throws {
        guard descriptor["schema"] as? String == "loom-factory-checkpoint-v1",
              descriptor["project_id"] as? String == projectID, descriptor["kind"] as? String == "map",
              descriptor["dataset_id"] as? String == artifact.datasetID,
              descriptor["map"] as? String == artifact.map?.rawValue,
              (descriptor["run_id"] as? String).map({ $0 == artifact.id }) ?? true else {
            throw LoomError("A checkpoint does not belong to this approved model; no checkpoints were removed.")
        }
    }

    private static func referencedFiles(_ descriptor: [String: Any], directory: URL) throws -> Set<URL> {
        guard descriptor["weights_path"] as? String != nil else { throw LoomError("The latest checkpoint has no saved weights.") }
        var result: Set<URL> = []
        for prefix in ["weights", "optimizer", "best_weights", "ema_weights"] {
            guard let path = descriptor[prefix + "_path"] as? String else {
                guard descriptor[prefix + "_sha256"] == nil else { throw LoomError("The latest checkpoint is missing a tensor path.") }
                continue
            }
            let file = try TrainingRunFiles.containedFile(path, directory: directory)
            guard let hash = descriptor[prefix + "_sha256"] as? String, hash == (try TrainingRunFiles.sha256(file)) else {
                throw LoomError("The latest checkpoint's \(prefix) checksum changed; no checkpoints were removed.")
            }
            result.insert(file)
        }
        return result
    }

    private static func isCheckpointTensor(_ path: String) -> Bool {
        guard !path.contains("/"), !path.contains("\\"), path.hasSuffix(".safetensors") else { return false }
        return ["checkpoint.safetensors", "optimizer.safetensors", "best.safetensors", "ema.safetensors"].contains(path)
            || ["checkpoint-", "optimizer-", "best-", "ema-"].contains { path.hasPrefix($0) }
    }

    static func summary(_ plans: [Plan]) -> CheckpointCleanupSummary {
        plans.reduce(into: CheckpointCleanupSummary()) { result, plan in
            switch plan.runRemoval {
            case .unfinishedRun:
                result.runCount += 1
                result.unfinishedRunCount += 1
                result.fileCount += plan.removedRunFileCount
                result.byteCount += plan.byteCount
                return
            case .unapprovedModel:
                result.runCount += 1
                result.unapprovedModelCount += 1
                result.fileCount += plan.removedRunFileCount
                result.byteCount += plan.byteCount
                return
            case .none:
                break
            }
            let logFileCount = plan.compactedLogData == nil ? 0 : 1
            if !plan.files.isEmpty || logFileCount > 0 { result.runCount += 1 }
            result.checkpointCount += plan.checkpointCount
            result.fileCount += plan.files.count + logFileCount
            result.byteCount += plan.byteCount + plan.compactedLogSavedBytes
        }
    }

    static func execute(_ plans: [Plan]) throws -> CheckpointCleanupSummary {
        // All runs have been validated before the first deletion. Recheck file
        // containment immediately before unlinking; never follow symlinks.
        var removed = 0
        do {
            for plan in plans {
                if plan.runRemoval != .none {
                    try validateRoot(plan.directory.deletingLastPathComponent().deletingLastPathComponent())
                    try validateRoot(plan.directory.deletingLastPathComponent())
                    try validateRoot(plan.directory)
                    if plan.runRemoval == .unfinishedRun {
                        guard !hasCompletedModelFiles(in: plan.directory) else {
                            throw LoomError("A completed model was found inside an unfinished checkpoint folder.")
                        }
                    }
                    guard let entries = FileManager.default.enumerator(at: plan.directory,
                        includingPropertiesForKeys: [.isSymbolicLinkKey], options: []) else {
                        throw LoomError("The training run could not be verified before removal.")
                    }
                    for case let entry as URL in entries {
                        guard try entry.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink != true else {
                            throw LoomError("A training run contains a link.")
                        }
                    }
                    try FileManager.default.removeItem(at: plan.directory)
                    removed += plan.removedRunFileCount
                    continue
                }
                if let history = plan.historyData {
                    try validateRoot(plan.directory.deletingLastPathComponent().deletingLastPathComponent())
                    try validateRoot(plan.directory.deletingLastPathComponent())
                    try validateRoot(plan.directory)
                    let file = plan.directory.appendingPathComponent("pruned-checkpoints.json")
                    if FileManager.default.fileExists(atPath: file.path) {
                        _ = try TrainingRunFiles.containedFile(file.lastPathComponent, directory: plan.directory)
                    }
                    try history.write(to: file, options: .atomic)
                }
                for file in plan.files {
                    try validateRoot(plan.directory.deletingLastPathComponent().deletingLastPathComponent())
                    try validateRoot(plan.directory.deletingLastPathComponent())
                    try validateRoot(plan.directory)
                    _ = try TrainingRunFiles.containedFile(file.lastPathComponent, directory: plan.directory)
                    try FileManager.default.removeItem(at: file)
                    removed += 1
                }
                if let logURL = plan.compactedLogURL, let logData = plan.compactedLogData {
                    try validateRoot(plan.directory.deletingLastPathComponent().deletingLastPathComponent())
                    try validateRoot(plan.directory.deletingLastPathComponent())
                    try validateRoot(plan.directory)
                    _ = try TrainingRunFiles.containedFile(logURL.lastPathComponent, directory: plan.directory)
                    try logData.write(to: logURL, options: .atomic)
                    removed += 1
                }
            }
        } catch {
            if removed > 0 {
                TrainingRunFiles.clearCache()
                ManagedArtifactFiles.clearCache()
            }
            throw LoomError("Checkpoint cleanup stopped after removing \(removed) files: \(error.localizedDescription). The retained checkpoint and exported model were preserved; run cleanup again to finish.")
        }
        TrainingRunFiles.clearCache()
        ManagedArtifactFiles.clearCache()
        return summary(plans)
    }
}

enum TrainingLogCompactor {
    /// Matches TrainingContinuationHistory.measuredProgress tail window (512 KB).
    static let retainedByteLimit: Int = 524_288
    /// High-water mark during active training runs before mid-run compaction.
    static let activeRunByteLimit: UInt64 = 4 * 1024 * 1024
    private static let headByteBudget: Int = 65_536
    private static let milestoneByteBudget: Int = 65_536
    private static let tailByteBudget: Int = 393_216

    static func compactedData(for file: URL, preservingCompletedSteps: Int? = nil) throws -> (data: Data, savedBytes: Int64)? {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        let fileSize = try handle.seekToEnd()
        guard fileSize > UInt64(retainedByteLimit) else { return nil }
        try handle.seek(toOffset: 0)
        let headRaw = try handle.read(upToCount: headByteBudget) ?? Data()
        let headSlice: Data
        if let lastNewline = headRaw.lastIndex(of: 10) {
            headSlice = Data(headRaw[...lastNewline])
        } else {
            headSlice = Data()
        }
        let windowOffset = max(UInt64(headSlice.count), fileSize > UInt64(retainedByteLimit) ? fileSize - UInt64(retainedByteLimit) : 0)
        try handle.seek(toOffset: windowOffset)
        var windowRaw = try handle.readToEnd() ?? Data()
        if windowOffset > UInt64(headSlice.count) {
            if let firstNewline = windowRaw.firstIndex(of: 10) {
                windowRaw = Data(windowRaw[windowRaw.index(after: firstNewline)...])
            } else {
                windowRaw = Data()
            }
        }
        let tailSlice: Data
        let earlierSlice: Data
        if windowRaw.count <= tailByteBudget {
            tailSlice = windowRaw
            earlierSlice = Data()
        } else {
            let cutIndex = windowRaw.count - tailByteBudget
            if let boundary = windowRaw[cutIndex...].firstIndex(of: 10) {
                let start = windowRaw.index(after: boundary)
                tailSlice = Data(windowRaw[start...])
                earlierSlice = Data(windowRaw[..<start])
            } else {
                tailSlice = Data(windowRaw[cutIndex...])
                earlierSlice = Data(windowRaw[..<cutIndex])
            }
        }
        var milestoneData = Data()
        if !earlierSlice.isEmpty {
            let stepNeedle = preservingCompletedSteps.map { Data("\"completedSteps\":\($0)".utf8) }
            let epochNeedle = Data("\"epoch_completed\"".utf8)
            let checkpointNeedle = Data("\"checkpoint".utf8)
            let warningNeedle = Data("\"warning\"".utf8)
            var lineStart = earlierSlice.startIndex
            while lineStart < earlierSlice.endIndex {
                let lineEnd = earlierSlice[lineStart...].firstIndex(of: 10) ?? earlierSlice.endIndex
                let nextIndex = lineEnd < earlierSlice.endIndex ? earlierSlice.index(after: lineEnd) : earlierSlice.endIndex
                let line = earlierSlice[lineStart..<nextIndex]
                let keep = (stepNeedle.map { line.range(of: $0) != nil } ?? false)
                    || line.range(of: epochNeedle) != nil
                    || line.range(of: checkpointNeedle) != nil
                    || line.range(of: warningNeedle) != nil
                if keep, milestoneData.count + line.count <= milestoneByteBudget {
                    milestoneData.append(contentsOf: line)
                }
                lineStart = nextIndex
            }
        }
        var result = Data()
        result.reserveCapacity(headSlice.count + milestoneData.count + tailSlice.count)
        result.append(contentsOf: headSlice)
        result.append(contentsOf: milestoneData)
        result.append(contentsOf: tailSlice)
        let saved = Int64(fileSize) - Int64(result.count)
        guard saved > 0, result.count <= retainedByteLimit else { return nil }
        return (result, saved)
    }

    @discardableResult
    static func compactInPlace(_ handle: FileHandle, at file: URL, preservingCompletedSteps: Int? = nil) -> UInt64 {
        guard let compacted = try? compactedData(for: file, preservingCompletedSteps: preservingCompletedSteps) else {
            return (try? handle.seekToEnd()) ?? 0
        }
        do {
            try handle.seek(toOffset: 0)
            try handle.write(contentsOf: compacted.data)
            try handle.truncate(atOffset: UInt64(compacted.data.count))
            _ = try handle.seekToEnd()
            return UInt64(compacted.data.count)
        } catch {
            return (try? handle.seekToEnd()) ?? 0
        }
    }
}
