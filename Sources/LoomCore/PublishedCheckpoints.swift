import CryptoKit
import Foundation
import LoomNative

public struct PublishedCheckpointReview: Sendable, Identifiable, Equatable {
    public let id: String
    public let name: String
    public let repository: String
    public let revision: String
    public let summary: CheckpointCleanupSummary
    fileprivate let files: [String]
}

/// Verify a pinned release against both its manifest and the Hub's blob inventory.
/// Remote names never determine which local checkpoint files can be removed.
struct PublishedRegistry: Sendable {
    struct Info: Decodable, Sendable {
        struct Blob: Decodable, Sendable {
            struct LFS: Decodable, Sendable { let sha256: String }
            let rfilename: String
            let size: Int64
            let blobId: String
            let lfs: LFS?
        }
        let sha: String
        let siblings: [Blob]
    }
    struct Manifest: Decodable, Sendable {
        struct Entry: Decodable, Sendable {
            struct File: Decodable, Sendable {
                let path, sha256: String
                let size: Int64
            }
            let datasetID, runID, architecture, pathPrefix: String
            let files: [File]
        }
        let projectID, schema, repository: String
        let diffuse: [Entry]
    }
    let info: Info
    let manifest: Manifest

    func verify(_ run: DiffuseGeneratorRun, directory: URL) throws {
        let entries = manifest.diffuse.filter { $0.runID == run.id }
        guard manifest.projectID == run.projectID, entries.count == 1, let entry = entries.first,
              entry.datasetID == run.datasetID, entry.architecture == run.architecture,
              entry.pathPrefix.hasPrefix("diffuse/"), entry.pathPrefix.hasSuffix("/" + run.id) else {
            throw LoomError("The published generator does not match this run.")
        }
        var expected = ["generator.mlmodel": run.coreMLSHA256, "weights.safetensors": run.weightsSHA256]
        if let base = run.baseCoreMLSHA256, let weights = run.baseWeightsSHA256 {
            expected["base.mlmodel"] = base
            expected["base-weights.safetensors"] = weights
        }
        let required = Set(expected.keys).union(["generator.json"])
        let allowed = required.union(["settings.json", "run-version.json"])
        var verified = Set<String>()
        for file in entry.files {
            try Task.checkCancellation()
            guard let last = file.path.split(separator: "/").last, allowed.contains(String(last)),
                  file.path == entry.pathPrefix + "/" + last, verified.insert(String(last)).inserted,
                  let blob = info.siblings.first(where: { $0.rfilename == file.path }),
                  blob.size == file.size, file.size > 0 else {
                throw LoomError("The published generator has an unexpected or missing file.")
            }
            let url = try TrainingRunFiles.containedFile(String(last), directory: directory)
            guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
                  size == file.size, (expected[String(last)] ?? file.sha256) == file.sha256,
                  try NativeFileHash.sha256(url, checkCancellation: { try Task.checkCancellation() }) == file.sha256 else {
                throw LoomError("The local \(last) differs from the published export.")
            }
            if let lfs = blob.lfs {
                guard lfs.sha256 == file.sha256 else { throw LoomError("The Hub checksum changed for \(last).") }
            } else {
                // Git stores small JSON files directly. Compare Git's object ID as
                // well as the manifest's SHA-256, without downloading model weights.
                guard size <= 8_388_608 else { throw LoomError("Cannot verify the Hub checksum for \(last).") }
                var bytes = Data("blob \(size)\0".utf8)
                bytes.append(try Data(contentsOf: url))
                let id = Insecure.SHA1.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
                guard id == blob.blobId else { throw LoomError("The Hub file changed for \(last).") }
            }
        }
        guard required.isSubset(of: verified) else { throw LoomError("The release is missing generator files.") }
    }
}

extension LoomProject {
    /// Runs only after a confirmed model commit. Failures here must never
    /// turn an already successful upload into a failed publish or a retry.
    func cleanupAfterPush(enabled: Bool, submitted: [DiffusePackageSelection], repository: String, revision: String,
                          progress: @Sendable (TrainingEvent) -> Void,
                          fetch: @Sendable (String) async throws -> PublishedRegistry = NativeHubPublisher.publishedRegistry) async -> String? {
        guard enabled, !submitted.isEmpty else { return nil }
        var removed = CheckpointCleanupSummary()
        var skipped = [String]()
        do {
            try Task.checkCancellation()
            progress(.init(type: "publish", message: "Verifying the uploaded diffuse models before cleanup…"))
            let registry = try await fetch(repository)
            guard registry.info.sha == revision, registry.manifest.repository == repository,
                  registry.manifest.schema == "texture-loom-hf-manifest-v1",
                  registry.manifest.projectID == document.id else {
                throw LoomError("The Hub release does not match this push.")
            }
            try Task.checkCancellation()
            try CheckpointCleanup.validateRoot(projectFolder)
            let lease = try TrainingQueueLease.requireExclusive(projectFolder: projectFolder)
            defer { withExtendedLifetime(lease) {} }
            // Re-read local selections under the lease. No suspension between
            // checking a run's recovery state and removing its older revisions.
            let selected = Set(try selectedDiffuseModels())
            for choice in submitted {
                try Task.checkCancellation()
                let name = choice.name.isEmpty ? choice.runID : choice.name
                do {
                    guard selected.contains(choice) else { throw LoomError("The package selection changed.") }
                    guard let plan = try verifiedPlan(choice, registry: registry) else { continue }
                    try Task.checkCancellation()
                    let summary = try CheckpointCleanup.execute([plan])
                    removed.runCount += summary.runCount
                    removed.checkpointCount += summary.checkpointCount
                    removed.fileCount += summary.fileCount
                    removed.byteCount += summary.byteCount
                    progress(.init(type: "publish", message: "\(name) · \(summary.message)"))
                } catch {
                    try Task.checkCancellation()
                    skipped.append(name)
                    progress(.init(type: "warning", message: "Skipped \(name). \(error.localizedDescription)"))
                }
            }
        } catch {
            let reason = Task.isCancelled ? "Cleanup cancelled." : error.localizedDescription
            let completed = removed.runCount > 0 ? " \(removed.message)" : ""
            return "Published. \(reason)\(completed) Use Review Published Checkpoints to retry."
        }
        let summary = removed.runCount > 0 ? " \(removed.message)" : (skipped.isEmpty ? " No older checkpoints to remove." : "")
        let warning = skipped.isEmpty ? "" : " Skipped \(skipped.joined(separator: ", ")). See Run details."
        return "Published.\(summary)\(warning)"
    }

    private func verifiedPlan(_ choice: DiffusePackageSelection, registry: PublishedRegistry) throws -> CheckpointCleanup.Plan? {
        guard activeTraining == nil, !modelTestActive, activeProcess?.isRunning != true else {
            throw LoomError("Finish training and testing before cleaning checkpoints.")
        }
        let directory = try ExperimentalRunFiles.runDirectory(choice.runID, projectFolder: projectFolder,
            subdirectory: ExperimentalRunFiles.diffuseSubdirectory)
        let run = try DiffuseGeneratorRun.load(from: directory, projectID: document.id)
        guard run.id == choice.runID, run.projectID == document.id, run.datasetID == choice.datasetID else {
            throw LoomError("The selected generator has a different identity.")
        }
        let plan = try CheckpointCleanup.diffusePlan(run: run, directory: directory)
        guard plan.checkpointCount > 0 else { return nil }
        try registry.verify(run, directory: directory)
        return plan
    }

    public func reviewPublishedCheckpoints(repository: String,
        progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> [PublishedCheckpointReview] {
        let registry = try await NativeHubPublisher.publishedRegistry(repository: repository)
        return try publishedPlans(registry, progress: progress).map(\.0)
    }

    public func cleanupPublishedCheckpoints(_ review: PublishedCheckpointReview) async throws -> CheckpointCleanupSummary {
        let registry = try await NativeHubPublisher.publishedRegistry(repository: review.repository)
        try CheckpointCleanup.validateRoot(projectFolder)
        let lease = try TrainingQueueLease.requireExclusive(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let plans = try publishedPlans(registry, only: review.id, progress: { _ in })
        guard plans.count == 1, let (current, plan) = plans.first, current == review else {
            throw LoomError("The release or local checkpoints changed. Review disk usage again.")
        }
        try Task.checkCancellation()
        return try CheckpointCleanup.execute([plan])
    }

    private func publishedPlans(_ registry: PublishedRegistry, only id: String? = nil,
        progress: @Sendable (TrainingEvent) -> Void) throws -> [(PublishedCheckpointReview, CheckpointCleanup.Plan)] {
        guard !operationActive, activeTraining == nil, activeProcess?.isRunning != true else {
            throw LoomError("Finish or save and stop training before reviewing checkpoints.")
        }
        try CheckpointCleanup.validateRoot(projectFolder)
        guard registry.manifest.projectID == document.id else { throw LoomError("This release belongs to another source project.") }
        var result: [(PublishedCheckpointReview, CheckpointCleanup.Plan)] = []
        for choice in try selectedDiffuseModels() where id == nil || id == choice.runID {
            try Task.checkCancellation()
            guard registry.manifest.diffuse.contains(where: { $0.runID == choice.runID }) else { continue }
            let name = choice.name.isEmpty ? choice.runID : choice.name
            do {
                guard let plan = try verifiedPlan(choice, registry: registry) else { continue }
                let review = PublishedCheckpointReview(id: choice.runID, name: name,
                    repository: registry.manifest.repository, revision: registry.info.sha,
                    summary: CheckpointCleanup.summary([plan]), files: plan.files.map(\.lastPathComponent).sorted())
                result.append((review, plan))
            } catch {
                try Task.checkCancellation()
                if id != nil { throw error }
                progress(.init(type: "publish", message: "Skipped \(name). \(error.localizedDescription)"))
            }
        }
        return result
    }
}
