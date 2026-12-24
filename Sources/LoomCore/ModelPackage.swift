import CryptoKit
import Foundation
import LoomNative

extension LoomProject {
    public func exportPackage(name: String, version: String) async throws -> URL {
        guard !operationActive else { throw LoomError("Finish or stop the current project operation before exporting.") }
        operationActive = true
        defer { operationActive = false }
        let current = try snapshot()
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !version.isEmpty else {
            throw LoomError("Give Texture Loom a model name and version before exporting.")
        }
        guard let classifier = try selectedClassifierArtifact(artifacts: current.artifacts) else {
            throw LoomError("Train or choose a model in Classifier before exporting Texture Loom.")
        }
        let descriptor = try readDescriptor(classifier, projectID: document.id)
        guard let labels = descriptor["labels"] as? [[String: String]], !labels.isEmpty else {
            throw LoomError("The classifier has no dataset labels.")
        }
        let labelIDs = labels.compactMap { $0["id"] }
        let sourceLabels = labels.compactMap { $0["sourceLabel"] ?? $0["id"] }
        guard labelIDs.count == labels.count, Set(labelIDs).count == labels.count,
              sourceLabels.count == labels.count, Set(sourceLabels).count == labels.count,
              labels.allSatisfy({ label in
                  guard let id = label["id"], let name = label["name"], let sourceLabel = label["sourceLabel"] ?? label["id"] else { return false }
                  return ImageMetadataStore.categoryID(name) == id && !sourceLabel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
              }) else { throw LoomError("The classifier has an inconsistent or duplicate dataset label catalog. Train or choose another classifier.") }
        let currentDatasetIDs = Set(current.datasets.map(\.id))
        guard Set(labelIDs) == currentDatasetIDs else {
            throw LoomError("The classifier does not match every dataset currently tagged in this source folder. Train or choose a classifier for the current datasets.")
        }
        if ClassifierNetwork(rawValue: classifier.architecture) != nil {
            _ = try ManagedArtifactFiles.fingerprint(classifier, projectFolder: projectFolder,
                                                      projectID: document.id, datasets: current.datasets)
        }
        let exports = projectFolder.appendingPathComponent("exports", isDirectory: true)
        let exportID = UUID().uuidString.lowercased()
        let stage = exports.appendingPathComponent(exportID, isDirectory: true)
        let archive = exports.appendingPathComponent("texture-loom-\(safeComponent(version))-\(exportID.prefix(8)).textureloom")
        try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
        do {
            var classifierRecord = try stageArtifact(classifier, destination: stage, prefix: "classifier", projectID: document.id)
            guard let packagedPath = classifierRecord["path"] as? String else {
                throw LoomError("The classifier is missing its native export.")
            }
            let native = try await nativeClassifierInterface(at: stage.appendingPathComponent(packagedPath))
            guard Set(native.labels) == Set(sourceLabels),
                  native.inputName == (descriptor["input_name"] as? String),
                  native.outputName == (descriptor["output_name"] as? String) else {
                throw LoomError("The classifier's native labels or interface changed. Choose another version before exporting Texture Loom.")
            }
            classifierRecord["labels"] = labels
            classifierRecord["inputWidth"] = native.width
            classifierRecord["inputHeight"] = native.height
            classifierRecord["inputColorSpace"] = "RGB"
            classifierRecord["inputType"] = native.tensorInput ? "multiArray" : "image"
            if native.tensorInput { classifierRecord["inputShape"] = [1, 3, native.height, native.width] }
            var categories: [[String: Any]] = []
            var includesDiffuseModels = false
            for label in labels {
                guard let id = label["id"], let categoryName = label["name"] else { throw LoomError("The classifier label format could not be read.") }
                var models: [[String: Any]] = []
                for map in MapRole.targets {
                    guard let artifact = try selectedModelArtifact(datasetID: id, map: map, artifacts: current.artifacts) else { continue }
                    try TrainingRunFiles.validateArtifact(artifact, projectFolder: projectFolder, projectID: document.id)
                    var model = try stageArtifact(artifact, destination: stage, prefix: "models/\(id)/\(map.rawValue)", projectID: document.id)
                    model["map"] = map.rawValue
                    models.append(model)
                }
                guard !models.isEmpty else { throw LoomError("Train at least one map model for \(categoryName) before exporting the classifier's datasets.") }
                var categoryRecord: [String: Any] = ["id": id, "name": categoryName, "version": version, "models": models]
                let selectedDiffuse = current.diffusePackageSelections.filter { $0.datasetID == id }
                if !selectedDiffuse.isEmpty {
                    let diffuseVersions = try diffuseGeneratorVersions(datasetID: id)
                    var diffuseRecords: [[String: Any]] = []
                    for choice in selectedDiffuse {
                        let cleanName = choice.name.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !cleanName.isEmpty else {
                            throw LoomError("Give every selected diffuse model for \(categoryName) a name in Models before exporting.")
                        }
                        guard let versionEntry = diffuseVersions.first(where: { $0.id == choice.runID }),
                              let run = versionEntry.run else {
                            throw LoomError("A selected diffuse model (\(cleanName)) for \(categoryName) is missing or incomplete. Review it in Models before exporting.")
                        }
                        let record = try stageDiffuseGenerator(
                            run: run, directory: versionEntry.directory, choice: choice,
                            cleanName: cleanName, destination: stage,
                            prefix: "diffuse-models/\(id)/\(run.id)",
                            projectFolder: projectFolder
                        )
                        diffuseRecords.append(record)
                    }
                    categoryRecord["diffuseModels"] = diffuseRecords
                    includesDiffuseModels = true
                }
                categories.append(categoryRecord)
            }
            if categories.contains(where: { category in
                (category["models"] as? [[String: Any]])?.contains {
                    TrainingRunFiles.isCompactIdentifier($0["architecture"] as? String)
                } == true
            }) {
                let licenses = stage.appendingPathComponent("licenses", isDirectory: true)
                try FileManager.default.createDirectory(at: licenses, withIntermediateDirectories: true)
                try NativeLicenses.nafNet.write(to: licenses.appendingPathComponent("NAFNet_LICENSE"), atomically: true, encoding: .utf8)
            }
            let files = try packageFiles(stage)
            let schema = includesDiffuseModels ? "texture-loom.package.v2" : "texture-loom.package.v1"
            let officialRepo = document.settings.huggingFaceRepository.trimmingCharacters(in: .whitespacesAndNewlines)
            let manifest: [String: Any] = ["schema": schema, "id": document.id,
                "name": name, "version": version,
                "officialRepository": officialRepo.isEmpty ? NativeHubPublisher.officialRepository : officialRepo,
                "classifier": classifierRecord, "categories": categories,
                "files": files, "createdAt": ISO8601DateFormatter().string(from: .now),
                "input": ["name": "rgb", "layout": "NCHW", "color": "sRGB", "range": [0, 1]],
                "normalConvention": "OpenGL"]
            try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
                .write(to: stage.appendingPathComponent("manifest.json"), options: .atomic)
            let diffuseNote = includesDiffuseModels ? "\nSelected category diffuse generator models are included with their display names, descriptions, and default generation parameters (seed -1, steps, size)." : ""
            let card = """
            ---
            library_name: coreml
            tags:
            - texture-loom
            - material-maps
            ---

            # \(name)

            Texture Loom \(version), exported by Loom Factory. The classifier routes images to the matching dataset models.
            CoreML models are used by Texture Studio. Safetensors weights and architecture descriptors are included for compatible Loom Workshop LoRA training.\(diffuseNote)

            Build integration: supply this .textureloom package to Texture Studio's build. The installed application's base model is immutable.
            Training completion alone does not qualify prediction quality. Review the models on unseen materials before deployment.
            """
            try card.write(to: stage.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
            try await execute(executable: URL(fileURLWithPath: "/usr/bin/ditto"), arguments: ["-c", "-k", stage.path, archive.path],
                              environment: [:], log: exports.appendingPathComponent(exportID + "-export.log"), progress: { _ in })
            try FileManager.default.removeItem(at: stage)
            return archive
        } catch {
            try? FileManager.default.removeItem(at: stage)
            try? FileManager.default.removeItem(at: archive)
            throw error
        }
    }

    public func publishPackage(package: URL, repository: String,
                               progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> URL {
        guard !operationActive else { throw LoomError("Finish or stop the current project operation before publishing.") }
        operationActive = true
        defer { operationActive = false }
        let components = repository.split(separator: "/")
        guard components.count == 2, components.allSatisfy({ !$0.isEmpty && $0.allSatisfy({ $0.isLetter || $0.isNumber || "._-".contains($0) }) }) else {
            throw LoomError("Use a Hugging Face repository name such as your-account/Texture-Loom.")
        }
        let resolved = package.resolvingSymlinksInPath().standardizedFileURL
        guard resolved.path.hasPrefix(projectFolder.appendingPathComponent("exports").path + "/"),
              FileManager.default.fileExists(atPath: resolved.path), resolved.pathExtension == "textureloom" else {
            throw LoomError("Export a Texture Loom package from this source project before publishing.")
        }
        progress(.init(type: "publish", message: "Publishing Texture Loom to \(repository)…"))
        return try await NativeHubPublisher.publish(package: resolved, repository: repository, progress: progress)
    }

    /// Publishes approved classifier, map, and diffuse models individually with
    /// model cards and a `manifest.json` index so clients can fetch only what they need.
    public func publishApprovedModels(repository: String = NativeHubPublisher.officialRepository,
                                      progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> URL {
        try await publishApprovedModels(repository: repository, cleanup: document.settings.automaticallyCleanPublishedCheckpoints,
                                        progress: progress).url
    }

    public func publishApprovedModels(repository: String, cleanup: Bool,
                                      progress: @escaping @Sendable (TrainingEvent) -> Void) async throws
        -> (url: URL, cleanupMessage: String?) {
        guard !operationActive else { throw LoomError("Finish or stop the current project operation before publishing.") }
        operationActive = true
        defer { operationActive = false }
        let repo = repository.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetRepo = repo.isEmpty ? NativeHubPublisher.officialRepository : repo
        let current = try snapshot()
        let nowISO = ISO8601DateFormatter().string(from: .now)
        func slug(_ text: String) -> String {
            let lowered = text.lowercased().map { ($0.isASCII && ($0.isLetter || $0.isNumber)) ? $0 : "-" }
            return String(lowered).split(separator: "-", omittingEmptySubsequences: true).joined(separator: "-")
        }
        var fileEntries: [(path: String, file: URL)] = []
        var byteEntries: [(path: String, data: Data)] = []

        var descriptors: [String: HubModelCards.Record] = [:]
        func recordDescriptor(_ file: URL, id: String) throws {
            let data = try Data(contentsOf: file)
            guard let object = try JSONSerialization.jsonObject(with: data) as? HubModelCards.Record else {
                throw LoomError("The selected export has an invalid model description.")
            }
            descriptors[id] = object
        }
        func addFiles(directory: URL, prefix: String, required: [String], optional: [String],
                      checksums: [String: String] = [:]) throws -> [[String: Any]] {
            var files: [[String: Any]] = []
            for name in required + optional {
                try Task.checkCancellation()
                let candidate = directory.appendingPathComponent(name)
                if !required.contains(name), !FileManager.default.fileExists(atPath: candidate.path) { continue }
                let file = try TrainingRunFiles.containedFile(name, directory: directory)
                let path = "\(prefix)/\(name)"
                let hash = try NativeFileHash.sha256(file, checkCancellation: { try Task.checkCancellation() })
                guard let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize,
                      (checksums[name] ?? hash) == hash else {
                    throw LoomError("The export \(path) changed. Check the selected version before publishing.")
                }
                fileEntries.append((path, file))
                files.append(["path": path, "size": size, "sha256": hash])
            }
            return files
        }
        let management = try loadModelManagement()
        var classifierEntry: [String: Any]?
        if let classifier = try selectedClassifierArtifact(artifacts: current.artifacts),
           management.classifierRunID == classifier.id || modelApprovalState(for: classifier, management: management).approved {
            let prefix = "classifier/\(classifier.id)"
            _ = try ManagedArtifactFiles.fingerprint(classifier, projectFolder: projectFolder, projectID: document.id)
            let files = try addFiles(directory: classifier.directory, prefix: prefix,
                required: ["model.mlmodel", "model.json"], optional: ["weights.safetensors", "metrics.csv"])
            if !files.isEmpty {
                try recordDescriptor(classifier.directory.appendingPathComponent("model.json"), id: classifier.id)
                classifierEntry = ["runID": classifier.id, "architecture": classifier.architecture, "pathPrefix": prefix, "files": files]
            }
        }

        var mapEntries: [[String: Any]] = []
        for dataset in current.datasets.sorted(by: { $0.name < $1.name }) {
            let dsSlug = slug(dataset.name)
            for map in MapRole.targets {
                guard let artifact = try selectedModelArtifact(datasetID: dataset.id, map: map, artifacts: current.artifacts) else { continue }
                guard modelApprovalState(for: artifact, management: management).approved else { continue }
                let prefix = "maps/\(dsSlug)/\(map.rawValue)/\(artifact.id)"
                let files = try addFiles(directory: artifact.directory, prefix: prefix,
                    required: ["model.mlmodel", "model.safetensors", "model.json"], optional: ["artifact.json", "run-version.json"])
                try recordDescriptor(artifact.directory.appendingPathComponent("model.json"), id: artifact.id)
                mapEntries.append([
                    "datasetID": dataset.id, "datasetName": dataset.name, "datasetSlug": dsSlug,
                    "product": map.rawValue, "runID": artifact.id, "architecture": artifact.architecture,
                    "pathPrefix": prefix, "files": files
                ])
            }
        }

        var diffuseEntries: [[String: Any]] = []
        var submitted: [DiffusePackageSelection] = []
        let versions = try diffuseGeneratorVersions()
        for choice in current.diffusePackageSelections {
            guard let version = versions.first(where: { $0.id == choice.runID && $0.datasetID == choice.datasetID }),
                  let run = version.run else { continue }
            let catName = current.datasets.first(where: { $0.id == choice.datasetID })?.name ?? choice.datasetID
            let catSlug = slug(catName)
            let nameSlug = slug(choice.name.isEmpty ? run.id : choice.name)
            let prefix = "diffuse/\(catSlug)/\(nameSlug)/\(run.id)"
            var required = ["generator.mlmodel", "weights.safetensors", "generator.json"]
            var hashes = ["generator.mlmodel": run.coreMLSHA256, "weights.safetensors": run.weightsSHA256]
            if run.resolvedArchitectureMode == .cascaded {
                required += ["base.mlmodel", "base-weights.safetensors"]
                hashes["base.mlmodel"] = run.baseCoreMLSHA256
                hashes["base-weights.safetensors"] = run.baseWeightsSHA256
            }
            let files = try addFiles(directory: version.directory, prefix: prefix, required: required,
                optional: ["settings.json", "run-version.json"], checksums: hashes)
            let displayName = choice.name.isEmpty ? run.id : choice.name
            try recordDescriptor(version.directory.appendingPathComponent("generator.json"), id: run.id)
            submitted.append(choice)
            diffuseEntries.append([
                "name": displayName, "description": choice.description, "datasetID": choice.datasetID,
                "category": catName, "runID": run.id, "architecture": run.architecture,
                "defaultSize": choice.defaultSize, "defaultSteps": choice.defaultSteps,
                "pathPrefix": prefix, "files": files
            ])
        }

        guard classifierEntry != nil || !mapEntries.isEmpty || !diffuseEntries.isEmpty else {
            throw LoomError("No approved or selected models are available locally to publish.")
        }

        var manifest: [String: Any] = [
            "schema": "texture-loom-hf-manifest-v1",
            "repository": targetRepo,
            "generatedAt": nowISO,
            "projectID": document.id,
            "maps": mapEntries,
            "diffuse": diffuseEntries
        ]
        if let classifierEntry { manifest["classifier"] = classifierEntry }
        let manifestData = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        byteEntries.append((path: "manifest.json", data: manifestData))

        let cards = HubModelCards.render(manifest: manifest, descriptors: descriptors)
        for path in cards.keys.sorted() { byteEntries.append((path, Data(cards[path]!.utf8))) }
        guard let example = Bundle.main.url(forResource: "HubExample.swift", withExtension: "txt") ??
            Bundle.module.url(forResource: "HubExample.swift", withExtension: "txt") else {
            throw LoomError("The Hub usage example is missing from Loom Factory.")
        }
        byteEntries.append(("examples/loom.swift", try Data(contentsOf: example)))
        progress(.init(type: "publish", message: "Publishing \(mapEntries.count) map model(s) and \(diffuseEntries.count) diffuse model(s) to \(targetRepo)…"))
        let commit = try await NativeHubPublisher.commitFiles(fileEntries: fileEntries, byteEntries: byteEntries,
            repository: targetRepo, commitSummary: "Publish approved Texture Loom models",
            commitDescription: "Incremental approved model files, manifest, and model cards exported by Loom Factory.") { event in
                if event.type != "completed" { progress(event) }
            }
        let message = await cleanupAfterPush(enabled: cleanup, submitted: submitted, repository: targetRepo,
            revision: commit.revision, progress: progress)
        progress(.init(type: "completed", message: message ?? "Texture Loom published", progress: 1))
        return (commit.url, message)
    }
}

private func readDescriptor(_ artifact: ModelArtifact, projectID: String) throws -> [String: Any] {
    guard let result = try JSONSerialization.jsonObject(with: Data(contentsOf: artifact.directory.appendingPathComponent("model.json"))) as? [String: Any],
          result["status"] as? String == "completed" else { throw LoomError("The trained model export is incomplete. Its run remains in the source project.") }
    guard result["project_id"] as? String == projectID else {
        throw LoomError("The model belongs to a different source project. Import or train its model in this source folder before exporting.")
    }
    return result
}
private func stageArtifact(_ artifact: ModelArtifact, destination: URL, prefix: String, projectID: String) throws -> [String: Any] {
    let descriptor = try readDescriptor(artifact, projectID: projectID)
    guard let nativePath = artifact.coreMLPath else { throw LoomError("The model is missing its native export.") }
    if artifact.kind != "classifier", artifact.weightsPath == nil { throw LoomError("The map model is missing its trainable weights.") }
    let artifactPaths = [nativePath] + (artifact.weightsPath.map { [$0] } ?? [])
    for path in artifactPaths {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else { throw LoomError("The model export references a file outside its run.") }
    }
    let folder = destination.appendingPathComponent(prefix, isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    for path in artifactPaths + ["model.json"] {
        let source = artifact.directory.appendingPathComponent(path)
        guard FileManager.default.fileExists(atPath: source.path) else { throw LoomError("A model file was removed from this project's run: \(source.lastPathComponent).") }
        guard source.resolvingSymlinksInPath().path.hasPrefix(artifact.directory.resolvingSymlinksInPath().path + "/") else {
            throw LoomError("The model export references a file outside its run.")
        }
        try FileManager.default.copyItem(at: source, to: folder.appendingPathComponent(source.lastPathComponent))
    }
    guard let inputName = descriptor["input_name"] as? String, !inputName.isEmpty,
          let outputName = descriptor["output_name"] as? String, !outputName.isEmpty else {
        throw LoomError("The model descriptor is missing its native input or output name.")
    }
    var record: [String: Any] = ["format": "coreml", "path": prefix + "/" + URL(fileURLWithPath: nativePath).lastPathComponent,
        "architecture": artifact.architecture, "inputName": inputName,
        "outputName": outputName]
    if let width = descriptor["input_width"] as? Int, let height = descriptor["input_height"] as? Int {
        record["inputWidth"] = width; record["inputHeight"] = height
        record["inputColorSpace"] = descriptor["input_color_space"] as? String ?? "RGB"
    }
    if let type = descriptor["input_type"] as? String { record["inputType"] = type }
    if let shape = descriptor["input_shape"] as? [Int] { record["inputShape"] = shape }
    if let weightsPath = artifact.weightsPath {
        record["weightsPath"] = prefix + "/" + URL(fileURLWithPath: weightsPath).lastPathComponent
        record["sha256"] = try fileSHA(artifact.directory.appendingPathComponent(weightsPath))
    }
    return record
}
private func stageDiffuseGenerator(run: DiffuseGeneratorRun, directory: URL, choice: DiffusePackageSelection,
                                   cleanName: String, destination: URL, prefix: String,
                                   projectFolder: URL) throws -> [String: Any] {
    let owned = try ExperimentalRunFiles.ownedRun(
        directory, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
    )
    let weightsSource = owned.appendingPathComponent("weights.safetensors")
    let coreMLSource = owned.appendingPathComponent("generator.mlmodel")
    let descriptorSource = owned.appendingPathComponent("generator.json")
    for source in [weightsSource, coreMLSource, descriptorSource] {
        try ManagedArtifactFiles.regularUnlinked(source)
    }
    guard try fileSHA(weightsSource) == run.weightsSHA256 else {
        throw LoomError("The diffuse model weights changed for \(cleanName).")
    }
    guard try fileSHA(coreMLSource) == run.coreMLSHA256 else {
        throw LoomError("The diffuse model Core ML export changed for \(cleanName).")
    }
    let isCascaded = run.resolvedArchitectureMode == .cascaded
    var filesToCopy = ["generator.json", "generator.mlmodel", "weights.safetensors"]
    let baseContract: (weightsSHA: String, coreMLSHA: String, architecture: String, product: String)?
    if isCascaded {
        guard let baseWeightsSHA = run.baseWeightsSHA256,
              let baseCoreMLSHA = run.baseCoreMLSHA256,
              let baseArchitecture = run.baseArchitecture,
              let baseProduct = run.baseProduct else {
            throw LoomError("The cascaded diffuse model \(cleanName) is missing its Stage 1 base model contract.")
        }
        let baseWeightsSource = owned.appendingPathComponent("base-weights.safetensors")
        let baseCoreMLSource = owned.appendingPathComponent("base.mlmodel")
        try ManagedArtifactFiles.regularUnlinked(baseWeightsSource)
        try ManagedArtifactFiles.regularUnlinked(baseCoreMLSource)
        guard try fileSHA(baseWeightsSource) == baseWeightsSHA else {
            throw LoomError("The Stage 1 base weights changed for \(cleanName).")
        }
        guard try fileSHA(baseCoreMLSource) == baseCoreMLSHA else {
            throw LoomError("The Stage 1 base Core ML export changed for \(cleanName).")
        }
        filesToCopy.append(contentsOf: ["base.mlmodel", "base-weights.safetensors"])
        baseContract = (baseWeightsSHA, baseCoreMLSHA, baseArchitecture, baseProduct)
    } else {
        baseContract = nil
    }
    let folder = destination.appendingPathComponent(prefix, isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    for name in filesToCopy {
        let source = owned.appendingPathComponent(name)
        try FileManager.default.copyItem(at: source, to: folder.appendingPathComponent(name))
    }
    let settings = run.normalizedSettings
    var record: [String: Any] = [
        "id": run.id,
        "name": cleanName,
        "description": choice.description.trimmingCharacters(in: .whitespacesAndNewlines),
        "format": "coreml",
        "path": "\(prefix)/generator.mlmodel",
        "weightsPath": "\(prefix)/weights.safetensors",
        "sha256": run.weightsSHA256,
        "coremlSha256": run.coreMLSHA256,
        "architecture": run.architecture,
        "product": run.product,
        "sampler": run.sampler,
        "architectureMode": run.resolvedArchitectureMode.rawValue,
        "targetMode": run.resolvedTargetMode.rawValue,
        "defaultSeed": choice.defaultSeed,
        "defaultSteps": choice.defaultSteps,
        "defaultSize": choice.defaultSize,
        "width": settings.width,
        "blocks": settings.blocks
    ]
    if let baseContract {
        record["refinerWidth"] = settings.refinerWidth
        record["basePath"] = "\(prefix)/base.mlmodel"
        record["baseWeightsPath"] = "\(prefix)/base-weights.safetensors"
        record["baseSha256"] = baseContract.weightsSHA
        record["baseCoremlSha256"] = baseContract.coreMLSHA
        record["baseArchitecture"] = baseContract.architecture
        record["baseProduct"] = baseContract.product
    }
    return record
}
private func packageFiles(_ folder: URL) throws -> [[String: String]] {
    guard let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey], options: [.skipsHiddenFiles]) else { throw LoomError("Could not inspect the model package.") }
    var result: [[String: String]] = []
    for case let file as URL in files {
        let properties = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard properties.isSymbolicLink != true else { throw LoomError("Deployment models must contain their files, without links to source-project files.") }
        guard properties.isRegularFile == true else { continue }
        let canonicalFile = file.standardizedFileURL.resolvingSymlinksInPath()
        let canonicalRoot = folder.standardizedFileURL.resolvingSymlinksInPath()
        result.append(["path": String(canonicalFile.path.dropFirst(canonicalRoot.path.count + 1)), "sha256": try fileSHA(file)])
    }
    return result.sorted { $0["path"]! < $1["path"]! }
}
private func fileSHA(_ file: URL) throws -> String {
    try NativeFileHash.sha256(file)
}
private func safeComponent(_ value: String) -> String {
    String(value.map { $0.isLetter || $0.isNumber || "._-".contains($0) ? $0 : "-" })
}
