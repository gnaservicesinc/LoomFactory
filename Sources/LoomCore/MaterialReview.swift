import Foundation

extension LoomProject {
    /// Review applies to physical material folders, including maps hidden by a
    /// search or file filter. It is informational and never changes membership.
    public func setMaterialReviewed(imageIDs: [String], verified: Bool, note: String? = nil) throws {
        let requested = Set(imageIDs)
        guard !requested.isEmpty else { throw LoomError("Choose a material to review.") }
        let images = try scanImages()
        let selected = images.filter { requested.contains($0.id) }
        guard selected.count == requested.count else {
            throw LoomError("A selected image was removed. Refresh the material and try again.")
        }
        let folders = Set(selected.map { $0.url.deletingLastPathComponent().standardizedFileURL })
        let members = images.filter { folders.contains($0.url.deletingLastPathComponent().standardizedFileURL) }
        let originals: [(URL, ImageMetadata)] = try members.map { image in
            guard let metadata = try ImageMetadataStore.read(image.url), metadata.id == image.id else {
                throw LoomError("Image metadata changed. Refresh the material and try again.")
            }
            return (image.url, metadata)
        }
        var written: [(URL, ImageMetadata)] = []
        do {
            for (url, original) in originals {
                var updated = original
                updated.verified = verified
                if let note { updated.note = note }
                guard updated.verified != original.verified || updated.note != original.note else { continue }
                try ImageMetadataStore.write(updated, to: url)
                written.append((url, original))
            }
        } catch {
            for (url, original) in written { try? ImageMetadataStore.write(original, to: url) }
            throw error
        }
    }

    /// Sets or clears a trainer exclusion across every image (all resolutions and
    /// map roles) in the physical material folders owning `imageIDs`.
    public func setMaterialExcludedTrainers(imageIDs: [String], modelType: TrainingModelType, excluded: Bool) throws {
        guard !operationActive else {
            throw LoomError("Finish or stop the current operation before changing training exclusions.")
        }
        let requested = Set(imageIDs)
        guard !requested.isEmpty else { throw LoomError("Choose a material to update training exclusions.") }
        let images = try scanImages()
        let selected = images.filter { requested.contains($0.id) }
        guard selected.count == requested.count else {
            throw LoomError("A selected image was removed. Refresh the material and try again.")
        }
        let folders = Set(selected.map { $0.url.deletingLastPathComponent().standardizedFileURL })
        let members = images.filter { folders.contains($0.url.deletingLastPathComponent().standardizedFileURL) }
        try updateExcludedTrainers(members: members, modelType: modelType, excluded: excluded)
    }

    /// Sets or clears a trainer exclusion across every image (all resolutions and
    /// map roles) in every material folder tagged with `datasetID`.
    public func setCategoryExcludedTrainers(datasetID: String, modelType: TrainingModelType, excluded: Bool) throws {
        guard !operationActive else {
            throw LoomError("Finish or stop the current operation before changing training exclusions.")
        }
        let images = try scanImages()
        let matching = images.filter { image in
            guard let cat = image.category?.trimmingCharacters(in: .whitespacesAndNewlines), !cat.isEmpty else { return false }
            return ImageMetadataStore.categoryID(cat) == datasetID
        }
        guard !matching.isEmpty else {
            throw LoomError("This category has no images in the source folder.")
        }
        let folders = Set(matching.map { $0.url.deletingLastPathComponent().standardizedFileURL })
        let members = images.filter { folders.contains($0.url.deletingLastPathComponent().standardizedFileURL) }
        try updateExcludedTrainers(members: members, modelType: modelType, excluded: excluded)
    }

    private func updateExcludedTrainers(members: [SourceImage], modelType: TrainingModelType, excluded: Bool) throws {
        let originals: [(URL, ImageMetadata)] = try members.map { image in
            guard let metadata = try ImageMetadataStore.read(image.url), metadata.id == image.id else {
                throw LoomError("Image metadata changed. Refresh the material and try again.")
            }
            return (image.url, metadata)
        }
        var written: [(URL, ImageMetadata)] = []
        do {
            for (url, original) in originals {
                var updated = original
                var current = Set(original.excludedTrainers ?? [])
                if excluded {
                    current.insert(modelType)
                } else {
                    current.remove(modelType)
                }
                let sorted = current.sorted { $0.rawValue < $1.rawValue }
                updated.excludedTrainers = sorted.isEmpty ? nil : sorted
                guard updated.excludedTrainers != original.excludedTrainers else { continue }
                try ImageMetadataStore.write(updated, to: url)
                written.append((url, original))
            }
        } catch {
            for (url, original) in written { try? ImageMetadataStore.write(original, to: url) }
            throw error
        }
    }
}
