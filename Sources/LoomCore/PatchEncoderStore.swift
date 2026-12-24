import Foundation
import LoomNative

/// Only an explicit V4 training run may fetch the public base encoder.
/// Exports include the frozen encoder and never call the network at inference.
enum PatchEncoderStore {
    static let url = URL(string: "https://huggingface.co/facebook/dinov2-small/resolve/\(TexturePatchEncoder.revision)/model.safetensors")!

    static func load(cacheDirectory: URL? = nil, cancellation: NativeCancellation,
                     progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> TexturePatchEncoder {
        let fm = FileManager.default
        let folder = try cacheDirectory ?? fm.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("Loom Factory/Encoders", isDirectory: true)
        let cached = folder.appendingPathComponent("dinov2-small-\(TexturePatchEncoder.sha256).safetensors")
        try cancellation.check()
        progress(.init(type: "status", message: "Checking V4 texture encoder…"))
        if fm.fileExists(atPath: cached.path),
           let encoder = try? TexturePatchEncoder(checkpoint: cached, checkCancellation: cancellation.check) {
            return encoder
        }
        try cancellation.check()
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        progress(.init(type: "status", message: "Fetching DINOv2 Small from Hugging Face for V4 training (88 MB)…"))
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 60
        let session = URLSession(configuration: config)
        let (file, response): (URL, URLResponse)
        do {
            // Training runs detached. Stop must also interrupt a stalled
            // transfer before the first download progress event arrives.
            // Cancel the transfer itself. Invalidating the session before
            // URLSession has created its download task raises NSException.
            let transfer = Task { try await session.download(from: url) }
            let monitor = Task {
                // The async download API can omit delegate byte callbacks.
                // This ephemeral session owns exactly one transfer.
                var last: Int64 = 0
                while !Task.isCancelled {
                    if cancellation.isCancelled { transfer.cancel(); return }
                    if let download = await session.allTasks.first {
                        let bytes = download.countOfBytesReceived
                        if bytes - last >= 1_048_576 {
                            last = bytes
                            let amount = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
                            progress(.init(type: "status", message: "Downloading DINOv2 Small (\(amount) of 88 MB)"))
                        }
                    }
                    try await Task.sleep(for: .milliseconds(150))
                }
            }
            defer { monitor.cancel(); session.invalidateAndCancel() }
            (file, response) = try await transfer.value
        } catch {
            try cancellation.check()
            throw error
        }
        defer { try? fm.removeItem(at: file) }
        try cancellation.check()
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw LoomError("Could not download the DINOv2 Small encoder for V4. Check the network and retry.")
        }
        progress(.init(type: "status", message: "Verifying DINOv2 Small and preparing texture features…"))
        let encoder = try TexturePatchEncoder(checkpoint: file, checkCancellation: cancellation.check)
        try cancellation.check()
        try Data(contentsOf: file, options: .mappedIfSafe).write(to: cached, options: .atomic)
        return encoder
    }
}
