import Foundation

/// Render directly from the outgoing manifest so every example uses a real
/// published path and coverage numbers cannot outlive the export they describe.
enum HubModelCards {
    typealias Record = [String: Any]

    static func render(manifest: Record, descriptors: [String: Record]) -> [String: String] {
        let repo = manifest["repository"] as? String ?? ""
        let date = String((manifest["generatedAt"] as? String ?? "").prefix(10))
        let maps = manifest["maps"] as? [Record] ?? []
        let diffuse = manifest["diffuse"] as? [Record] ?? []
        let classifier = manifest["classifier"] as? Record
        var cards = [String: String]()
        func name(_ e: Record, _ key: String) -> String {
            (e[key] as? String ?? "").replacingOccurrences(of: "|", with: "&#124;")
                .replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "<", with: "&lt;")
        }
        func card(_ e: Record) -> String { "\(name(e, "pathPrefix"))/README.md" }
        func descriptor(_ e: Record) -> Record { descriptors[name(e, "runID")] ?? [:] }
        func files(_ e: Record) -> [Record] { e["files"] as? [Record] ?? [] }
        func modelPath(_ e: Record) -> String {
            files(e).compactMap { $0["path"] as? String }.first { $0.hasSuffix(".mlmodel") } ?? ""
        }
        func preview(_ e: Record) -> String {
            // This example was rendered with the released weights. Pin it to
            // the exact export so a later model with the same name cannot inherit it.
            guard repo == "alastandy/Texture-Loom",
                  name(descriptor(e), "coreMLSHA256") == "d02ab18fb776f479af727333d6f115b552a9d3c8a16c0dae370d46b770fb31b5" else { return "" }
            return """


            Flower Diffuse models a fine, pale surface like flour. Its category is **Small Particles**. The example below was generated with seed 42 and 32 steps.

            ![Flower Diffuse · 1024 px · seed 42](https://huggingface.co/\(repo)/resolve/11b39937dee27b52d92025fd6a66e0661d5d5816/examples/flower-seed42.png)
            """
        }
        func download(_ e: Record) -> String {
            "hf download \(repo) \"\(modelPath(e))\" --local-dir ."
        }
        func fileTable(_ e: Record) -> String {
            let rows = files(e).map { f in
                let file = String(name(f, "path").split(separator: "/").last ?? "")
                return "| [\(file)](./\(file)) | \(f["size"] as? Int ?? 0) | `\(name(f, "sha256"))` |"
            }.joined(separator: "\n")
            return """
            ## Files

            | File | Bytes | SHA-256 |
            |---|---:|---|
            \(rows)

            Run `\(name(e, "runID"))` · `\(name(e, "architecture"))`

            [Full registry and usage](https://huggingface.co/\(repo))
            """
        }
        let setup = """
        hf download \(repo) examples/loom.swift manifest.json --local-dir .
        xcrun swiftc -O examples/loom.swift -o loom
        """
        let byCategory = Dictionary(grouping: maps) { name($0, "datasetName") }
        let products = ["depth", "normal", "roughness"]
        let complete = byCategory.values.filter { group in
            products.allSatisfy { role in group.contains { name($0, "product") == role } }
        }.count
        var root = """
        ---
        library_name: coreml
        tags:
          - texture-loom
          - pbr
          - material-maps
          - coreml
          - safetensors
          - loom-factory
        ---

        # Texture Loom

        Generate a square diffuse texture from a seed, or turn an existing diffuse image into material maps for rendering. Each generator specializes in a material category. Choose the surface you want from the tables below. Inference runs locally on macOS.

        ## Release status · \(date) UTC

        The [current manifest](./manifest.json) lists **\(diffuse.count) diffuse generators** and **\(maps.count) material map models** across **\(byCategory.count) map categories**. \(complete) categories have all three maps. A dash means that particular output is unavailable. A diffuse generator and a complete map set can ship independently.

        This is a work in progress. A published export is a candidate for visual review. Check seams, scale, lighting and relief in your renderer before production use. The registry does not provide hosted inference or a single text-to-image pipeline.

        """
        let supported = diffuse.filter { name($0, "architecture") == "loom-factory-diffuse-flow-unet-v2.4" }
        let example = supported.first { name($0, "name") == "Flower Diffuse" } ?? supported.first
        if let example {
            let category = name(example, "category")
            let match = byCategory[category]?.first { name($0, "product") == "depth" && descriptor($0)["image_size"] as? Int == 1024 }
            root += """

            ## Try \(name(example, "name")) on a Mac

            Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and Xcode Command Line Tools. Start in an empty folder. The [Swift example](./examples/loom.swift) uses Apple Core ML and ImageIO. It downloads no dependencies at runtime. Allow ample unified memory for Flow. The 1K generator can use tens of GB during inference.

            ```sh
            \(setup)
            \(download(example))
            ./loom "\(modelPath(example))" diffuse.png 42 32
            ```

            This creates a 1,024 × 1,024 sRGB PNG. Change `42` for another noise seed and choose a new output filename. The last argument sets the step count. For a fast wiring check, use 2 steps. Use 32 for a first visual review.
            """
            root += preview(example)
            if let match {
                root += """


                To estimate relative relief from that texture, run the \(category) depth model. You can also substitute your own opaque 1,024 × 1,024 diffuse PNG.

                ```sh
                \(download(match))
                ./loom "\(modelPath(match))" diffuse.png depth.png
                ```
                """
            }
            root += """


            The example writes clamped 8-bit previews. Keep the floating-point outputs for production work. It handles single-stage RGB Flow U-Net 2.4 and 1K map exports. Other architectures need their own sampler or input contract.

            """
        }
        if !diffuse.isEmpty {
            root += """

            ## Diffuse generators

            | Model | Category | Training materials | Updates | Suggested size and steps |
            |---|---|---:|---:|---|
            """
            for e in diffuse {
                let d = descriptor(e), title = name(e, "name"), category = name(e, "category")
                let materials = d["materialCount"] as? Int ?? 0, updates = d["updates"] as? Int ?? 0
                let steps = e["defaultSteps"] as? Int ?? 32, size = e["defaultSize"] as? Int ?? 1024
                root += "\n| [\(title)](./\(card(e))) | \(category) | \(materials) | \(updates) | \(size) px · \(steps) steps |"
                let info = materials == 1
                    ? "Training used one source material. Different seeds can reproduce similar detail. This run has no independent diversity or generalization score."
                    : "Training used \(materials) source materials. No held-out image quality score is available."
                var text = """
                # \(title) · \(category)

                \(name(e, "description"))\(preview(e))

                The run completed \(d["epochsCompleted"] as? Int ?? 0) epochs and \(updates) optimizer updates. \(info)

                Suggested settings are \(size) px and \(steps) steps. The recorded sampler is `\(name(d, "sampler"))`.
                """
                if let settings = d["settings"] as? Record, let exposure = settings["visitsPerResolution"] as? [String: Int] {
                    let active = exposure.keys.sorted().compactMap { key in
                        exposure[key]! > 0 ? "\(key) × \(exposure[key]!)" : nil
                    }
                    if !active.isEmpty { text += "\n\nExplicit source exposures per epoch with positive counts include " + active.joined(separator: ", ") + "." }
                }
                if name(e, "architecture") == "loom-factory-diffuse-flow-unet-v2.4" {
                    text += """


                    ## Generate an RGB diffuse texture

                    Run on macOS with the Hugging Face CLI and Xcode Command Line Tools. The input is a noise seed. No prompt or source photo is required.

                    ```sh
                    \(setup)
                    \(download(e))
                    ./loom "\(modelPath(e))" diffuse.png 42 \(steps)
                    ```

                    The 1K example feeds Float32 `noisy_rgb_time` shaped `[1, 4, 1024, 1024]`. The first three planes hold the current RGB state and the fourth holds time. The model returns `velocity` with three planes. Start from standard Gaussian noise, integrate with the shifted Heun grid `t = u / (u + 2(1-u))` and use an Euler step at the end. Convert the final signed RGB to sRGB with `(x + 1) / 2` and clamp for preview. A single network call yields a velocity field.
                    """
                }
                cards[card(e)] = text + "\n\n" + fileTable(e) + "\n"
            }
            root += "\n\nThe material count refers to source materials. Crops, resolutions and repeated training visits can all come from the same surface. Single-material runs have especially limited variety.\n"
        }
        root += """

        ## Material map coverage

        | Category | Depth | Normal | Roughness |
        |---|---|---|---|
        """
        for category in byCategory.keys.sorted() {
            let cells = products.map { role -> String in
                guard let e = byCategory[category]?.first(where: { name($0, "product") == role }) else { return "—" }
                let d = descriptor(e)
                let side = d["image_size"] as? Int ?? 1024
                let explanation = switch role {
                case "normal": "Three channels encode an OpenGL tangent-space normal. Decode with `2 × RGB − 1` and normalize the vector. Flip the green channel for DirectX workflows."
                case "depth": "One channel estimates relative surface relief. Set displacement strength in the renderer. No metric distance scale is implied."
                default: "One channel estimates roughness. Higher values mean a rougher surface. Invert only for a glossiness input."
                }
                var usage = ""
                if side == 1024 {
                    usage = """
                    ## Run locally on macOS

                    Supply your own opaque 1K square diffuse PNG. Use an empty folder and the Hugging Face CLI.

                    ```sh
                    \(setup)
                    \(download(e))
                    ./loom "\(modelPath(e))" diffuse.png \(role).png
                    ```

                    The PNG is an 8-bit preview. Preserve raw Float32 values before clamping for higher precision.
                    """
                }
                cards[card(e)] = """
                # \(category) · \(role)

                Supply an unlit RGB diffuse image of this material. Feed Float32 `rgb` in channel-first order, nominal shape `[1, 3, \(side), \(side)]`, with sRGB samples in 0…1. Read `material_map` as linear data. \(explanation)

                \(usage)

                Inspect seams and surface scale on unseen materials. Baked lighting or a mismatched category may produce misleading detail.

                \(fileTable(e))

                """
                let version = name(e, "architecture").replacingOccurrences(of: "loom-factory-material-", with: "")
                return "[\(version)](./\(card(e)))"
            }
            root += "\n| \(category) | " + cells.joined(separator: " | ") + " |"
        }
        root += "\n\nPick a category manually when you know the material. Each map has a separate Core ML file. Treat depth, tangent-space normals and roughness as data textures in a renderer.\n"
        if let e = classifier {
            let d = descriptor(e)
            let labels = d["labels"] as? [Record] ?? []
            let training = d["training"] as? Record ?? [:]
            let categories = training["categories"] as? [Record] ?? []
            let counts = training["correctByCategory"] as? [String: Int] ?? [:]
            let total = categories.reduce(0) { $0 + ($1["validation"] as? Int ?? 0) }
            let correct = counts.values.reduce(0,+)
            var details = "The [material classifier](./\(card(e))) suggests one of \(labels.count) categories for a diffuse image. It is experimental. Check its suggestion before selecting a map model."
            if total > 0, training["correctByCategory"] != nil {
                let percent = String(format: "%.1f", locale: Locale(identifier: "en_US_POSIX"), 100 * Double(correct) / Double(total))
                details += " The published export correctly classified **\(correct) of \(total) held-out materials (\(percent)%)**. This is a validation result from model development. It measures category prediction only."
            }
            if name(e, "architecture") == "loom-factory-texture-patch-v4" {
                details += "\n\nV4 combines whole-image context with the mean and mean absolute deviation of 576 patch features from [Meta DINOv2 Small](https://huggingface.co/facebook/dinov2-small) (Apache 2.0). The Core ML file includes the encoder and runs offline. The weights file contains the fitted normalization and category head. See `model.json` for the encoder revision and checksum."
            }
            root += "\n## Automatic category selection\n\n" + details + "\n"
            if name(e, "architecture") == "loom-factory-texture-cnn-v2" {
                root += "\nA separate V3 experiment measures directional texture statistics at eight scales across the image. V2 remains the classifier in this manifest. Manual category choice is recommended while automatic routing is being evaluated.\n"
            }
            let rows = categories.map { item in
                "| \(name(item, "name")) | \(item["training"] as? Int ?? 0) | \(item["validation"] as? Int ?? 0) | \(counts[name(item, "id")] ?? 0) |"
            }.joined(separator: "\n")
            let input = name(d,"input_name")
            let contract = input == "native_rgb"
                ? "Use a single Float32 RGB tensor `native_rgb` in NCHW order with values in 0…1. Each side must be at least \(d["input_width"] as? Int ?? 1024) pixels and at most 8192. Read `category` and `probabilities` and match the output to `labels[].sourceLabel` in `model.json`. The classifier sees the full material field and returns one category for the image."
                : "Use the input and label mapping recorded in `model.json`."
            cards[card(e)] = """
            # Material category classifier

            \(details.replacingOccurrences(of: "[material classifier](./\(card(e)))", with: "material classifier"))

            \(contract)

            ```sh
            hf download \(repo) --include "\(name(e,"pathPrefix"))/*" --local-dir .
            ```

            | Category | Training materials | Held out | Correct |
            |---|---:|---:|---:|
            \(rows)

            \(fileTable(e))

            """
        }
        root += """

        ## Download and verify only what you need

        1. Fetch the [manifest](./manifest.json) and choose an entry from `maps`, `diffuse` or `classifier`. Each model link above gives exact filenames and hashes.
        2. For Core ML inference, download the `.mlmodel`. The companion JSON explains the model contract. The `.safetensors` files need the matching Loom architecture and preprocessing. They do not include a Diffusers pipeline or optimizer history.
        3. For a reproducible build, pin both manifest and model downloads with `hf download \(repo) --revision COMMIT_SHA ...` using the same Hub commit. Compare `shasum -a 256 FILE` with the corresponding `files[].sha256`. Older files outside the manifest may remain in the repository.

        The manifest uses `texture-loom-hf-manifest-v1`. Training sources and resumable training checkpoints are outside this release.
        """
        cards["README.md"] = root + "\n"
        return cards
    }
}
