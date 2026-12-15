# Loom Factory interface

Loom Factory opens directly into Loom Room. The first step is choosing a source
folder. The folder contains the project settings, run outputs, and exported
packages in `.loom-factory`. Image metadata contains dataset labels, map types,
pairing identities, review notes, and verification state. The application retains
only the most recently opened folder path outside the project.

The **Datasets** panel combines the category picker, image browser, original
image preview, and review editor. Category labels are displayed as datasets.
**All images** and **Uncategorized** are browsing filters; training requires a
specific dataset. A source-folder change has a separate, explicit action and
replaces the whole project state.

Loom Room polls the physical source folder every three seconds while idle.
Imports, review changes, pairing, training, and export also refresh the inventory
after they finish. Generation checks prevent a response from an old source
folder from being displayed in the newly opened project.

The **Models** workspace shows a dataset-by-product coverage matrix and the
shared classifier. Choose the version to use for each group, record approval
independently, and mark intentionally omitted products optional. Missing models,
approved candidates and approved assignments are distinct statuses. See
[Model management](ModelManagement.md) for persistence and extension boundaries.

The **Photo Training** workspace has separate **Train Repair…** and
**Train Lighting…** actions for RGB noise/mild blur cleanup and illumination
correction. Each stage offers **Generate Training Pairs…** with its own preset.
The toolbar and **Edit → Photo Training** (Shift-Command-P) open the same workspace.
Training, checkpoints and saved-model testing open in the stage's trainer.
See [Photo enhancer training](PhotoEnhancerTraining.md) for the full workflow and
experimental quality limits.

The **Train a dataset** panel shows the selected dataset and target map, the
current pair count, native training dimensions, epochs, crop augmentation, and
image-order options. The **Exaggerate features** option appears for depth maps
and is passed only to depth training. Finished models are identified by dataset,
map type, and training time. Run details show actual engine events.

Dataset training has a **Continue latest run** option that continues the
matching saved weights with a fresh optimizer.
Missing weights are shown before training. Manual normal-map review includes
an explicit OpenGL or DirectX format selection.

The **Classifier** workspace trains the shared category model directly from
tagged diffuse images. Choose a network, inspect the material counts, set the
training controls and click **Train Classifier**. The **Active classifier**
picker controls both categorization and package export. A pinned model stays
active when another run finishes. **Use latest saved model** restores automatic
selection. **Export Dataset** creates category folders of native 1K links.
**Import Core ML Model** keeps previous models usable. The bundled starter
categorizes new projects until a saved classifier is available.
See [Classifier training](Classifier.md) for sampling and validation details.

**Categorize** predicts once per material folder using one diffuse image and
applies that category to its untagged images. Resuming reuses a consistent
category already present in the folder. Existing tags and reviewed images are
preserved. Folders containing different existing categories are listed in Run
details for review. The summary reports the folder count, classifier prediction
count, and number of reused folder categories.

The **Texture Loom package** panel names and versions the unified package,
exports it into the current source project, and publishes an explicitly exported
package to the chosen Hugging Face repository. A failure displays its actual
error. The app does not manufacture a trained model, successful export, or
published URL when an operation fails.

Build the native app with `Scripts/build-app.sh`, or build and launch with
`Scripts/run-app.sh`. The app bundle lives in `.build/application/Loom Factory.app`.
Install into `/Applications` with `Scripts/install-app.sh`; close the running
app first. An existing installed app is retained as a backup during installation.
The build bundles this repository’s fresh runtime and the categorizer asset.
`LOOM_FACTORY_BOOTSTRAP_MODEL` can select a different compatible trained
categorizer asset during a custom build.

The executable accepts `--source-folder /absolute/path` to open a project
directly. The folder follows the same scan and metadata rules as the native
source-folder picker.
