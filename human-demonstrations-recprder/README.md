# LeHome Human Demonstration Recorder

This repository contains the data-collection application used to record human garment-folding demonstrations for the LeHome Challenge pipeline described in the accompanying [implementation report](https://aarvis.github.io/lehome2026/).

It is not a policy-training or policy-serving repository. Its role in the overall pipeline is narrower:

- run a laptop-hosted web UI and Node bridge,
- stream a phone back camera over USB from an Android companion app,
- record labeled clips locally on the laptop,
- export recordings in a structure that can be consumed by downstream dataset-preparation and learning code.

The implementation report uses these human recordings as one input to a larger training pipeline that also includes simulation and real-robot teleoperation data. That downstream training stack is intentionally not bundled here.

## Competition Release Links

- Parent repository overview: [LeHome Challenge ICRA 2026 release](../README.md)
- Implementation report: [Future-Conditioned Co-Training for Robotic Garment Folding](https://aarvis.github.io/lehome2026/)
- Hugging Face datasets and model weights: [LeHome 2026 3rd place release collection](https://huggingface.co/collections/aarvis/dum-e-lehome2026-3rd-place-datasets-and-weights)
- Contact: [aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com)

## What This Repository Does

- Android phone companion app for camera enumeration and H.264 preview streaming over `adb forward`
- Laptop web interface for device selection, preview, countdowns, keyboard controls, and clip review
- Local Node backend for USB bridge control and clip ingestion
- Optional post-save MP4 transcoding with `ffmpeg`
- Optional batch video utilities for compression and frame counting

## What This Repository Does Not Do

- hand-pose extraction
- robot-state conversion
- dataset normalization
- policy training
- policy evaluation
- policy serving
- critic reranking
- future latent prediction
- multi-policy serving

Those stages belong to separate companion repositories in the full LeHome workflow. This repository is the human-demonstration capture frontend only.

## Repository Structure

```text
.
|-- android/                         Android companion app
|-- assets/                          App icons and splash assets
|-- server/                          Node/Express USB bridge and recording API
|-- src/                             React/Vite recording UI
|-- count_video_frames.py            Optional ffprobe helper
|-- decode_h265_to_1080p30_lossless.py
|                                     Optional batch transcoding helper
|-- index.html                       Vite entry HTML
|-- package.json                     JavaScript scripts and dependencies
|-- tsconfig*.json                   TypeScript configs
`-- vite.config.ts                   Vite dev/build configuration
```

## System Overview

The app has two runtime components:

1. Laptop side
   - React UI at `http://localhost:5173`
   - Node API at `http://localhost:4100`
   - local save destination under `recordings/`
2. Phone side
   - Android companion app built from `android/`
   - local HTTP server bound to `127.0.0.1:37337`
   - USB exposure to the laptop via `adb forward`

The laptop saves the final clips. The phone only supplies camera metadata and the encoded preview stream.

## Installation

### Prerequisites

- Windows laptop
- Android phone with USB debugging enabled
- Node.js 20 or newer
- `npm`
- Android Studio or Android SDK + platform tools
- `adb` available on `PATH`, or provided through `ADB_PATH`

Optional:

- `ffmpeg` on `PATH`, or provided through `FFMPEG_PATH`
- Python 3.10+ for the optional utility scripts
- `pip install tqdm` if you want to use `decode_h265_to_1080p30_lossless.py`

### JavaScript Setup

```powershell
npm install
```

### Android Companion Build

```powershell
npm run companion:build
npm run companion:install
```

If installation fails because of an older incompatible package signature:

```powershell
adb uninstall com.anonymous.Lehomeepisoderecorderapp
npm run companion:install
```

## Configuration

Environment variables are optional unless the binaries are not already on `PATH`.

### `ADB_PATH`

Absolute path to the `adb` executable.

Example:

```powershell
$env:ADB_PATH=(Join-Path $PWD 'tools\\platform-tools\\adb.exe')
```

### `FFMPEG_PATH`

Absolute path to the `ffmpeg` executable. If omitted, saved clips remain in browser-native `.webm` format. If present, the backend converts uploads to `.mp4`.

Example:

```powershell
$env:FFMPEG_PATH=(Join-Path $PWD 'tools\\ffmpeg\\bin\\ffmpeg.exe')
```

### `PORT`

Optional override for the Node backend port. Default: `4100`.

## Running The Recorder

### First-Time Phone Setup

1. Enable Android Developer Options.
2. Enable `USB debugging`.
3. Connect the phone over USB.
4. Accept the host authorization prompt on the phone.
5. Launch the installed `Lehome Camera Companion` app.
6. Grant camera permission.

Keep the companion app open and the phone unlocked while preview or recording is active.

### Start The Stack

```powershell
npm run dev
```

This starts:

- Vite frontend on `http://localhost:5173`
- Node backend on `http://localhost:4100`

Open the frontend in a browser and follow this run order:

1. Connect the phone by USB.
2. Open the Android companion app.
3. Confirm camera permission is granted.
4. Open `http://localhost:5173`.
5. Enter a garment label.
6. Select the detected Android device.
7. Select a back camera, resolution, and FPS.
8. Start preview.
9. Start, pause, resume, discard, or save clips from the laptop UI.

### Keyboard Controls

- `Space`: start, pause, or resume recording
- `Enter`: save current clip and stop
- `R`: discard current clip

## Dataset Preparation And Expected Data Format

This repository records human demonstration video only. It does not generate the final policy-training dataset by itself.

### Saved Directory Layout

Clips are written locally under:

```text
recordings/
  <garment-slug>/
    <garment-slug>_YYYYMMDD_HHMMSS_mmm.mp4
    <garment-slug>_YYYYMMDD_HHMMSS_mmm.webm
```

The backend also maintains a local clip index:

```text
recordings/.recordings-index.json
```

### Metadata Captured Per Clip

- garment label
- save timestamp
- requested FPS
- selected resolution label
- width and height when available
- local saved path
- clip duration in seconds

### Expected Downstream Usage

The production pipeline described in the [implementation report](https://aarvis.github.io/lehome2026/) uses these recordings as the raw top-camera human-demonstration source before later stages such as:

- pose extraction
- camera-frame alignment
- human-dimension masking
- dataset normalization
- dataset mixing with simulation and robot logs

Those later steps are out of scope for this repository and must be performed by companion preprocessing and training code.

## Training

Training is not implemented in this repository.

For public release clarity: this repository should be treated as an upstream recording tool that produces raw human-demonstration clips. Policy training, checkpoint management, and experiment configuration belong in the model repositories that consume these clips after preprocessing.

## Evaluation

Evaluation is not implemented in this repository.

The only verification here is operational:

- the phone is visible over `adb`,
- cameras can be enumerated,
- preview can be started,
- clips can be recorded and saved locally.

Task-level policy evaluation against the LeHome benchmark happens in separate repositories.

## Serving / Inference

Model serving is not implemented in this repository.

### Standard Policy Serving

Not part of this codebase. Use the policy-serving repository after converting the recorded videos into the downstream dataset representation expected by the model.

### Critic Reranking Serving

Not part of this codebase.

### Future Latent Predictor Serving

Not part of this codebase.

### Multi-Serving Setup

Not part of this codebase.

## Optional Video Utilities

### Batch Compression / Transcoding

`decode_h265_to_1080p30_lossless.py` can batch-convert recorded videos with CPU or GPU-backed `ffmpeg` encoders.

Example:

```powershell
python .\decode_h265_to_1080p30_lossless.py .\recordings `
  --output-dir .\recordings-compressed `
  --codec h265 `
  --crf 25 `
  --preset ultrafast `
  --engine gpu `
  --gpu-encoder auto `
  --preserve-resolution `
  --preserve-directory `
  --preserve-filename `
  --jobs 2
```

### Frame Counting

`count_video_frames.py` reports the frame count for a single video through `ffprobe`.

Example:

```powershell
python .\count_video_frames.py .\recordings\example-garment\clip.mp4
```

## Reproducibility Notes

- This repo intentionally excludes local recordings, cached dependencies, Android build output, and private experiment artifacts.
- To reproduce recording behavior, use the same phone model, camera, resolution, FPS, and lighting setup across sessions.
- The app currently exposes only back-camera recording options from the phone companion.
- The browser records the decoded preview stream and saves on the laptop; therefore final codec/container depends on whether `ffmpeg` is available.
- The implementation report uses these recorded clips as raw inputs, not as the final training-ready dataset.

## Files Not Included In The Public Release

The public release intentionally omits:

- collected datasets and recordings
- compressed recording archives
- checkpoints and model weights
- build caches
- `node_modules`
- generated `dist/` and `server-dist/`
- Android `.gradle`, `.cxx`, and APK build outputs
- local machine configuration such as `android/local.properties`
- private notes and internal command scratch files

## Verification Commands

Use these commands after cloning:

```powershell
npm install
npm run typecheck
npm run build
npm run companion:build
adb devices
npm run dev
```

Optional utility checks:

```powershell
python .\count_video_frames.py --help
python .\decode_h265_to_1080p30_lossless.py --help
```

## Citation

Citation details should point to the public implementation report.

Placeholder:

```bibtex
@misc{lehome_human_demo_recorder_2026,
  title        = {LeHome Human Demonstration Recorder},
  author       = {Anonymous},
  year         = {2026},
  note         = {Code release accompanying the LeHome implementation report: https://aarvis.github.io/lehome2026/}
}
```
