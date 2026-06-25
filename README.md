# LeHome Challenge ICRA 2026: 3rd Place Solution

This repository is the consolidated implementation release for my 3rd place solution in the LeHome Challenge at ICRA 2026.

It bundles the main components used in the solution workflow described by the production preprint, from data collection and perception to dataset preparation, policy training, and simulation-side evaluation:

**Future-Conditioned Co-Training for Robotic Garment Folding with Limited Teleoperation Data and No Robot Access**

The production preprint should be treated as the main narrative guide for this release. This repository is the code and artifact index that maps each component of the solution to its corresponding implementation folder.

## Quick Links

- Production preprint: [Hosted project page](https://<ADD_PRODUCTION_PREPRINT_URL>)
- Contact: [contact@your-domain.com](mailto:contact@your-domain.com)
- Hugging Face datasets: [Dataset collection](https://huggingface.co/datasets/<ADD_DATASET_PATH>)
- Hugging Face model weights: [Model collection](https://huggingface.co/<ADD_MODEL_PATH>)

## Repository Map

| Folder | Purpose | Notes |
| --- | --- | --- |
| [lehome-challenge](./lehome-challenge) | Simulation environment, evaluation tools, FK/DIK workflow, and challenge-side utilities | Start here for the organizer environment and evaluation pipeline |
| [openpi](./openpi) | OpenPI-based policy training, serving, co-training, and future-latent experimentation | Main policy stack used by the solution |
| [dataset_prep_and_tests](./dataset_prep_and_tests) | Dataset conversion, normalization, validation, and roundtrip checks | Prepares simulation, real, and pretrain data for the policy stack |
| [human-demonstrations-recprder](./human-demonstrations-recprder) | Human demonstration recording frontend and Android camera bridge | Used to collect monocular human folding demonstrations |
| [haptic](./haptic) | HaPTIC-based monocular hand-trajectory estimation | Perception stage used to extract wrist trajectories from videos |

## How To Read This Release

1. Start with the [production preprint](https://<ADD_PRODUCTION_PREPRINT_URL>) for the research framing, claims, results, and limitations.
2. Read [lehome-challenge](./lehome-challenge) to understand the challenge environment, evaluation flow, and pose-conversion tooling.
3. Read [openpi](./openpi) for the main policy training and serving implementation.
4. Use [dataset_prep_and_tests](./dataset_prep_and_tests) to trace how simulation, real-robot, and pretrain datasets were prepared for training.
5. Use [human-demonstrations-recprder](./human-demonstrations-recprder) and [haptic](./haptic) for the human-demonstration collection and monocular wrist-trajectory extraction stages.

## Release Links By Artifact Type

### Datasets

- Main dataset collection: [Hugging Face datasets](https://huggingface.co/datasets/<ADD_DATASET_PATH>)
- Human demonstrations dataset: [Human recordings release](https://huggingface.co/datasets/<ADD_HUMAN_DATASET_PATH>)
- Processed training datasets: [Prepared LeHome datasets](https://huggingface.co/datasets/<ADD_PROCESSED_DATASET_PATH>)

### Model Weights

- Main policy checkpoints: [Hugging Face model weights](https://huggingface.co/<ADD_MODEL_PATH>)
- HaPTIC perception checkpoints: [HaPTIC weights](https://huggingface.co/<ADD_HAPTIC_MODEL_PATH>)
- Auxiliary or future-latent checkpoints: [Additional weights](https://huggingface.co/<ADD_AUX_MODEL_PATH>)

## Scope Of This Repository

This is a consolidated competition release. The folders here are intended to be navigated as one project repository rather than as separate published repositories.

Large, private, or non-redistributable artifacts are expected to be hosted externally, including:

- datasets and derived exports
- model checkpoints
- large videos and evaluation outputs
- organizer assets or third-party assets with separate licenses
- credentials, tokens, and local machine configuration

## Contact

For questions about the release, collaboration, or artifact access, use:

- Email: [contact@your-domain.com](mailto:contact@your-domain.com)

Replace the placeholder URLs and email address in this README and the component READMEs before publishing.
