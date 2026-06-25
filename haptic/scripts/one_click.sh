#!/usr/bin/env bash
set -euo pipefail

# install
bash scripts/install.sh

if [[ -n "${HAPTIC_RELEASE_ARCHIVE:-}" || -n "${HAPTIC_RELEASE_URL:-}" ]]; then
    bash scripts/dl_model.sh
else
    echo "Skipping checkpoint extraction. Set HAPTIC_RELEASE_ARCHIVE or HAPTIC_RELEASE_URL to enable it."
fi


# # download training data
# bash scripts/dl_training_data.sh
