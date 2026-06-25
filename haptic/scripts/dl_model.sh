#!/usr/bin/env bash
set -euo pipefail

DEST_DIR="${DEST_DIR:-output}"
ARCHIVE_PATH="${HAPTIC_RELEASE_ARCHIVE:-}"
ARCHIVE_URL="${HAPTIC_RELEASE_URL:-}"

mkdir -p "${DEST_DIR}"

if [[ -z "${ARCHIVE_PATH}" && -z "${ARCHIVE_URL}" ]]; then
  cat <<'EOF'
No public checkpoint archive is bundled with this repository.

Set one of the following before running this script:

  HAPTIC_RELEASE_ARCHIVE=/path/to/release.tar.gz
  HAPTIC_RELEASE_URL=https://example.com/release.tar.gz

The archive is expected to unpack the checkpoint/config structure needed by
`demo.py`, for example `output/<expname>/checkpoints/last.ckpt` and
`output/<expname>/config.yaml`.
EOF
  exit 1
fi

TMP_ARCHIVE="$(mktemp "${DEST_DIR}/haptic_release_XXXXXX.tar.gz")"

if [[ -n "${ARCHIVE_PATH}" ]]; then
  cp "${ARCHIVE_PATH}" "${TMP_ARCHIVE}"
else
  curl -L "${ARCHIVE_URL}" -o "${TMP_ARCHIVE}"
fi

tar -xvf "${TMP_ARCHIVE}"
rm -f "${TMP_ARCHIVE}"
