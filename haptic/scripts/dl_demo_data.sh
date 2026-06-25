#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF'
No demo videos are bundled in this public release.

Use your own videos or extracted image folders and run one of:

  python -m demo -m \
    ckpt=/path/to/last.ckpt \
    data.video_dir=/path/to/videos \
    data.video_list=null \
    data.recursive=true

  python -m parallel.demo_parallel -m \
    ckpt=/path/to/last.ckpt \
    data.video_dir=/path/to/videos \
    data.video_list=null \
    data.recursive=true
EOF
