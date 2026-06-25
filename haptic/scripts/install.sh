set -euxo pipefail

# conda create -n haptic python=3.10 -y
# conda activate haptic

VITPOSE_DIR="third-party/ViTPose"
VITPOSE_REPO="https://github.com/ViTAE-Transformer/ViTPose.git"
REQ_FILE="$(mktemp)"

grep -v '^detectron2 @ ' requirements.txt > "${REQ_FILE}"

pip install --upgrade pip "setuptools<81" wheel
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu121
pip install pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt211/download.html
pip install "numpy<2"

pip install --no-build-isolation -r "${REQ_FILE}"
pip install --no-build-isolation 'detectron2 @ git+https://github.com/facebookresearch/detectron2'
rm -f "${REQ_FILE}"

if [ ! -d "${VITPOSE_DIR}" ]; then
    mkdir -p third-party
    git clone --depth 1 "${VITPOSE_REPO}" "${VITPOSE_DIR}"
fi

pip install -v -e "${VITPOSE_DIR}"
