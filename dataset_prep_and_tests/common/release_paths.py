from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path(os.environ.get("LEHOME_DATASETS_ROOT", REPO_ROOT / "datasets"))
ARTIFACTS_ROOT = Path(os.environ.get("LEHOME_ARTIFACTS_ROOT", REPO_ROOT / "artifacts"))
OPENPI_SRC = Path(os.environ.get("OPENPI_SRC", REPO_ROOT.parent / "openpi" / "src"))
OPENPI_POLICY_DIR = OPENPI_SRC / "openpi" / "policies" / "lehome_camera_cv"

SIM_DATASET_SOURCE_ROOT = DATASETS_ROOT / "sim_dataset" / "robot_sim_ft_lehome_all_garment_data"
SIM_DATASET_ROOT = DATASETS_ROOT / "sim_dataset" / "robot_sim_ft_lehome_all_garment_data_z180"
PRETRAIN_DATASET_SOURCE_ROOT = DATASETS_ROOT / "pretrain_dataset" / "pretrain_lehome_all_garment_data"
PRETRAIN_DATASET_ROOT = DATASETS_ROOT / "pretrain_dataset" / "pretrain_lehome_all_garment_data_z180"
REAL_DATASET_SOURCE_ROOT = DATASETS_ROOT / "real_dataset" / "robot_real_ft_lehome_all_garment_data"
REAL_DATASET_ROOT = DATASETS_ROOT / "real_dataset" / "robot_real_ft_lehome_all_garment_data_episode_parquets"
REAL_DATASET_WITH_IMAGES_ROOT = DATASETS_ROOT / "real_dataset" / "robot_real_ft_lehome_all_garment_data_with_images"


def artifacts_path(*parts: str) -> Path:
    return ARTIFACTS_ROOT.joinpath(*parts)
