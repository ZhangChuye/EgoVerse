#!/bin/bash
#SBATCH -J nvs3d_wb_img_RBY1
#SBATCH --account=gts-agarg35
#SBATCH -N 1
#SBATCH -p gpu-h200
#SBATCH --gres=gpu:H200:1
#SBATCH --mem-per-gpu=80G
#SBATCH --cpus-per-task=8
#SBATCH -t 24:00:00
#SBATCH -q embers
#SBATCH --requeue
#SBATCH -o ./logs/slurm/nvs3d_%A.out
#SBATCH -e ./logs/slurm/nvs3d_%A.err

# PACE adaptation of submit_wb_img_training.sbatch: TRAIN-ONLY (no HDF5->LeRobot
# conversion; the aria_egoposer_firm dataset is already the final converted output).
# Trains the whole-body RBY1 image policy with the frozen NVS-3D vision encoder.
#
# Optional env vars (set via sbatch --export, all have defaults):
#   TRAIN_CONFIG           default experiments/wholebody_image/wb_img_proprio_v1_nvs3d
#   DATASET_DIR            default /storage/project/r-agarg35-0/danthony33/aria_egoposer_firm
#   DESCRIPTION            default v1_nvs3d_2k (log subdir + wandb id suffix)
#   EXTRA_HYDRA_OVERRIDES  extra space-separated Hydra overrides

set -e
REPO_DIR=/storage/project/r-agarg35-0/danthony33/EgoVerse
cd "${REPO_DIR}"
source emimic/bin/activate

# Keep all caches off the quota-limited home directory.
export TMPDIR=${TMPDIR:-/tmp}
export XDG_CACHE_HOME=/storage/project/r-agarg35-0/danthony33/.cache
export HF_HOME=/storage/project/r-agarg35-0/danthony33/hf_cache
export UV_CACHE_DIR=/storage/project/r-agarg35-0/danthony33/.cache/uv

TRAIN_CONFIG=${TRAIN_CONFIG:-experiments/wholebody_image/wb_img_proprio_v1_nvs3d}
DATASET_DIR=${DATASET_DIR:-/storage/project/r-agarg35-0/danthony33/aria_egoposer_firm}
DESCRIPTION=${DESCRIPTION:-v1_nvs3d_2k}
EXTRA_HYDRA_OVERRIDES=${EXTRA_HYDRA_OVERRIDES:-}

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "TRAIN_CONFIG=${TRAIN_CONFIG}"
echo "DATASET_DIR=${DATASET_DIR}"
echo "DESCRIPTION=${DESCRIPTION}"
echo "EXTRA_HYDRA_OVERRIDES=${EXTRA_HYDRA_OVERRIDES}"
nvidia-smi

if [ ! -f "${DATASET_DIR}/meta/info.json" ]; then
    echo "ERROR: ${DATASET_DIR}/meta/info.json not found; DATASET_DIR must be a converted LeRobot dataset"
    exit 1
fi

# Auto-resume: --requeue restarts this script from the top after preemption;
# without ckpt_path the trainer would restart from epoch 0 and overwrite the run.
# RUN_NAME must match the `name:` field of the experiment yaml in TRAIN_CONFIG.
NAME=${RUN_NAME:-RBY1_wb_img_proprio_act32_v1_nvs3d}
AUTO_CKPT="${REPO_DIR}/logs/${NAME}/${DESCRIPTION}/checkpoints/last.ckpt"
if [ -f "${AUTO_CKPT}" ]; then
    echo "Found ${AUTO_CKPT}; resuming from it"
    EXTRA_HYDRA_OVERRIDES="${EXTRA_HYDRA_OVERRIDES} ckpt_path=${AUTO_CKPT}"
fi

echo "Training config=${TRAIN_CONFIG}, dataset=${DATASET_DIR}, description=${DESCRIPTION}"
HYDRA_FULL_ERROR=1 python egomimic/trainHydra.py \
    --config-name="${TRAIN_CONFIG}" \
    "description=\"${DESCRIPTION}\"" \
    data.train_datasets.dataset1.datasets.rl2_lab.folder_path="${DATASET_DIR}" \
    data.valid_datasets.dataset1.datasets.eth_lab.folder_path="${DATASET_DIR}" \
    ${EXTRA_HYDRA_OVERRIDES}
