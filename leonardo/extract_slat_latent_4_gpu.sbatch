#!/bin/bash

#SBATCH --job-name=pm_slat_latent_4gpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=/leonardo_work/EUHPC_B34_046/jim/TRELLIS/log/%x_%j.out
#SBATCH --error=/leonardo_work/EUHPC_B34_046/jim/TRELLIS/log/%x_%j.out
#SBATCH --account=EUHPC_B34_046

module load cuda/12.6
module load gcc/11.3.0

WORKDIR=/leonardo_work/EUHPC_B34_046/jim/TRELLIS
SIF=/leonardo_work/EUHPC_B34_046/jim/TRELLIS/trellis.sif
PYTHON=$WORKDIR/.pixi/envs/leonardo/bin/python
HOME_DIR=/leonardo/home/userexternal/yli00003

mkdir -p $WORKDIR/log
cd $WORKDIR

echo "Node: $(hostname)"
singularity exec --nv $SIF nvidia-smi || echo "nvidia-smi unavailable"
singularity exec $SIF $PYTHON --version

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

set -e

singularity exec --nv $SIF nvidia-smi dmon -s mu -d 5 > $WORKDIR/log/gpu_monitor_${SLURM_JOB_ID}.log &
GPU_MONITOR_PID=$!

# Fused DINOv2 feature extraction + SLAT-latent encoding.
# Writes ONLY latents/ (no 700 GB features/ intermediate). Data-parallel by
# sharding: one process per GPU, rank=0..3, world_size=4. Resumable -- skips
# objects whose latent .npz already exists, so re-submitting continues.
WORLD_SIZE=4
for RANK in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$RANK singularity exec --nv \
          --bind /leonardo_work:/leonardo_work \
          --bind $HOME_DIR:$HOME_DIR \
          $SIF \
          $PYTHON dataset_toolkits/extract_slat_latent.py \
              --output_dir dataset_pm \
              --model dinov2_vitl14_reg \
              --enc_pretrained microsoft/TRELLIS-image-large/ckpts/slat_enc_swin8_B_64l8_fp16 \
              --batch_size 32 \
              --rank $RANK \
              --world_size $WORLD_SIZE \
          > $WORKDIR/log/slat_rank${RANK}_${SLURM_JOB_ID}.log 2>&1 &
done
wait

kill $GPU_MONITOR_PID
