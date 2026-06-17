#!/bin/bash

#SBATCH --job-name=pm_slat_asm_flow_arti_feat_frozen_2gpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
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

# singularity exec /leonardo_work/EUHPC_B34_046/jim/ubuntu24.sif pixi run --frozen python train.py --config configs/generation/custom/ss_flow_img_dit_L_16l8_fp16_leonardo.json --output_dir results/ss_flow --data_dir dataset_abo 

singularity exec --nv $SIF nvidia-smi dmon -s mu -d 5 > $WORKDIR/log/gpu_monitor_${SLURM_JOB_ID}.log &
GPU_MONITOR_PID=$!

# singularity exec --nv \
#       --bind /leonardo_work:/leonardo_work \
#       --bind $HOME_DIR:$HOME_DIR \
#       $SIF \
#       $PYTHON train.py \
#           --num_gpus 4 \
#           --config configs/generation/custom/ss_flow_img_dit_L_16l8_fp16_leonardo_4gpus.json \
#           --output_dir results/ss_flow \
#           --data_dir dataset_abo

singularity exec --nv \
      --bind /leonardo_work:/leonardo_work \
      --bind $HOME_DIR:$HOME_DIR \
      $SIF \
      $PYTHON train.py \
          --num_gpus 2 \
          --config configs/generation/custom/leonardo/slat_flow_pm_part_artic_feat_frozen_dit_L_64l8p2_fp16.json \
          --output_dir pm_results/artic_feat_frozen_2gpu \
          --data_dir dataset_pm


kill $GPU_MONITOR_PID