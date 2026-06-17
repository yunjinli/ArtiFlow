#!/bin/bash

#SBATCH --job-name=pm_slat_flow_mn
#SBATCH --time=24:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=/leonardo_work/EUHPC_B34_046/jim/TRELLIS/log/%x_%j.out
#SBATCH --error=/leonardo_work/EUHPC_B34_046/jim/TRELLIS/log/%x_%j.out
#SBATCH --account=EUHPC_B34_046

# Multi-node DDP. train.py is launched ONCE PER NODE (srun --ntasks-per-node=1);
# each invocation mp.spawn's --num_gpus workers, computing
#   global_rank = node_rank * num_gpus + local_rank,  world_size = num_nodes * num_gpus.
# Edit --nodes above and GPUS_PER_NODE below to scale.

module load cuda/12.6
module load gcc/11.3.0

WORKDIR=/leonardo_work/EUHPC_B34_046/jim/TRELLIS
SIF=/leonardo_work/EUHPC_B34_046/jim/TRELLIS/trellis.sif
PYTHON=$WORKDIR/.pixi/envs/leonardo/bin/python
HOME_DIR=/leonardo/home/userexternal/yli00003
GPUS_PER_NODE=4

mkdir -p $WORKDIR/log
cd $WORKDIR

echo "Nodes: $SLURM_JOB_NODELIST"
singularity exec --nv $SIF nvidia-smi || echo "nvidia-smi unavailable"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# rendezvous: first node in the allocation is the master
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500
# NCCL over LEONARDO's InfiniBand (uncomment/adjust if multi-node NCCL stalls):
# export NCCL_IB_HCA=mlx5
# export NCCL_SOCKET_IFNAME=ib0
# export NCCL_DEBUG=INFO

# export everything the per-node srun task needs (srun propagates the env)
export SIF PYTHON HOME_DIR GPUS_PER_NODE MASTER_ADDR MASTER_PORT WORKDIR

set -e

singularity exec --nv $SIF nvidia-smi dmon -s mu -d 5 > $WORKDIR/log/gpu_monitor_${SLURM_JOB_ID}.log &
GPU_MONITOR_PID=$!

# one task per node; train.py spawns GPUS_PER_NODE workers locally.
# SLURM_NNODES / SLURM_NODEID are set per task by srun; everything else is
# expanded by the per-node shell from the exported env.
srun --ntasks-per-node=1 bash -lc '
  singularity exec --nv \
        --bind /leonardo_work:/leonardo_work \
        --bind "$HOME_DIR":"$HOME_DIR" \
        "$SIF" "$PYTHON" train.py \
            --num_nodes "$SLURM_NNODES" \
            --node_rank "$SLURM_NODEID" \
            --num_gpus "$GPUS_PER_NODE" \
            --master_addr "$MASTER_ADDR" \
            --master_port "$MASTER_PORT" \
            --config configs/generation/custom/leonardo/slat_flow_pm_part_dit_L_64l8p2_fp16.json \
            --output_dir pm_results/slat_flow_pm_part \
            --data_dir dataset_pm
'

kill $GPU_MONITOR_PID
