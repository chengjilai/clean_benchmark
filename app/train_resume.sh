#!/bin/bash
#SBATCH -x paraai-n32-h-01-agent-15,paraai-n32-h-01-agent-4
#SBATCH --job-name=clean_train
#SBATCH --output=train_resume_%j.out
#SBATCH --error=train_resume_%j.err
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
module load compilers/cuda/12.2
export PATH="/home/bingxing2/home/scx9ky3/xjl/env/clean39/bin:$PATH"
export PYTHONUNBUFFERED=1
cd /home/bingxing2/home/scx9ky3/gu_lab_lxy/like-model/bench/clean_bench/app

echo "=== Resume training from epoch 2800 ==="
echo "Node: $(hostname)"
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, driver: {torch.version.cuda}')"
python ./train-triplet-resume.py --training_data combined_train --model_name combined_triplet --epoch 5000 --adaptive_rate 200 --resume 2800
