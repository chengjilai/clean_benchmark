#!/bin/bash
#SBATCH -x paraai-n32-h-01-agent-15
#SBATCH --job-name=clean_full
#SBATCH --output=pipeline_%j.out
#SBATCH --error=pipeline_%j.err
#SBATCH --gpus=1
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
module load compilers/cuda/12.2
export PATH="/home/bingxing2/home/scx9ky3/xjl/env/clean39/bin:$PATH"
export PYTHONUNBUFFERED=1
cd /home/bingxing2/home/scx9ky3/gu_lab_lxy/like-model/bench/clean_bench/app

set -e

# ---------- 1. PREPROCESS ----------
echo "=== Step 1: ESM embeddings (train) ==="
mkdir -p data/esm_data data/distance_map data/model data/pretrained results
python esm/scripts/extract.py esm1b_t33_650M_UR50S data/train.fasta data/esm_data --include mean

echo "=== Step 2: Orphan EC mutation ==="
python -c "
from CLEAN.utils import mutate_single_seq_ECs, retrive_esm1b_embedding
f = mutate_single_seq_ECs('train')
retrive_esm1b_embedding(f)
"

echo "=== Step 3: ESM embeddings (test) ==="
python esm/scripts/extract.py esm1b_t33_650M_UR50S data/test.fasta data/esm_data --include mean

echo "=== Step 4: Distance map ==="
python -c "
from CLEAN.utils import compute_esm_distance
compute_esm_distance('train')
"

# ---------- 2. TRAIN ----------
echo "=== Step 5: Train ==="
python ./train-triplet.py --training_data train --model_name train_triplet --epoch 5000 --adaptive_rate 200

# ---------- 3. EVALUATE ----------
echo "=== Step 6: Evaluate ==="
python -u -c "
import torch, time, pickle, sys, os
from CLEAN.utils import get_ec_id_dict, model_embedding_test, seed_everything, ensure_dirs
from CLEAN.model import LayerNormNet
from CLEAN.distance_map import get_dist_map_test
from CLEAN.evaluate import *
import pandas as pd

device = torch.device('cuda:0')
dtype = torch.float32

# Load model
model = LayerNormNet(512, 128, device, dtype)
model.load_state_dict(torch.load('./data/model/train_triplet.pth', map_location=device))
model.eval()

_, ec_id_dict_train = get_ec_id_dict('./data/train.csv')
id_ec_test, _ = get_ec_id_dict('./data/test.csv')
print(f'Train ECs: {len(ec_id_dict_train)}  Test entries: {len(id_ec_test)}', flush=True)

# Train cluster centers (cache)
cache = './data/pretrained/train.pt'
if os.path.exists(cache):
    emb_train = torch.load(cache, map_location=device)
else:
    print('Computing train cluster centers...', flush=True)
    t0 = time.time()
    esm_emb = pickle.load(open('./data/distance_map/train_esm.pkl', 'rb')).to(device)
    emb_train = model(esm_emb)
    torch.save(emb_train, cache)
    print(f'  Done in {time.time()-t0:.1f}s', flush=True)

# Test embeddings
print('Computing test embeddings...', flush=True)
t0 = time.time()
emb_test = model_embedding_test(id_ec_test, model, device, dtype)
print(f'  Done in {time.time()-t0:.1f}s', flush=True)

# Distance map
eval_dist = get_dist_map_test(emb_train, emb_test, ec_id_dict_train, id_ec_test, device, dtype)

# Results
seed_everything()
eval_df = pd.DataFrame.from_dict(eval_dist)
write_max_sep_choices(eval_df, 'results/test')

pred_label = get_pred_labels('results/test', pred_type='_maxsep')
pred_probs = get_pred_probs('results/test', pred_type='_maxsep')
true_label, all_label = get_true_labels('./data/test')
pre_w, rec_w, f1_w, roc_w, pre_m, rec_m, f1_m, roc_m, pre_M, rec_M, f1_M, roc_M, acc = get_eval_metrics(pred_label, pred_probs, true_label, all_label)

print()
print('############ CLEAN results ############')
print('-' * 60)
print(f'samples: {len(true_label)} | ECs: {len(all_label)} | acc: {acc:.3f}')
print(f'weighted precision: {pre_w:.3f} | recall: {rec_w:.3f} | F1: {f1_w:.3f} | AUC: {roc_w:.3f}')
print(f'micro    precision: {pre_m:.3f} | recall: {rec_m:.3f} | F1: {f1_m:.3f} | AUC: {roc_m:.3f}')
print(f'macro    precision: {pre_M:.3f} | recall: {rec_M:.3f} | F1: {f1_M:.3f} | AUC: {roc_M:.3f}')
print('-' * 60)
print('DONE', flush=True)
"
