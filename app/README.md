# CLEAN Training Results

## Data
| File | Entries | ECs |
|------|---------|-----|
| `data/train.csv` | 171,417 | 703 |
| `data/test.csv` | 12,927 | 702 |

## Remote (para) — `gu_lab_lxy/like-model/bench/clean_bench/app/`

### Model
```
data/model/train_triplet.pth         3.8 MB
```

### Distance Maps
```
data/distance_map/train_esm.pkl    837 MB
data/distance_map/train.pkl        9.4 MB
```

### Cached Embeddings
```
data/pretrained/train.pt            84 MB
```

### Results
```
results/test_maxsep.csv            392 KB
```

### Logs (Job 1314226)
```
pipeline_1314226.out               1.9 MB   (stdout, full pipeline log)
pipeline_1314226.err                15 KB   (stderr)
pipeline_1314226.out_perf          852 B    (GPU performance)
```

### ESM Embeddings
```
data/esm_data/              205,947 .pt files
```

## Evaluation Results
```
samples: 12927 | ECs: 702 | acc: 0.795
weighted  precision: 0.799  recall: 0.826  F1: 0.792  AUC: 0.913
micro     precision: 0.777  recall: 0.826  F1: 0.801  AUC: 0.913
macro     precision: 0.728  recall: 0.809  F1: 0.739  AUC: 0.904
```

## Reproduce
Run `pipeline.sh` as a Slurm job on para:
```bash
cd gu_lab_lxy/like-model/bench/clean_bench/app
sbatch pipeline.sh
```
