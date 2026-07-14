# Reproducing the Evaluation

## 1. Get the dataset

Download the **daytime split** of the Raindrop Clarity dataset from the original authors:
<https://github.com/jinyeying/RaindropClarity>

The dataset images are not redistributed here, as the Raindrop Clarity license covers only the code
and models and does not grant redistribution rights for the images.

## 2. Build the 150-image evaluation set

`selected_150_images.txt` lists the 150 images used, one per line, in the form
`<sequence>/<frame>.png`.

For each identifier, copy both files from the daytime split:

```
Drop/<sequence>/<frame>.png     -> degraded input
Clear/<sequence>/<frame>.png    -> ground truth
```

For example, `00003/00006.png` refers to `Drop/00003/00006.png` and `Clear/00003/00006.png`.

Place them in a directory containing `Drop/` and `Clear/` subfolders. This reproduces the exact set
used in the paper.

To regenerate candidates from scratch instead, run the detector:

```bash
python find_long_water_streaks.py \
    --input_dir  /path/to/RaindropClarity/daytime \
    --output_dir /path/to/flagged \
    --csv_path   streak_scan.csv
```

The detector proposes candidates; each was then inspected manually and images without a clearly
visible long streak were discarded, with the detector re-run until 150 confirmed images were
collected. Because of this manual step, use `selected_150_images.txt` to obtain the exact set.

## 3. Get the models

- **DiT** — the daytime model and checkpoint released with the Raindrop Clarity benchmark (link above).
- **RCDNet** — <https://github.com/hongwang01/RCDNet>, using weights trained on SPA-Data
  (`spa_model_best.pt`).

Neither model is fine-tuned. Both are used with their released weights.

## 4. Run the evaluations

The notebooks in `notebooks/` were run on Kaggle with a single T4 GPU. Attach the 150-image set, the
model checkpoints, and the code as input datasets, then run:

| Notebook                     | Evaluation                                |
| ---------------------------- | ----------------------------------------- |
| `input_no_restoration.ipynb` | Raw input scored against the ground truth |
| `dit_alone.ipynb`            | DiT only                                  |
| `rcdnet_alone.ipynb`         | RCDNet only                               |
| `rcdnet_then_dit_pre.ipynb`  | RCDNet → DiT (pre-processing cascade)     |
| `dit_then_rcdnet_post.ipynb` | DiT → RCDNet (post-processing cascade)    |

**Order matters for the post-processing cascade.** Run `dit_alone.ipynb` first, then supply its
output (`Drop/` = DiT's restored images, `Clear/` = ground truth) as the input dataset to
`dit_then_rcdnet_post.ipynb`.

## 5. Scoring

`calculate_statistics/calculate_psnr_ssim_sid.py` computes PSNR, SSIM, and LPIPS. PSNR and SSIM are
measured on the luminance (Y) channel; LPIPS uses a VGG backbone. It imports from
`calculate_statistics/utils/metrics.py`, which must be present.

The scoring code is taken from the official Raindrop Clarity repository so that the reported values
are directly comparable to the published benchmark.
