# MedSAM with LoRA for Colorectal Cancer Tumor Grade Segmentation

A PyTorch implementation of a LoRA-adapted MedSAM ViT-B encoder with a multi-level convolutional decoder for five-class tumor grade segmentation in colorectal cancer whole slide images (WSIs), trained and evaluated on the METU-CCTGS dataset [5]. Two models trained at different context sizes are combined into an ensemble.

The whole project is a single script: `main.py`, configured by editing variables at the top of the file. The reasoning behind each design decision is documented in [`DESIGN_NOTES.md`](DESIGN_NOTES.md).

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Motivation](#motivation)
3. [Architecture](#architecture)
4. [Dataset](#dataset)
5. [Training setup](#training-setup)
6. [Results](#results)
7. [Limitations](#limitations)
8. [How to run](#how-to-run)
9. [Repository layout](#repository-layout)
10. [References](#references)

## Results at a glance

All numbers come from one training run per ensemble member on the METU-CCTGS dataset. Dice and IoU are computed from pixel counts pooled over all slides of a split (not averaged per slide), at the resolution of the provided masks. Dice4 is the mean Dice over the four tissue classes (Grade-1, Grade-2, Grade-3, Normal Mucosa). Dice5 also includes Others.

| Split | Slides | Dice4 | Dice5 | Grade-only Dice |
|---|---|---|---|---|
| Validation (ensemble) | 16 | 63.78 | 69.84 | 90.41 |
| Test | 16 | no annotations | no annotations | no annotations |

Grade-only Dice ignores the Others class and scores only how well the four tissue classes are separated from each other.

The encoder has 89.4 million parameters in total, of which 2.86 million (3.2%) are trained.

## Motivation

Grading tumors in colorectal cancer slides is difficult for four reasons: only a few dozen annotated slides are available, the grade classes look similar at low magnification, annotations are regional and coarse, and the Others class covers 86% of the pixels, which creates a strong class imbalance.

A large pretrained encoder gives useful features without needing a large labeled set. MedSAM is a ViT-B image encoder adapted from the Segment Anything Model on medical images. Low-rank adaptation (LoRA) trains only small adapter matrices inside the attention layers, which keeps the number of trained parameters low and reduces overfitting on 71 training slides.

Slides are far larger than the encoder input, so the model is trained on random patches. Grade assignment is a regional decision, so context matters. For that reason two models with different patch sizes (512 and 768 pixels) are trained and their predictions are averaged.

## Architecture

The network takes an RGB patch resized to 512 x 512 and produces a five-class logit map of the same size.

| Stage | Resolution (512 input) | Channels |
|---|---|---|
| ViT-B encoder tokens (12 blocks) | 32 x 32 | 768 |
| Encoder neck | 32 x 32 | 256 |
| Fused multi-level features | 32 x 32 | 128 |
| RGB stem | 128 x 128 | 64 |
| Decoder | 128 x 128 | 96 |
| Output logits | 512 x 512 | 5 |

```
             RGB patch (384 to 960 px crop, resized to 512 x 512)
                  |                                   |
     MedSAM ViT-B encoder (LoRA)                 RGB stem
     32 x 32 tokens, 768 channels        (two strided 3 x 3 convs)
       |      |      |      |            128 x 128, 64 channels
   block 3  block 6  block 9  neck                    |
       |      |      |      |                         |
     1x1 projections to 128 channels each             |
                  |                                   |
        concat (4 x 128) -> 3x3 conv fuse (128)       |
                  |                                   |
     bilinear upsample to 128 x 128 ---- concat ------+
                  |
        two 3x3 conv blocks (96 channels)
                  |
           1x1 conv -> 5 logits
                  |
        bilinear upsample to 512 x 512
```

Building blocks:

- **Encoder:** MedSAM ViT-B (`flaviagiammarino/medsam-vit-base`), with `facebook/sam-vit-base` as fallback. The positional embedding is bicubically interpolated from 64 x 64 to 32 x 32 tokens, and the relative position tables of the global attention layers are resized at run time.
- **LoRA:** rank 16, alpha 32, on the attention `qkv` and `proj` layers of all 12 blocks. The base weights stay frozen. The encoder neck is trainable.
- **Multi-level fusion:** features from encoder blocks 3, 6 and 9 and from the neck are projected to 128 channels, concatenated and fused with a 3 x 3 convolution (group normalisation, GELU, 2D dropout 0.1).
- **RGB stem:** two strided 3 x 3 convolutions on the normalised input give 1/4-resolution features that restore boundary detail lost in the 1/16-resolution tokens.
- **Decoder and head:** the fused features are upsampled, concatenated with the stem features, passed through two 3 x 3 convolution blocks and a 1 x 1 convolution, then upsampled to the input size.
- **Loss:** cross-entropy with label smoothing 0.05 plus soft Dice averaged over the five classes. No class weights.
- **Ensemble:** two models with the same recipe, one trained on 512-pixel patches and one on 768-pixel patches (both resized to 512 x 512 for the encoder). Their class probabilities are averaged before the argmax.

## Dataset

The METU-CCTGS dataset (Colorectal Cancer Tumor Grade Segmentation), introduced by Arslan et al. [5], comprises 103 WSIs scanned at 40x magnification (0.25 µm per pixel) and annotated with five tissue categories. The version used here is downsampled by a factor of 60 in width and height (about 15 µm per pixel). Images are PNG files of roughly 800 to 1800 pixels per side. The data is **not included in this repository**; obtain it as described in the dataset publication ([doi:10.1016/j.heliyon.2025.e42467](https://doi.org/10.1016/j.heliyon.2025.e42467)) [add the direct download link here] and arrange it as shown in [How to run](#how-to-run).

| Split | Slides | Annotations |
|---|---|---|
| train | 71 | available |
| validation | 16 | available |
| test | 16 | not provided |

| Class | Annotation color (RGB) | Share of training pixels |
|---|---|---|
| Others | black (0, 0, 0) | 86.1% |
| Tumor Grade-1 | green (0, 192, 0) | 3.5% |
| Tumor Grade-2 | yellow (255, 224, 32) | 5.3% |
| Tumor Grade-3 | red (255, 0, 0) | 3.0% |
| Normal Mucosa | blue (0, 32, 255) | 2.1% |

- **Preprocessing:** annotation colors are mapped to class indices by nearest palette color. Training patches are resized to 512 x 512 (bilinear for the image, nearest neighbour for the mask) and normalised with the ImageNet mean and standard deviation.
- **Patch sampling:** each patch is centered, with a jitter of up to a quarter of its size, on a random pixel of a randomly chosen class. The class probabilities are 0.1 for Others and 0.225 for each tissue class. The crop side is the patch size times a random factor between 0.75 and 1.25. Crops that extend past the image are padded with white and labeled Others.
- **Augmentation (training only):** random horizontal and vertical flips and 90 degree rotations applied to image and mask, plus color jitter (brightness, contrast and saturation 0.3, hue 0.08), per-channel intensity scaling and shift, and Gaussian blur, applied to the image only.

## Training setup

| Setting | Value |
|---|---|
| Hardware | Single NVIDIA GPU [add model] |
| Framework | PyTorch 2.1.2 with automatic mixed precision (float16), transformers 4.39.3 |
| Optimiser | AdamW; learning rate 3e-4 for the decoder and 0.3x for LoRA and neck parameters |
| Weight decay | 0 for LoRA parameters, 0.01 for all others |
| Schedule | 2 warmup epochs, then cosine decay to 2% of the peak rate |
| Batch size | 8 |
| Epochs | 40 epochs of 60 steps (2,400 steps) |
| Gradient clipping | Global norm 1.0 |
| Weight averaging | Exponential moving average of the weights, decay 0.99 |
| Seed | 33 |
| Epoch time | About 15 seconds in the final runs |
| Validation | Every 2 epochs, with sliding-window prediction on all validation slides |
| Model selection | Checkpoint with the highest validation Dice4, evaluated with the averaged weights |
| Early stopping | Patience of 15 evaluations |

### Inference

- **Sliding window:** windows overlap by 50% and are blended with a Hann weight, so seams between windows are suppressed. Slides smaller than a window are padded with white.
- **Test-time augmentation:** the average of the original image and its horizontal, vertical and combined flips.
- **Ensemble:** class probabilities of the 512-pixel and 768-pixel models are averaged.

## Results

### Training curves

For each ensemble member, the left panel shows training and validation loss, the middle panel validation Dice4 and Dice5, and the right panel validation Dice for each class:

![Training curves, patch 512](assets/training_curves_patch512.png)
![Training curves, patch 768](assets/training_curves_patch768.png)

The validation loss is cross-entropy plus soft Dice computed on whole slides from the blended window probabilities, without label smoothing. It is dominated by Others pixels and is not on the same scale as the patch-based training loss, so compare trends, not values. Validation uses the averaged (EMA) weights, while the training loss is computed on the raw weights during training.

From the logged values: the 512-pixel model reaches a validation Dice4 of about 58 by epoch 24 to 28 and then stays between 57 and 58.6, while its validation loss falls from 1.10 to about 0.79 by epoch 28 and then stays flat. The 768-pixel model improves more slowly (22.8 at epoch 2, 57.8 at epoch 22) and is still creeping upward at the end of training, with a best of 60.4 at epoch 38 and a validation loss that keeps falling to about 0.75. Neither model shows validation loss rising while training loss falls.

### Quantitative results

Validation split, ensemble with flip test-time augmentation:

| Class | Dice (%) | IoU (%) | Precision (%) | Recall (%) |
|---|---|---|---|---|
| Others | 94.10 | 88.87 | 97.54 | 90.90 |
| Tumor Grade-1 | 59.62 | 42.47 | 51.97 | 69.92 |
| Tumor Grade-2 | 55.61 | 38.52 | 44.48 | 74.18 |
| Tumor Grade-3 | 72.54 | 56.91 | 67.92 | 77.83 |
| Normal Mucosa | 67.34 | 50.77 | 55.22 | 86.29 |
| Mean, 5 classes (Dice5) | 69.84 | 55.51 | 63.43 | 79.82 |
| Mean, 4 tissue classes (Dice4) | 63.78 | 47.17 | 54.90 | 77.05 |

Single models and the ensemble:

| Model | Patch | Dice4 | Dice5 | Grade-only Dice |
|---|---|---|---|---|
| Patch 512 model | 512 | 60.57 | 67.24 | 85.50 |
| Patch 768 model | 768 | 62.32 | 68.63 | 90.80 |
| Ensemble | both | 63.78 | 69.84 | 90.41 |

Row-normalised confusion matrix of the ensemble on the validation split (each row sums to 100%):

![Confusion matrix](assets/confusion_matrix.png)

The checkpoint was selected on the validation split, so the validation figures are slightly optimistic. The validation split has only 16 slides, so differences below about 2 Dice4 points should not be interpreted as improvements. Flip test-time augmentation adds about 2 Dice4 points to the scores logged during training (patch 512: 58.6 to 60.6, patch 768: 60.4 to 62.3).

### Experiments

Dice4 on the validation split with flip test-time augmentation at the best checkpoint, from single runs during development. Details and reasoning are in [`DESIGN_NOTES.md`](DESIGN_NOTES.md).

| Configuration | Dice4 |
|---|---|
| Patch 384, class-weighted cross-entropy, no EMA | 50.00 |
| Same, with a post-hoc +2.0 bias on the Others logit (selected on validation) | 55.03 |
| Patch 384, no class weights, EMA (two seeds) | 57.42 and 57.96 |
| Patch 512 (two runs) | 62.56 and 60.57 |
| Patch 768 (two runs) | 61.54 and 62.32 |
| Input size 768, patch 384 | 56.82 |
| Patch 512 with LoRA on MLP layers and trainable norms and positional embedding | 58.73 |
| Patch 512 with hard-negative sampling of Others | 57.80 |
| Ensemble of patch 512 and patch 768 | 63.78 |

Removing the class weights from the loss and using a larger context gave the largest gains. More trainable capacity, finer input resolution and hard-negative sampling did not help.

### Qualitative results

Validation slide `25863-20`, showing the input, the expert annotation and the ensemble prediction:

![Example prediction](assets/prediction_panel.png)

The ensemble reproduces the Normal Mucosa region at the top right and the Grade-1 region at the lower left. It adds a few small Grade-2 patches inside the Grade-1 region and one small false Normal Mucosa spot below the tumor. [Edit this paragraph if you use a different slide.]

In several other validation slides the model labels a whole continuous tumor mass, or an extra strip of mucosa, that the expert annotation leaves as Others. These cases are consistent with partially annotated slides (see [Limitations](#limitations)).

### Grad-CAM

Grad-CAM heat maps for the same validation slide, from the 512-pixel model. Left to right: input, expert annotation, prediction, and one heat map for each class (Others, Grade-1, Grade-2, Grade-3, Normal Mucosa).

![Grad-CAM panel](assets/gradcam_panel.png)

[Describe what the heat maps show for this slide after viewing the panel.]

How the heat maps are computed:

- Gradients are taken with respect to the activations of the encoder neck, which form a 32 x 32 grid for each window.
- For each window and class, the score is the mean logit of that class over the pixels the model predicts as that class. The heat map is the ReLU of the sum of the neck activation channels, each weighted by the spatial mean of its gradient.
- Windows in which a class is predicted on fewer than 200 pixels give no heat map for that class.
- Heat maps are blended across windows with the same Hann weights as the prediction, normalised per class by the 99th percentile of the positive values over the slide, and overlaid on the image.

How to read them:

- Each cell of the grid covers about 16 source pixels, so the maps are coarse.
- They show where the model found evidence for a class inside regions it assigned to that class. They are not a causal explanation and have not been checked by a pathologist.
- Because of the per-slide normalisation, colors can be compared within a slide but not across slides.

In `ensemble` mode, panels for the slides listed in `GRADCAM_SLIDES` (default `['25863-20']`, validation split) are written at the end of the run, one folder per ensemble member:

```
runs/ensemble/gradcam_ens_a/25863-20_gradcam.png     (512-pixel model)
runs/ensemble/gradcam_ens_c/25863-20_gradcam.png     (768-pixel model)
```

Set `GRADCAM_SLIDES = []` to turn this off. To run Grad-CAM on its own for one checkpoint, set the following at the top of `main.py` and run `python main.py`. The patch and size must match the checkpoint:

```
MODE = 'gradcam'
OUT = 'runs/ens_a'
PATCH = 512
SIZE = 512
SPLIT = 'validation'
ONLY = ['25863-20']
```

The panel is written to `runs/ens_a/gradcam/25863-20_gradcam.png`. Leave `CKPT` empty to use `runs/ens_a/best.pt`. Use `LIMIT` instead of `ONLY` to process the first slides of the split.

## Limitations

- **Single run per configuration:** one seed and one split, so no confidence intervals. Repeating a configuration with a second seed changed Dice4 by about 0.5 points and Grade-1 Dice by about 4 points.
- **Validation used for selection:** checkpoints were selected on the same 16 validation slides that are reported, so the reported scores are slightly optimistic. The last-epoch models scored 0.2 to 0.9 Dice4 points lower than the selected ones in the logged validation scores (without test-time augmentation), which bounds this effect.
- **No test annotations:** the test split has no ground truth, so there is no held-out estimate. Predictions for the test slides are produced but cannot be scored here.
- **Incomplete annotations:** annotations are regional and appear incomplete in several slides. Tissue that looks like tumor or normal mucosa is sometimes labeled Others, so part of the error against the ground truth may reflect missing annotation and not model error. The tissue-versus-Others scores are therefore a lower bound on tissue detection, and the grade-only Dice is the cleaner measure of grading. A review by a pathologist would be needed to quantify this.
- **Grade-1 versus Grade-2:** these remain the hardest classes to separate at this resolution (about 15 µm per pixel).
- **No baseline under identical conditions:** the dataset publication [5] reports baseline results, but they were not reproduced here and no comparison is made. A U-Net was also not trained with the same split and augmentation, so this work does not show that it outperforms any baseline.
- **One dataset:** no evaluation on other colorectal datasets, so generalisation is unknown.
- **Determinism:** mixed-precision training on a GPU is not bit-for-bit deterministic. A second end-to-end run of the final script with the same seed, from scratch, reproduced the reported scores to within 0.01 points.
- **Not for clinical use:** this is a research prototype.

Possible next steps: a hierarchical loss that separates the tissue-versus-Others decision from the four-way grade decision, a pathologist review of the apparent missing annotations, retraining on train and validation together with a fixed schedule, slide-level cross-validation with several seeds, and external validation.

## How to run

The script was developed for a Linux GPU machine with a CUDA 11.8 driver.

1. Create the environment (the versions used for the reported results):

   ```bash
   conda create -n wsi python=3.10.18 -y
   conda activate wsi
   pip install numpy==1.26.4 pillow==12.1.1 matplotlib==3.10.8 transformers==4.39.3
   pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
   ```

2. Download the dataset and arrange it as below. An image and its annotation must have the same file name.

   ```
   metucctgs_ds/
       images/
           train/        (png files)
           validation/   (png files)
           test/         (png files)
       annotations/
           train/        (png files)
           validation/   (png files)
   ```

3. The first run downloads the MedSAM weights from Hugging Face. On a machine without internet access, run the model download once on a connected machine, then set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
4. Edit the variables at the top of `main.py` if needed. There is no command-line interface. The defaults reproduce the final configuration.
5. Run:

   ```bash
   python main.py
   ```

`MODE = 'ensemble'` (the default) does everything in one run: it trains each ensemble member that has no `best.pt` in its output folder, evaluates and predicts the ensemble on every split in `ENSEMBLE_SPLITS`, writes the Grad-CAM panels, the training curves, the confusion matrix and the metric tables. If the run is interrupted after a member finishes, running it again skips that member.

| `MODE` | Action |
|---|---|
| `train` | Train one model into `OUT` and report validation metrics. |
| `ensemble` | Train the missing members of `ENSEMBLE`, then evaluate and predict the ensemble. |
| `predict` | Predict `SPLIT` with the checkpoint in `CKPT` (or `OUT/best.pt`). |
| `analyze` | Error analysis for a checkpoint: Others bias sweep, false positive location, per-slide table. |
| `gradcam` | Grad-CAM heat maps for each class, for one checkpoint. |

Key variables:

| Variable | Default | Meaning |
|---|---|---|
| `ENSEMBLE` | two members | List of `(output directory, patch, size)`. |
| `ENSEMBLE_SPLITS` | validation, test | Splits predicted in `ensemble` mode. |
| `GRADCAM_SLIDES` | `['25863-20']` | Validation slides for which `ensemble` mode also writes Grad-CAM panels. |
| `PATCH`, `SIZE` | 512, 512 | Crop size in source pixels and model input size (single-model modes). |
| `BS`, `STEPS`, `EPOCHS` | 8, 60, 40 | Batch size, steps per epoch, epochs. |
| `LR`, `RANK`, `ALPHA` | 3e-4, 16, 32.0 | Learning rate and LoRA settings. |
| `CE_POWER` | 0.0 | Exponent for cross-entropy class weights (0 disables them). |
| `EMA_DECAY` | 0.99 | Decay of the weight average (0 disables it). |
| `EVAL_EVERY`, `PATIENCE` | 2, 15 | Validation interval and early-stopping patience, in evaluations. |
| `SEED` | 33 | Random seed. |

The ablation switches `UNFREEZE_BLOCKS`, `MLP_LORA`, `TRAIN_NORM_POS`, `ENC_LR_MULT` and `OTHERS_TISSUE_ONLY` are off in the final configuration. A checkpoint must be loaded with the same switches and `RANK` and `ALPHA` it was trained with.

If you run out of GPU memory, lower `BS`.

Outputs are written to `runs/` and are not part of this repository:

- `runs/<member>/`: `best.pt`, `last.pt`, `history.json` (per-epoch losses and Dice), `curves.png` (loss and Dice plots), `metrics.json`, `val_vis/`.
- `runs/ensemble/<split>_vis/`: for every slide, `<name>_pred.png` (predicted mask in the dataset color code) and `<name>_panel.png` (image, ground truth if available, prediction).
- `runs/ensemble/validation_metrics.json`: pooled confusion matrix and per-class Dice.
- `runs/ensemble/gradcam_<member>/`: Grad-CAM panels for the slides in `GRADCAM_SLIDES`.
- `runs/ensemble/results.md`: the metric tables of this README, filled in and ready to copy.
- `runs/ensemble/assets/`: every figure used in this README, under the file names it expects (`training_curves_patch512.png`, `training_curves_patch768.png`, `prediction_panel.png`, `gradcam_panel.png`, `confusion_matrix.png`). Copy this folder into the repository as `assets/`.

## Repository layout

```
.
|-- README.md
|-- DESIGN_NOTES.md
|-- main.py
`-- assets/
    |-- training_curves_patch512.png
    |-- training_curves_patch768.png
    |-- prediction_panel.png
    |-- gradcam_panel.png
    `-- confusion_matrix.png
```

The `assets/` folder holds only the images shown in this README. The dataset, model checkpoints and the `runs/` folder are not stored in the repository.

## References

1. A. Kirillov et al. Segment Anything. ICCV, 2023.
2. J. Ma et al. Segment anything in medical images. Nature Communications, 2024.
3. E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.
4. A. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR, 2021.
5. D. Arslan, S. Sehlaver, E. Guder, M. A. Temena, A. Bahcekapili, U. Ozdemir, D. Turkay, G. Guner, S. Guresci, C. Sokmensuer, E. Akbas, A. Acar. Colorectal Cancer Tumor Grade Segmentation: A new dataset and baseline results. Heliyon 11, e42467, 2025. https://doi.org/10.1016/j.heliyon.2025.e42467

The dataset authors request that the following reference be cited when the dataset is used:

```bibtex
@article{article,
author = {Arslan, Duygu and Sehlaver, Sina and Guder, Erce and Temena, M. Arda and Bahcekapili, Alper and Ozdemir, Umut and Turkay, Duriye and Guner, Gunes and Guresci, Servet and Sokmensuer, Cenk and Akbas, Emre and Acar, Ahmet},
year = {2025},
month = {02},
pages = {e42467},
title = {Colorectal Cancer Tumor Grade Segmentation: A new dataset and baseline results},
volume = {11},
journal = {Heliyon},
doi = {10.1016/j.heliyon.2025.e42467}
}
```
