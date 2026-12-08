# Design Notes: how each decision was made

This document records why the pipeline looks the way it does, which evidence supported each choice, and what was tried and dropped. Numbers are mean Dice over the four tissue classes (dice4) on the 16 validation slides unless stated otherwise.

## 1. Problem and data

- Five-class segmentation of colorectal cancer WSIs from the METU-CCTGS dataset (Arslan et al., Heliyon, 2025), downsampled by 60 (about 15 µm per pixel). Images are 800 to 1800 pixels per side. Cells are well below one pixel, so the model recognizes tissue architecture, color and texture, not cell morphology.
- 71 training, 16 validation and 16 test slides. Test annotations are not provided, so validation is the only measurement available.
- Others covers 86% of training pixels. Grade-1 (3.5%) and Normal Mucosa (2.1%) are the rarest classes.
- About 39% of ground-truth Others pixels look like tissue (the rest is blank glass), measured with a simple saturation threshold. Others is therefore not just empty background.

## 2. Starting point and why we rebuilt

The earlier notebooks trained MedSAM with LoRA on whole slides resized to 1024 x 1024. Their curves showed three problems:

- one version overfit clearly (validation loss rose after about epoch 15 while training loss kept falling);
- validation Dice swung by several points from epoch to epoch, so "best epoch" selection mostly picked noise;
- squashing every slide to a square and predicting it in one pass produced blocky edges and artifacts along image borders.

We also had a U-Net with a ResNet-50 encoder and a pyramid pooling head as a reference baseline. It was not run for this study, so no claim is made about it.

## 3. Evaluation design (decided before tuning)

- **Pooled confusion matrix.** Averaging per-slide Dice lets slides with a class absent distort the result. We sum pixel counts over all validation slides and compute scores once.
- **Dice4 as the main metric.** Others is easy (about 94%) and inflates the five-class mean. Dice4 averages the four tissue classes only. Dice5 is also reported.
- **Grade-only Dice.** Ignoring Others and scoring the 4 x 4 block of the confusion matrix separates two different kinds of error: grading mistakes between tissue classes, and tissue-versus-Others mistakes.
- **Noise.** With 16 validation slides, repeating the same configuration with two seeds gave dice4 values 0.5 apart (57.4 and 58.0) but Grade-1 Dice 3.6 points apart. We therefore treated differences below about 2 points in dice4 as noise, and compared configurations using the same seed whenever possible.
- **Best-epoch inflation.** The best checkpoint is picked on the validation set, so its score is optimistic. We also look at the last-epoch score.

## 4. Architecture

**Encoder: MedSAM ViT-B.** With 71 training slides, a pretrained foundation encoder is preferable to training from scratch. MedSAM was adapted from SAM using medical images. The domain gap to 15 µm per pixel slide thumbnails is real, which is why we tested more adaptation later (section 8).

**LoRA instead of full fine-tuning.** Rank-16 adapters on the attention `qkv` and `proj` layers train 0.88M parameters. Together with the neck (0.79M) and the decoder (1.19M), 2.86M of 89.4M parameters (3.2%) are trained. The reasons were regularization (small data) and cost. Later experiments supported this choice (section 8).

**Input size 512 with interpolated positional embeddings.** The pretrained encoder expects 1024 x 1024. Running at 512 reduces the token count from 4096 to 1024 and the cost by roughly a factor of four. The positional embedding grid is interpolated from 64 x 64 to 32 x 32. The relative position tables in the global attention layers are resized at run time by the library. We tested 768 as input size (section 8).

**Decoder with multi-level features and an RGB stem.** The ViT output has 1/16 resolution, which produced blocky masks. We tap encoder blocks 3, 6 and 9 as well as the neck output, project them to 128 channels, concatenate and fuse them, then add a small convolutional stem that sees the RGB image at 1/4 resolution. Group normalization is used because batches are small. A 1x1 convolution gives five logits.

## 5. Data handling

**Patches instead of whole slides.** Patching helps with memory, avoids squashing slides to a square, gives more varied crops and enables class-aware sampling. It does not add information: neighboring patches are highly correlated, and the effective sample size stays near 71 slides. Training and validation never share a slide, so there is no leakage.

**Class-aware sampling.** Random crops would rarely contain Grade-1 or Normal Mucosa. Each crop is centered (with a jitter of up to a quarter of the crop size) on a random pixel of a randomly chosen class, with probabilities 0.1 for Others and 0.225 for each tissue class. Scale jitter of 0.75x to 1.25x varies the context.

**Augmentation.** Flips and 90-degree rotations suit histology. Color jitter, per-channel scaling and shift, and blur address stain and scanner variation. We suspected an appearance shortcut because some slides have vertical stripe artifacts and others have clean backgrounds. We did not measure whether the model exploits it.

**White padding with the Others label.** Crops that extend beyond the image are padded with white and labeled Others.

## 6. Loss and class imbalance: the most important finding

The first configuration used three balancing mechanisms at once: class-aware sampling, cross-entropy weights proportional to the inverse square root of the pixel frequency (computed from whole-slide frequencies, not from the sampled patches), and a Dice term that weights classes equally.

The result had a recognizable signature: recall of 56 to 93% but precision of only 24 to 57% for the tissue classes, and 4.39M Others pixels predicted as tissue. This is the effect of training on a distribution that contains much more foreground than the data does. A post-hoc sweep of a bias added to the Others logit confirmed it: the best bias was 2.0, and it raised dice4 from 50.0 to 55.0 without retraining. That number was selected on the validation slides, so it is optimistic.

We removed the cross-entropy weights (`CE_POWER = 0`) and kept sampling and the Dice term. The best bias then moved to about 0.5, and dice4 at zero bias rose to 57.4 and 58.0 (two seeds). The estimated Others odds shift printed at training start (about 0.7 to 1.0) is consistent with this. The final loss is cross-entropy with label smoothing 0.05 plus the mean soft Dice over the five classes.

## 7. Optimization

- **AdamW** with learning rate 3e-4 for the decoder and 0.3x for LoRA and neck parameters, since adapters sit on pretrained features. Weight decay is 0 for LoRA and 0.01 elsewhere.
- **Warm-up and cosine decay** (two warm-up epochs, decay to 2% of the peak), with gradient clipping at 1.0.
- **Mixed precision** (float16 with loss scaling), because the available GPU does not support bfloat16.
- **Batch size 8, 60 steps per epoch, 40 epochs.** One epoch took 15 to 30 seconds, so a run takes 10 to 25 minutes. These values were not tuned. In the first 512-pixel run the validation score was still rising at epoch 40, so more epochs may help.
- **EMA of weights (decay 0.99).** Validation Dice fluctuated by several points between epochs. EMA smooths the weights that are evaluated and saved.
- **Early stopping** counted evaluations without improvement (patience 8 initially, 15 later). With noisy validation and a cosine schedule that was still at a high learning rate, the first setting stopped too early.

## 8. Experiment log

All values are dice4 with flip test-time augmentation at the best checkpoint, on the 16 validation slides. "Same seed" comparisons are the most reliable.

| # | Configuration | dice4 | Comment |
|---|---|---|---|
| 1 | Patch 384, CE weights, no EMA | 50.00 | Over-predicts tissue |
| 1b | Same, Others bias +2.0 | 55.03 | Selected on validation |
| 2 | CE weights off, EMA 0.99 (patch 384) | 57.42 / 57.96 | Two seeds |
| 3 | Patch 512 | 62.56 / 60.57 | Two runs |
| 4 | Patch 768 | 61.54 / 62.32 | Two runs |
| 5 | Input size 768, patch 384 | 56.82 | Seed 7498; run 2 with the same seed gave 57.96. Four times slower per epoch |
| 6 | Patch 512 + LoRA on MLP layers + trainable norms and positional embedding | 58.73 | Same seed as first run of 3 (62.56) |
| 7 | Patch 512 + hard negatives (Others patches only on tissue-like pixels) | 57.80 | Same seed as retrained 3 (60.57); false positives unchanged |
| 8 | Ensemble of 512 and 768 models | 63.78 | Final |

What each result taught us:

- **More context helped grading (3, 4).** Grade-1 Dice rose from about 37 to 41 (patch 384) to 49 to 61, and the Grade-1/Grade-2 confusion fell from about 600k pixels to between 195k and 460k across the larger-context runs. Grade assignment is a regional decision, and larger windows give the model the region. The two context sizes have different strengths: 512 is better on Grade-3 and Normal Mucosa, 768 on Grade-1 and Grade-2. Bigger crops dilute the class-balanced sampling (Grade-3 makes up 4.4% of sampled pixels at 768 against 6.4% at 512), which may explain part of the loss on Grade-3.
- **Finer tokens did not help (5).** Upsampling the crop to 768 gave no improvement and cost four times the compute.
- **More trainable capacity hurt (6).** Adapting MLP layers, norms and positional embeddings made dice4 4 points worse and training less stable. It is consistent with earlier runs that overfit. With 71 slides, labels and context limit performance, not capacity. We therefore did not unfreeze encoder blocks.
- **Hard negatives did not reduce false positives (7).** Others to tissue errors stayed near 2.2M pixels, and dice4 fell by 2.8 points.
- **The ensemble (8)** combines the strengths of both context sizes and is steadier than either member. Its gain over the better member (about 1.5 points) is within noise, but it is about 2 points above the average of the single runs. A bias sweep gave no meaningful gain at the end (0.1 points), so no calibration is applied.

## 9. Error analysis

For the ensemble, dice4 is 63.78 and grade-only Dice is 90.41. About 10 points are lost to grade confusion, almost entirely between Grade-1 and Grade-2. About 27 points are lost to tissue-versus-Others disagreement. Among all Others pixels predicted as tissue, 93% are on tissue-like pixels, and 53% are more than 48 pixels (about 0.7 mm) from any annotated region, so these are not simply boundary effects.

A visual review of ten validation panels (by a non-pathologist) suggests that a large share of these errors may come from partial annotation:

- In several slides (`1009211`, `16249-19T2`, `16249-19`, `b-7335`) the model labels a whole continuous tumor mass, while the ground truth marks only parts of it.
- In `b-17225` the model labels an additional strip of mucosa as Normal that the ground truth leaves as Others.
- Slides such as `25863-20` and `b-15120` agree closely with the annotation.

One slide, `1009211`, accounts for about 600k to 640k excess tumor pixels in every run, and the model only changes which grade it assigns. A pathologist review of these slides would show how much of the remaining gap is missing annotation and how much is model error. Until then, we treat the tissue-versus-Others score as a lower bound on real tissue detection, and grade-only Dice as the cleaner measure of grading.

## 10. Ideas we considered and did not build

- **A separate Others model followed by masking.** The data showed that the Others errors are on tissue-like pixels and far from annotations. A tissue mask would not fix them, and a mistaken mask removes tumor that the second model can never recover. Hard negatives, the closest test, did not help.
- **Hierarchical loss** (a binary tissue-versus-Others term plus a four-way grade term on annotated pixels). It is the most principled next step for decoupling the two decisions but is untested.
- **Retraining on train and validation together.** It would add about 23% more data but leaves no validation set, and the gain cannot be measured. We did not do it.
- **More seeds and cross-validation by slide.** Useful for tighter confidence, but not done because of cost and the scale of the effects found.

## 11. Final configuration

| Item | Value |
|---|---|
| Encoder | MedSAM ViT-B, input 512 x 512 |
| Adaptation | LoRA rank 16, alpha 32 on `qkv` and `proj`; neck trainable |
| Trainable parameters | 2.86M of 89.4M |
| Decoder | taps at blocks 3, 6, 9 and neck, 128 channels, RGB stem at 1/4 |
| Patch sizes | 512 and 768 (two ensemble members) |
| Sampling | class probabilities 0.1 / 0.225 x 4, scale jitter 0.75x to 1.25x |
| Loss | cross-entropy (label smoothing 0.05, no class weights) + soft Dice over 5 classes |
| Optimizer | AdamW, 3e-4 (0.3x for LoRA and neck), cosine decay, 2 warm-up epochs, clip 1.0 |
| Schedule | 40 epochs x 60 steps, batch 8, EMA 0.99 |
| Inference | sliding window (stride half the patch), Hann blending, flip TTA, probability averaging |

## 12. Caveats

- All numbers come from one validation split of 16 slides and single runs per configuration. The seeds were not identical across every early run.
- Checkpoint selection used the validation split.
- The first runs of patch 512 and 768 are not seed-matched to the ensemble members. The ensemble members were retrained with seed 33.
- A second end-to-end run of the final script from scratch, with the same seed, reproduced the ensemble scores (63.78, 69.84 and 90.41 for dice4, dice5 and grade-only) to the second decimal.
- The grading metrics are computed against annotations that appear incomplete.
- This is research code and not a clinical tool.
