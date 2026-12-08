# MedSynth: conditional DDPM generator (DermaMNIST 64×64)

Part of the team project **MedSynth**: do synthetic dermatology images produced by a class-conditional DDPM improve the recall of the minority classes of DermaMNIST (class 3 dermatofibroma, class 6 vascular lesions), compared with classical imbalance methods?

This repository folder contains **the generator** (notebook 02). The classifiers and the main experiment (Yassine) and the filter, diversity and memorisation analysis (Souhaib) live in their own notebooks.

> **Disclaimer:** the generated images are not validated medical data. No clinical claim is made.

---

## 1. What is here

| File | Content |
|---|---|
| `medsynth_02_generator_dermamnist.ipynb` | Training notebook: data check, preprocessing, model, speed test, training with checkpoints and resume, loss curve, image grids, reload test, export |
| `medsynth_gen.py` | Model code (U-Net, diffusion, DDIM sampler with classifier-free guidance) and `make_sample_fn`. The notebook writes this file; teammates import the same file |
| `generator_config.json` | All settings of the run and the number of steps done |
| `figures/` | Loss curve, real examples, preview grids, grids of all classes, grids of the rare classes at w = 0, 2, 4 |
| `README.md` | This file |

Not in git (too large): the checkpoints `ddpm_derma64_ema.pt` (37 MB, EMA weights + config) and `ddpm_derma64.pt` (149 MB, full state for resuming). They are in the private Kaggle dataset **`medsynth-generator`**.

---

## 2. Data

- **DermaMNIST** (MedMNIST v3), dermoscopy images, **64 × 64**, 7 classes, official split, never re-split.
- Train 7,007 / validation 1,003 / test 2,005 images.
- The generator uses the **training split only**. Validation and test are never used for training or for any choice.

| Class | Name | Train | Val | Test |
|---|---|---|---|---|
| 0 | actinic keratoses and intraepithelial carcinoma | 228 | 33 | 66 |
| 1 | basal cell carcinoma | 359 | 52 | 103 |
| 2 | benign keratosis-like lesions | 769 | 110 | 220 |
| **3** | **dermatofibroma (rare)** | **80** | 12 | 23 |
| 4 | melanoma | 779 | 111 | 223 |
| 5 | melanocytic nevi | 4,693 | 671 | 1,341 |
| **6** | **vascular lesions (rare)** | **99** | 14 | 29 |

The rare classes have very few test images (23 and 29): one image changes their recall a lot, so report counts and uncertainty.

---

## 3. Method

- **Diffusion (DDPM):** T = 1000 steps, linear β from 1e-4 to 0.02, the network predicts the noise ε (MSE loss).
- **U-Net:** 9.29 M parameters; base width 64, multipliers (1, 2, 2, 2) (resolutions 64, 32, 16, 8), 2 residual blocks per level, GroupNorm(8), SiLU, dropout 0.1, self-attention at 16 and 8 pixels and in the middle block. Sinusoidal time embedding and a class embedding (8 rows: 7 classes + one "no class" token, id 7) added in every residual block.
- **Classifier-free guidance:** during training the label is replaced by the "no class" token with probability 0.1. When sampling: `eps = (1 + w) · eps_class − w · eps_no_class`; `w = 0` is the plain conditional model.
- **Sampling:** DDIM, 50 steps, explicit seeds.
- **Training:** AdamW (lr 2e-4, no weight decay), batch 64, mixed precision (fp16), gradient clipping 1.0, EMA 0.9995, 30,000 steps, batches drawn with natural class frequencies, augmentation: random flips and 90° rotations (8 variants), no colour augmentation. Checkpoint every 2,000 steps; resumable.

---

## 4. Results (measured in the notebook run)

| Item | Value |
|---|---|
| Steps done | 30,000 of 30,000 |
| Time | about 3.6 h on a Kaggle T4 (about 7.2 min per 1,000 steps, 5.6 GB peak GPU memory) |
| Loss | falls fast, flat at about 0.0095 from step 6,000 |
| Reproducibility | same file and same seed: mean absolute pixel difference **0.0**; different seed: 29.5 |

**Quick diversity check** (mean pairwise pixel distance, 200 images; a crude measure, not the final analysis):

| Class | Real | w = 0 | w = 2 | w = 4 |
|---|---|---|---|---|
| 3 | 0.148 | 0.172 | 0.131 | 0.110 |
| 6 | 0.185 | 0.193 | 0.167 | 0.144 |

**Visual inspection (grids in `figures/`):** the images look like dermoscopy patches with class-specific colours, but they are blurrier, simpler and more centred than real images. For class 3 at w = 4 almost every image has the same pattern (a pink halo with a white centre), so repetition grows with the guidance scale. Diversity decreases as w increases.

**Guidance:** w = 0, 2, 4 are studied as planned. w = 1 or 2 are the likely main candidates and w = 4 is exploratory. **The final choice must be made on validation data only, never on the test set.**

**Not yet assessed in this folder:** memorisation (nearest neighbours to real images), fidelity and diversity in a feature space, the quality filter, and above all whether the synthetic images improve the classifier's rare-class recall (main experiment, other notebooks).

---

## 5. Run it

1. Kaggle notebook, accelerator **GPU T4**, **Internet On** (to download DermaMNIST) or attach a `dermamnist_64.npz` input.
2. Set `QUICK = True` in the settings cell and run all cells (a few minutes): checks loading, training, saving and sampling. It writes to `medsynth-generator_quick`.
3. Set `QUICK = False`, run the speed test (section 5) and check the time estimate; lower `steps` if needed.
4. Start the real run with **Save Version → Save & Run All (Commit)** so the output is kept. If it is interrupted, attach the saved `ddpm_derma64.pt` as an input and run again: training resumes from its last step.
5. From the version's Output tab, create the private dataset `medsynth-generator`.

Settings (steps, batch, learning rate, guidance values, architecture) are in the first code cell and are saved with every checkpoint.

---

## 6. Use the generator (teammates)

Attach the dataset `medsynth-generator` to your notebook, then:

```python
import sys; sys.path.append("/kaggle/input/medsynth-generator")
from medsynth_gen import make_sample_fn

sample_fn = make_sample_fn("/kaggle/input/medsynth-generator/ddpm_derma64_ema.pt")
x = sample_fn(label=3, n=100, w=2.0, seed=0)    # uint8 array, shape (100, 64, 64, 3)
```

- `label` is the class id (0 to 6), `w` the guidance scale, `seed` makes the output reproducible.
- Record `label`, `w`, `seed` and the checkpoint step for every generated image (the cahier requires this metadata).
- If the dataset path differs, list `/kaggle/input` to find it.

---

## 7. Conventions and rules (from the cahier des charges)

- The generator is trained on the real training split only; no synthetic image is ever added to validation or test.
- Filter thresholds, guidance and ratios are chosen on validation only; the test set is used once, for the final results.
- One common config, fixed seeds, outputs never silently overwritten.
- Report negative or null results honestly: the goal is a measured, reproducible conclusion, not necessarily a positive result.

---

## 8. Limitations

- Small model trained from scratch on 7,007 images (80 and 99 for the rare classes); images are blurry and less diverse than real ones.
- One generator training (one seed).
- Diversity measured only with a pixel distance so far; memorisation not yet analysed.
- Results on DermaMNIST do not show generalisation to other populations, devices or datasets.
- No expert (dermatologist) validation.

---

## 9. Data, licences and references

- DermaMNIST is part of MedMNIST and derived from HAM10000. **Check the licence of the data before redistributing it** (the MedMNIST page states it per dataset; DermaMNIST is, to my knowledge, non-commercial: verify).
- Yang et al., *MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023.
- Tschandl, Rosendahl, Kittler, *The HAM10000 dataset*, Scientific Data, 2018.
- Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.
- Ho, Salimans, *Classifier-Free Diffusion Guidance*, 2022.
- Song, Meng, Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021.

