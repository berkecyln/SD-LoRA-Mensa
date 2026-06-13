# SD-LoRA-Mensa

### Fine-tuning Stable Diffusion via LoRA for cafeteria food (MENSA) generation

**SD-LoRA-Mensa** fine-tunes **Stable Diffusion v1.4** with **Low-Rank Adaptation (LoRA)** to generate realistic, prompt-aligned images of university cafeteria (Mensa) dishes. Instead of retraining the whole model, we attach small LoRA adapters to the **UNet** and the **CLIP text encoder**, teach it a new concept token **`<mensafood>`**, and steer generation with negative prompts.

> The full poster is available at [Mensa-LoRA Poster](assets/Mensa-LoRA-Poster-Group18.pdf) for the one-page version.

Built for the SS25 Deep Learning Lab at the University of Freiburg by **Berke Ceylan, Uralp Ergin, and Dominika Matus**, supervised by Karim Farid and Leonhard Sommer.

<p align="center">
  <img src="assets/method-pipeline.png" alt="Training and inference pipeline" width="100%">
</p>

## Method

We train on roughly 200 food images, each paired with a text description and prefixed with the **`<mensafood>`** concept token so the text encoder can learn the domain as a single new word.

- **Base model:** Stable Diffusion v1.4 (`CompVis/stable-diffusion-v1-4`), frozen.
- **LoRA adapters:** injected into the UNet attention layers (image side) and the CLIP text encoder (text side), so both **how it looks** and **how it reads the prompt** adapt to the domain.
- **Concept token:** `<mensafood>` is added to the tokenizer and learned during training.
- **Negative prompts:** `fork, knife, spoon, napkin, text, watermark, person, hand` push the model away from clutter and table settings. They are applied for part of the steps with forced classifier-free guidance.
- **Data prep:** images are center-cropped to 512x512, German dish names are translated to English, and augmentation uses RandomFlip and ColorJitter.

Hyperparameters were tuned with **Optuna** using a **Hyperband pruner**. The final configuration:

| Setting | Value | | Setting | Value |
|---|---|---|---|---|
| Epochs | 50 | | LoRA rank | 4 |
| Batch size | 6 | | LoRA alpha | 64 |
| Learning rate | 6.2e-5 | | LoRA dropout | 0.1 |
| Weight decay | 0.001 | | Warm-up ratio | 0.2 |

At inference we run 50 denoising steps with a guidance scale of 3.5 or 7.5.

## Results

We evaluated with two metrics: **FID** (lower is better, measures image quality and realism) and **CLIP similarity** (higher is better, measures how well the image matches the prompt). Scores are averaged over five generated images per dish across four dishes.

<p align="center">
  <img src="assets/quantitative-results.png" alt="Quantitative results: FID vs CLIP and score tables" width="100%">
</p>

LoRA fine-tuning cuts mean FID from **300.5** (vanilla SD) down to **199.6**, and to **161.8** with duplicate data, while pushing CLIP similarity up to **0.295**. The scatter plot lays out the trade-off across nine experiments. The best overall recipe was SDv1.4 with a tuned prompt, negative prompt, concept token, and augmentation, without duplicated data.

<p align="center">
  <img src="assets/qualitative-results.png" alt="Qualitative results: generated dishes vs ground truth" width="75%">
</p>

Side by side with ground truth and vanilla SD, the fine-tuned model produces plated dishes that actually look like Mensa food. It also generalizes to prompts that were never in the training set (the unique meals at the bottom), which is the real payoff of teaching it the `<mensafood>` concept.

## Project layout

```
SD-LoRA-Mensa/
├── src/
│   ├── train_lora.py          # LoRA fine-tuning (UNet + CLIP text encoder)
│   ├── hyper_search.py        # Optuna hyperparameter search (Hyperband pruner)
│   ├── infer_lora.py          # Generate images with the fine-tuned model
│   ├── infer_vanilla_sd.py    # Baseline generation with plain SD
│   ├── calculate_fid.py       # FID scoring
│   └── clip_score.py          # CLIP similarity scoring
├── slurm_scripts/             # SLURM wrappers for each step
├── dataset.zip                # Food images + descriptions (Git LFS)
├── env.yaml                   # Conda env for CLIP scoring
└── requirements.txt           # Training/inference dependencies
```

## Getting started

### Dataset

Unzip the archive to get `dataset.csv` and the `images/` folder:

```bash
unzip dataset.zip
```

### Fine-tuning with LoRA

Retrain SDv1.4 with LoRA (update `ROOT_DIR` inside the script first):

```bash
sbatch slurm_scripts/slurm_train_lora.sh <exp-name> --inference
```

Pass the optional `--inference` flag to also generate images with a few default prompts once training finishes. Both the weights (`lora_weights/`) and the generated images (`outputs/`) land under `experiments/<exp-name>/`.

To run the hyperparameter search instead:

```bash
sbatch slurm_scripts/slurm_hyper_search.sh
```

### Inference

Generate with the fine-tuned model:

```bash
sbatch slurm_scripts/slurm_infer_lora.sh <exp-name> <prompt> <num-imgs>
```

- **exp-name:** the folder under `experiments/` that holds `lora_weights/`.
- **prompt:** a single prompt. If omitted, four default prompts are used.
- **num-imgs:** number of images to generate (default 3).

Generate the vanilla SD baseline:

```bash
sbatch slurm_scripts/slurm_infer_vanilla_sd.sh <out-dir> <prompt> <num-imgs>
```

`out-dir` is the folder under `experiments/` where an `outputs/` directory of generated images is created.

## Evaluation

### CLIP score

Create and activate the conda environment, then run the script:

```bash
conda env create -f env.yaml
conda activate clip_score

python src/clip_score.py \
  --token-emb <token-emb> \
  --experiment <exp-name> \
  --token-name "<token-name>"
```

- **token-emb:** path to `token_emb.pt` under `experiments/<exp-name>/lora_weights/best/`.
- **exp-name:** folder containing `lora_weights/` and `outputs/`.
- **token-name:** the concept token used for retraining.

Scores are written to `clip_score.csv` under `eval/`. For vanilla SD use the base model token embedding; for the "no token" experiment, drop the `--token-emb` and `--token-name` arguments.

### FID score

Put all images under the folders indicated in `calculate_fid.sh`, then run:

```bash
sbatch slurm_scripts/calculate_fid.sh
```

Results are saved to `fid_results.txt`.

