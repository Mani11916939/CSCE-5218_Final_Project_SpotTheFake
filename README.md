# Spot the Fake: Can AI-Image Detectors Survive New Generators and Social-Media Compression?

This project investigates how well AI-generated image detectors generalize to unseen image generators and how their predictions change under image compression and other degradations. It is a binary classification task: real images are labeled 0 and generated images are labeled 1.

## Repository structure

```text
SpotTheFake/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/       # Experimental settings (reference records)
├── src/           # Data processing, training, evaluation and analysis
├── notebooks/
│   ├── spotthefake-cifake.ipynb
│   └── spotthefake-genimage.ipynb
├── demo/          # Gradio inference application
└── results/       # Experimental tables and visualizations
```

The JSON files in `configs/` document experiment settings; the Python scripts use command-line arguments rather than automatically loading these files.

## Execution environment

Kaggle is the recommended environment because the original experiments were performed there. Use a GPU accelerator, enable internet access, and allow sufficient working storage for model weights, datasets and intermediate results. The prepared GenImage dataset alone is approximately 12 GB. Full experiments may require multiple sessions. The original notebooks are development notebooks containing smoke tests, full experiments, recovery sections and backup operations; they are not intended to be executed using Run All from a fresh session.

## Dataset and source-code access

The following Kaggle resources have been made public by the project author:

| Resource | Purpose |
| --- | --- |
| [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | Original CIFAKE images |
| [Spot The Fake Code](https://www.kaggle.com/datasets/manikantachiranjeevi/spot-the-fake-code) | Python scripts used by the notebooks |
| [Spot The Fake GenImage Data](https://www.kaggle.com/datasets/manikantachiranjeevi/spot-the-fake-genimage-data) | Prepared images and manifest |
| [Spot The Fake GenImage Results](https://www.kaggle.com/datasets/manikantachiranjeevi/spot-the-fake-genimage-results) | Saved checkpoints, embeddings and experiment outputs |

Original GenImage source: [official repository](https://github.com/GenImage-Dataset/GenImage). 

## Running on Kaggle

1. Download the desired notebook from `notebooks/` in this repository.
2. Create a new Kaggle notebook and import the downloaded `.ipynb` file.
3. Use Add Input to attach the datasets listed for the experiment below.
4. Enable GPU acceleration and internet access in notebook settings.
5. Execute the relevant cells sequentially as described below. Cell numbers are one-based positions in the submitted notebooks, including Markdown and empty cells, not execution counts.

The notebooks search `/kaggle/input` for a directory containing `data.py`, `models.py` and `run.py` and copy the source files to `/kaggle/working/spot_the_fake`. They configure the Python import path and working directory automatically. The GitHub `src/` folder is not downloaded automatically; the attached code dataset supplies these scripts. Attach only one copy of the source dataset and use the version corresponding to the submitted code.

Kaggle normally provides PyTorch, Torchvision, NumPy, pandas and scikit-learn. The notebooks install OpenCLIP and Grad-CAM. If additional packages are missing, install them using the repository's `requirements.txt` or the corresponding package names. Internet access is needed for pretrained weights.

## CIFAKE experiments

Notebook: `notebooks/spotthefake-cifake.ipynb`.

Attach CIFAKE and Spot The Fake Code. The CIFAKE root must contain `train/REAL`, `train/FAKE`, `test/REAL` and `test/FAKE`.

- **Smoke test:** execute cells 2–11 with `SMOKE = True` in cell 6. This prepares a small subset and trains the primary models for one epoch. Outputs are written to `outputs_smoke/`. The smoke test uses the original online CLIP implementation, not the final cached experiment.
- **Full experiment:** execute setup cells 2–5, then cell 24 to create the full manifest and hash cache. Execute cells 26–32 to validate the manifest and run majority, SVM and CNN. Cells 33–34 summarize/export those results. Cells 35–38 run and summarize ResNet. Cell 39 runs the cached CLIP experiment. The pilot section (cells 17–22) is optional and is not needed for the final full experiment.
- Full outputs are under `/kaggle/working/spot_the_fake/outputs_full/`. Preserve the manifest and checkpoints before ending the session. Do not mix smoke, pilot and full results.

Expected full dataset after duplicate filtering and balancing:

| Split | Images |
| --- | ---: |
| Train | 86,952 |
| Validation | 9,668 |
| Test | 19,092 |
| Total | 115,712 |

The official CIFAKE test split is retained except for duplicate filtering; validation is derived from the official training split.

## GenImage experiments

Notebook: `notebooks/spotthefake-genimage.ipynb`.

Attach Spot The Fake Code and Spot The Fake GenImage Data. Also attach Spot The Fake GenImage Results when recovering checkpoints or reproducing evaluation from saved models.

| Generator | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Stable Diffusion 1.4 (`sd14`) | 7,000 | 1,000 | 2,000 |
| Midjourney | 0 | 0 | 9,998 |
| BigGAN | 0 | 0 | 10,000 |
| ADM | 0 | 0 | 10,000 |
| Total | 7,000 | 1,000 | 31,998 |

All groups are balanced between real and fake images. Training and validation use only SD1.4; the other generators are held out for testing. Exact decoded-image hashes are used to check split isolation.

### Recommended: restore existing experiments

With all three project datasets attached, execute cells 54–60. These locate the prepared data and results, copy source and saved outputs into working storage, reconstruct image paths from `relative_path`, verify checkpoints and check dataset integrity. The manifest should contain 39,998 images and no missing paths.

For the later experiment recovery section, cells 115–124 restore the data, results, scripts and experiment settings. Use this section in a fresh session rather than copying stale results over newer working outputs. The restored results must contain the checkpoints and caches required by the chosen experiment.

### Train from scratch using the prepared dataset

To avoid downloading GenImage again, run this setup cell in a fresh notebook with the code and prepared data attached:

```python
from pathlib import Path
import os, sys, shutil, subprocess
import pandas as pd

INPUT = Path('/kaggle/input')
PROJECT_ROOT = Path('/kaggle/working/spot_the_fake')
source = next(p.parent for p in INPUT.rglob('data.py')
              if (p.parent / 'models.py').exists()
              and (p.parent / 'run.py').exists())
shutil.copytree(source, PROJECT_ROOT, dirs_exist_ok=True)
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
DATA_ROOT = next(p.parent for p in INPUT.rglob('genimage.csv')
                 if (p.parent / 'images').is_dir())
OUT = PROJECT_ROOT / 'outputs_genimage'
OUT.mkdir(exist_ok=True)
MANIFEST = OUT / 'genimage.csv'
df = pd.read_csv(DATA_ROOT / 'genimage.csv')
df['path'] = df['relative_path'].map(lambda p: str(DATA_ROOT / p))
assert len(df) == 39998
assert df['path'].map(os.path.isfile).all()
df.to_csv(MANIFEST, index=False)
```

Install additional dependencies using `%pip install -q open_clip_torch grad-cam`. Then train the four non-CLIP baselines:

```python
for model in ['majority', 'svm', 'cnn', 'resnet']:
    subprocess.run([sys.executable, '-u', 'run.py',
                    '--dataset', 'genimage', '--manifest', str(MANIFEST),
                    '--model', model, '--seed', '42', '--epochs', '10',
                    '--batch', '32', '--lr', '0.0001', '--workers', '0',
                    '--output', str(OUT)], check=True)
subprocess.run([sys.executable, 'report.py', '--output', str(OUT)], check=True)
```

For the original cached CLIP experiment, use cells 62–79 after setting up the manifest and installing dependencies. These extract embeddings, train the linear classifier, evaluate all generators and merge the results. The acquisition and recovery history in cells 1–53 is retained for reference; it is not necessary when using the prepared dataset.

### Robustness and additional experiments

After restoring or training the required checkpoints, run the following commands in a Kaggle code cell. They use the variables defined in the setup or recovery section and avoid the original account-specific backup calls.

```python
import sys, subprocess

def execute(script, *args):
    subprocess.run([sys.executable, '-u', str(PROJECT_ROOT / script),
                    *map(str, args)], cwd=PROJECT_ROOT, check=True)

# JPEG evaluation of existing checkpoints (no retraining)
execute('robustness.py', '--manifest', MANIFEST, '--output', OUT,
        '--model', 'resnet', '--suite', 'jpeg', '--generator', 'all',
        '--seed', 42, '--batch', 32, '--workers', 0)
```

Repeat with `majority`, `svm`, `cnn` and `clip_cached`. Use `--suite other` for blur, resizing and simulated screenshots. A shorter evaluation can use `--generator sd14` instead of `all`.

```python
# Compression-aware training and pretraining/format ablations
for model in ['resnet_aug', 'resnet_random', 'resnet_frozen', 'resnet_format']:
    execute('train_extended.py', '--manifest', MANIFEST, '--output', OUT,
            '--model', model, '--seed', 42, '--epochs', 10,
            '--batch', 32, '--lr', 0.0001)
    execute('robustness_extended.py', '--manifest', MANIFEST, '--output', OUT,
            '--model', model, '--suite', 'jpeg', '--generator', 'all',
            '--seed', 42, '--batch', 32, '--workers', 0)
```

For JPEG Q95 format controls, use `robustness_extended.py` with `--suite format` for the five primary models and the format-trained ResNet. For additional CNN and ResNet runs, use `train_extended.py` with seeds 123 and 2026. For additional CLIP runs, use `train_clip_seeds.py` after generating or restoring the embedding cache:

```python
for seed in [123, 2026]:
    execute('train_clip_seeds.py', '--manifest', MANIFEST, '--output', OUT,
            '--seed', seed, '--epochs', 10, '--batch', 32, '--lr', 0.0001)

execute('analyze_remaining.py', '--output', OUT)
execute('error_analysis.py', '--output', OUT, '--manifest', MANIFEST)
```

The original notebook contains JPEG evaluation in cells 83–113 and additional experiments in cells 114–147. These sections include backup calls and a resumable task manager; the direct script commands above are preferable for users who do not configure their own backup dataset. Some original extended scripts require CUDA. Do not rerun `report.py` after manually merging cached CLIP results without checking that the merged results are retained.

### Saving and resuming

Kaggle working storage is temporary. Download outputs or save them to your own authorized storage before ending a session. The original backup cells use `KAGGLE_USERNAME` and `KAGGLE_KEY` from Kaggle Secrets and attempt to version a results dataset owned by the executing account. Public read access does not grant permission to update the author's dataset. Skip these backup operations and use the direct commands above, or configure your own credentials and an existing writable destination dataset. Never include credentials in GitHub or notebook outputs. The automated task manager calls the backup function internally and cannot be run unchanged without a valid backup destination.

## Models and experimental settings

- Majority baseline (ties predict real).
- Calibrated linear SVM using radial FFT and high-pass residual features.
- Custom four-block convolutional neural network.
- ImageNet-pretrained ResNet-50 with full fine-tuning, random initialization and frozen-encoder controls.
- Frozen OpenAI CLIP ViT-B/16 encoder with a trained linear classifier on normalized 512-dimensional embeddings.

Primary deep-learning experiments use seed 42, 10 epochs, batch size 32, AdamW, learning rate 0.0001 and binary cross-entropy with logits. The best checkpoint is selected using validation accuracy. Predictions use a fixed fake-score threshold of 0.5. Additional GenImage seeds are 123 and 2026 for CNN, ResNet and cached CLIP. CIFAKE CNN uses native 32×32 inputs; GenImage and pretrained models use 224×224 inputs with the appropriate normalization.

Robustness tests use JPEG qualities 75, 50, 25 and 10; Gaussian blur radii 0.5, 1, 2 and 3; resize scales 0.75, 0.5 and 0.25; and a simulated screenshot (half-resolution resizing followed by JPEG Q50). JPEG Q95 is used for format-standardization controls. Degradations are applied before model preprocessing. Compression-aware training is evaluated separately.

## Results

The `results/` folder contains consolidated evaluation tables, robustness results and analysis plots. Metrics include accuracy, precision, recall, F1, AUROC and the difference between seen-generator accuracy and mean unseen-generator accuracy. Multi-seed results report mean and sample standard deviation where available. See `results/final_analysis/` for ablations and compression-aware training comparisons. Not all planned non-JPEG degradation experiments were completed; missing results should not be interpreted as zero scores.

## Local demonstration

The Gradio demo compares original and JPEG-compressed images using six detectors. From the repository root on Windows:

```powershell
cd demo
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install joblib scikit-learn
```

Download the saved GenImage results from the public Kaggle results dataset and extract the required seed-42 model files into this structure (or point `SPOT_RESULTS` to the extracted results root containing `genimage/`):

```text
demo/checkpoints/genimage/
├── svm/42/model.joblib
├── cnn/42/best.pt
├── resnet/42/best.pt
├── clip_cached/42/best.pt
└── resnet_aug/42/best.pt
```

The majority baseline needs no checkpoint. Only load trusted model artifacts. Launch:

```powershell
.\.venv\Scripts\python.exe demo.py
```

Open the local URL printed by Gradio, upload an image, select detectors and JPEG quality, and analyze the image. Internet access is needed on first use for CLIP pretrained weights. CPU inference is supported, but CLIP scores may differ slightly from GPU mixed-precision results.
