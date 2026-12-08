# Spot the Fake — Demo

Use Python 3.11 or 3.12 on Windows. Extract the ZIP, open PowerShell in the extracted folder, and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy the four GenImage seed-42 checkpoints into `checkpoints/genimage/{cnn,resnet,clip_cached,resnet_aug}/42/best.pt`, retaining the folder hierarchy. Alternatively set `$env:SPOT_RESULTS` to the absolute path of the extracted results directory containing `genimage`.

```powershell
.\.venv\Scripts\python.exe demo.py
```

Open the local URL printed in the terminal (usually http://127.0.0.1:7860). Upload an image, select detectors, choose JPEG quality, and click Analyze and compare. CLIP downloads the original OpenAI pretrained encoder on first use; the other detectors need only their saved checkpoints. Internet is required for initial dependency installation and CLIP weight download. CPU CLIP uses float32, so scores may differ slightly from GPU mixed-precision experiments.

Use only trusted checkpoints. This is a research prototype, not proof of authenticity. The supplied source was syntax-checked, but end-to-end inference requires the user's GenImage checkpoints and installed dependencies.
