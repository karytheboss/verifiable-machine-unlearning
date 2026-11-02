# Running the project

Use Python 3.12. Extract the ZIP, open the extracted folder in VS Code, and
open a terminal in that folder.

## Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python -m streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`. Stop the app with `Ctrl+C`.

The local CPU app supports requests, permissions, review, lineage, audit and
saved results. Live Stable Diffusion generation needs the Colab T4 setup below.

## Full live demo with image generation

1. Copy the shared `original_lora_balanced_v2` folder into your own Google
   Drive at `MyDrive/verifiable-unlearning/checkpoints/original_lora_balanced_v2/`.
2. Open `notebooks/26_final_live_demo.ipynb` in Google Colab.
3. Select a **T4 GPU** runtime.
4. Add a Colab secret named `GITHUB_TOKEN` with read access to the private
   `karytheboss/verifiable-machine-unlearning` repository, and enable notebook access.
5. Run Steps **1, 2 and 3**. Step 3 prints the live app link and asks for a
   password of at least 12 characters.

The ZIP intentionally excludes datasets, model weights, tokens, virtual
environments and generated images. Demo activation is marked **UNVERIFIED**;
the project does not claim complete concept removal.

## Optional checks

```powershell
.\.venv\Scripts\python.exe scripts/run_cpu_smoke.py
```

If port 8501 is busy, add `--server.port 8502` to the Streamlit command.
