How to get the app running:

////

**Quick check: Make sure you have python 3.11 installed onto your computer before getting started on this**

////

**Consumer Settings**

**Potato Mode
CPU / Chromebook-ish / old laptop
FP32, low batch, 128–192 resolution**

**Laptop Safe
FP32 or Auto, small batch, low workers**

**Normal GPU
Auto precision, medium batch**

**RTX 3060 12GB
FP16/Auto, batch 32, strong prefetch/cache**

Monster GPU
Higher batch, high cache, high resolution

////

### Install and launch on Windows

Extract the ZIP and open PowerShell in the folder containing `app.py`.
Use Python 3.11 and an isolated environment so the installed packages do not
affect your other projects.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe app.py
```

The default install does not guarantee NVIDIA CUDA support. For a compatible
NVIDIA GPU and driver, use the separate CUDA 12.6 environment instead:

```powershell
.\prepare_cuda_release.ps1 -PythonCommand (py -3.11 -c "import sys; print(sys.executable)")
.\.venv-apvd-cuda\Scripts\python.exe app.py
```

The requirements file pins the direct dependencies. These pins were smoke-tested
on Windows with Python 3.11; other operating systems and GPU configurations have
not been verified against this list.

Only load model checkpoints from sources you trust.
