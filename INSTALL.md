# Installation Guide

This guide covers installation using both **Conda** (recommended) and **venv** (Python virtualenv).

## Prerequisites

- **Python 3.8+** (3.10 recommended)
- **Node.js 14+** (for web viewer)
- **CUDA 11.8+** (optional, for GPU acceleration)

## Option 1: Conda Installation (Recommended)

Conda provides better dependency management and easier GPU setup.

### Step 1: Install Conda

If you don't have Conda installed:

**Miniconda (Lightweight):**
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

**Or use Anaconda (Full distribution):**
Download from: https://www.anaconda.com/download

### Step 2: Create Environment

```bash
# Automated setup (recommended)
chmod +x setup_conda.sh
./setup_conda.sh
```

**Or manually:**

```bash
# Create environment from file
conda env create -f environment.yml

# Activate environment
conda activate tennis-3d-analysis

# Install frontend dependencies
cd viewer/frontend
npm install
cd ../..
```

### Step 3: Verify Installation

```bash
# Activate environment
conda activate tennis-3d-analysis

# Test with a sample video
python main.py path/to/video.mp4
```

### Managing Conda Environment

**Update environment:**
```bash
conda env update -f environment.yml --prune
```

**Deactivate:**
```bash
conda deactivate
```

**Remove environment:**
```bash
conda env remove -n tennis-3d-analysis
```

**List environments:**
```bash
conda env list
```

**Export environment:**
```bash
conda env export > environment_backup.yml
```

---

## Option 2: Venv Installation

Standard Python virtual environment installation.

### Step 1: Create Virtual Environment

```bash
# Automated setup (recommended)
chmod +x setup.sh
./setup.sh
```

**Or manually:**

```bash
# Create virtual environment
python3 -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

# Install frontend
cd viewer/frontend
npm install
cd ../..
```

### Step 2: Verify Installation

```bash
# Activate environment
source venv/bin/activate

# Test with a sample video
python main.py path/to/video.mp4
```

### Managing Venv Environment

**Deactivate:**
```bash
deactivate
```

**Remove environment:**
```bash
rm -rf venv
```

**Update packages:**
```bash
pip install --upgrade -r requirements.txt
```

---

## GPU Setup (Optional)

### For Conda

**CUDA 11.8:**
```bash
conda install pytorch torchvision cudatoolkit=11.8 -c pytorch
```

**CUDA 12.1:**
```bash
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
```

**CPU-only:**
```bash
conda install pytorch torchvision cpuonly -c pytorch
```

### For Venv

**CUDA 11.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**CPU-only:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Verify GPU

```python
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Frontend Setup (Detailed)

The web viewer requires Node.js and React.

### Install Node.js

**Ubuntu/Debian:**
```bash
curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
sudo apt-get install -y nodejs
```

**macOS:**
```bash
brew install node
```

**Windows:**
Download from: https://nodejs.org/

### Install Frontend Dependencies

```bash
cd viewer/frontend
npm install
```

### Build for Production (Optional)

```bash
npm run build
# Creates optimized build in build/ directory
```

---

## System-Specific Instructions

### Ubuntu/Debian

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install -y python3-dev python3-pip nodejs npm

# Install OpenGL dependencies (for pyrender)
sudo apt-get install -y libgl1-mesa-glx libegl1-mesa libglib2.0-0

# Then follow Conda or Venv installation above
```

### macOS

```bash
# Install Homebrew if not installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install dependencies
brew install python node

# Then follow Conda or Venv installation above
```

### Windows

1. Install Python from: https://www.python.org/downloads/
2. Install Node.js from: https://nodejs.org/
3. Install Visual C++ Build Tools (for some packages)
4. Open PowerShell as Administrator and run:

```powershell
# Set execution policy
Set-ExecutionPolicy RemoteSigned

# Create and activate venv
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Install frontend
cd viewer\frontend
npm install
cd ..\..
```

---

## Troubleshooting

### "conda: command not found"

Add conda to PATH:
```bash
export PATH="$HOME/miniconda3/bin:$PATH"
# Or add to ~/.bashrc for permanent effect
```

### "pip: No module named pip"

```bash
# For venv
python -m ensurepip --upgrade

# For conda
conda install pip
```

### MediaPipe Installation Issues

MediaPipe might have platform-specific issues:

```bash
# Try this if regular install fails
pip install mediapipe --no-deps
pip install opencv-python numpy pillow
```

### PyRender OpenGL Issues (Linux)

```bash
# Install mesa
sudo apt-get install -y freeglut3-dev libglew-dev

# Use osmesa backend
export PYOPENGL_PLATFORM=osmesa
```

### Node Modules Issues

```bash
# Clear cache and reinstall
cd viewer/frontend
rm -rf node_modules package-lock.json
npm cache clean --force
npm install
```

---

## Verification Checklist

After installation, verify everything works:

```bash
# ✓ Python environment
python --version

# ✓ Key packages
python -c "import cv2, mediapipe, torch, trimesh; print('All imports OK')"

# ✓ CUDA (if using GPU)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# ✓ Node.js
node --version

# ✓ Frontend dependencies
cd viewer/frontend && npm list --depth=0
```

All should complete without errors.

---

## Quick Comparison: Conda vs Venv

| Feature | Conda | Venv |
|---------|-------|------|
| Setup Complexity | Easy | Easy |
| Dependency Management | Excellent | Good |
| GPU Setup | Easier | Manual |
| Disk Space | ~3GB | ~1GB |
| Speed | Slower install | Faster install |
| Reproducibility | Better | Good |
| Recommendation | Recommended for ML | Good for lightweight |

---

## Next Steps

After successful installation:

1. ✅ Read [QUICKSTART.md](QUICKSTART.md) for first analysis
2. ✅ See [README.md](README.md) for detailed documentation
3. ✅ Review [SAM3D_INTEGRATION.md](SAM3D_INTEGRATION.md) for SAM3D setup
4. ✅ Run `python main.py --help` for command-line options

---

## Getting Help

- **Installation issues**: Check troubleshooting section above
- **Runtime errors**: Check error messages and verify all dependencies are installed
- **Package conflicts**: Try creating a fresh environment
- **GPU issues**: Verify CUDA installation with `nvidia-smi`

For dependency version conflicts, check:
- `environment.yml` (conda)
- `requirements.txt` (pip)






