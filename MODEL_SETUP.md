# Model Setup Instructions

## Overview

This project requires SAM3D Body model weights for full 3D reconstruction. These files are **NOT included in the repository** (they're in `.gitignore`) because they are large (~2.7GB total). You need to download them after cloning the repository.

**Note:** The code will work in "placeholder mode" without these files, but will only generate simple stick-figure meshes. For full 3D body reconstruction, you must download the models.

## Quick Setup (Recommended)

The easiest way to set up the models is using the provided script:

```bash
python download_models.py
```

This script will:
- ✅ Automatically download the SAM3D Body model weights (~2GB)
- ✅ Download the MHR hand refinement model (~664MB, optional)
- ✅ Clone the SAM3D Body repository
- ✅ Set up everything in the correct locations

**Requirements:**
- Python with `huggingface-hub` (will be installed automatically if missing)
- Git (for cloning the repository)
- ~3GB of free disk space

## Manual Setup

If you prefer to set up manually or the script doesn't work:

### Step 1: Download Model Weights

**Option A: Using HuggingFace Hub (Python)**
```bash
# Install huggingface-hub
pip install huggingface-hub

# Create directory structure
mkdir -p models/sam3d_body/assets

# Download models
python -c "
from huggingface_hub import hf_hub_download

# Download main model (~2GB)
model_path = hf_hub_download(
    repo_id='facebook/sam-3d-body-dinov3',
    filename='model.ckpt',
    local_dir='models/sam3d_body'
)
print(f'Downloaded: {model_path}')

# Download MHR model (~664MB, optional)
try:
    mhr_path = hf_hub_download(
        repo_id='facebook/sam-3d-body-dinov3',
        filename='assets/mhr_model.pt',
        local_dir='models/sam3d_body'
    )
    print(f'Downloaded: {mhr_path}')
except:
    print('MHR model not available (hand refinement will be disabled)')
"
```

**Option B: Manual Download**
1. Visit: https://huggingface.co/facebook/sam-3d-body-dinov3
2. Download `model.ckpt` (~2GB)
   - Save to: `models/sam3d_body/model.ckpt`
3. (Optional) Download `assets/mhr_model.pt` (~664MB)
   - Save to: `models/sam3d_body/assets/mhr_model.pt`

### Step 2: Clone SAM3D Repository

```bash
git clone https://github.com/facebookresearch/sam-3d-body.git sam3d_repo
```

## Expected File Structure

After setup, your repository should have:

```
tennis_single_player/
├── models/
│   └── sam3d_body/
│       ├── model.ckpt          # ✅ Main model (~2GB) - YOU NEED TO DOWNLOAD
│       ├── model_config.yaml   # ✅ Already in repo
│       └── assets/
│           └── mhr_model.pt    # ✅ Optional hand model (~664MB) - YOU NEED TO DOWNLOAD
│
└── sam3d_repo/                 # ✅ SAM3D repository - YOU NEED TO CLONE
    ├── sam_3d_body/
    ├── tools/
    └── ...
```

**Note:** Files marked with ✅ are tracked in git. Files you need to download are NOT in the repository (they're in `.gitignore`).

## Verification

After setup, verify everything works:

```bash
python -c "
from sam3d_reconstructor import SAM3DReconstructor
from pathlib import Path

r = SAM3DReconstructor()
print('Checking setup...')
print(f'  Model exists: {r.model_path.exists()}')
print(f'  SAM3D repo exists: {Path(\"sam3d_repo\").exists()}')

if r.model_path.exists() and Path('sam3d_repo').exists():
    print('\\n✓ All files present!')
    r.initialize_model()
    print(f'  Model initialized: {r.is_initialized}')
    if r.is_initialized:
        print('\\n🎉 Setup complete! Full 3D reconstruction is ready.')
    else:
        print('\\n⚠ Model files present but initialization failed. Check logs above.')
else:
    print('\\n⚠ Missing files. Run: python download_models.py')
"
```

## What's Ignored by Git

The following files/directories are in `.gitignore` and will NOT be committed:

- `models/**/*.ckpt` - Model checkpoints
- `models/**/*.pt` - PyTorch model files
- `models/**/*.pth` - PyTorch model files
- `models/**/.cache/` - HuggingFace cache
- `sam3d_repo/` - SAM3D repository (users clone separately)

**Why?** These files are:
- Very large (~2.7GB total)
- Can be downloaded automatically
- Should not be in version control

## Troubleshooting

### "Model not found" error
- Make sure `models/sam3d_body/model.ckpt` exists
- Run `python download_models.py` to download it

### "SAM3D repository not found" error
- Make sure `sam3d_repo/` directory exists
- Run `git clone https://github.com/facebookresearch/sam-3d-body.git sam3d_repo`

### Placeholder mode only
- If you see "Using placeholder" messages, the models aren't set up
- Check that both the model file AND sam3d_repo exist
- Verify with the verification script above

### Download fails
- Check your internet connection
- Ensure you have enough disk space (~3GB)
- Try manual download from HuggingFace website
- Check HuggingFace authentication if needed

## File Sizes

- `model.ckpt`: ~2.0 GB
- `mhr_model.pt`: ~664 MB
- `sam3d_repo/`: ~46 MB
- **Total**: ~2.7 GB

## Next Steps

After setup:
1. Restart your API server if it's running
2. Test with a video: `python main.py path/to/video.mp4`
3. Or use the web interface to upload and analyze videos

The system will automatically use the full SAM3D model when available, or fall back to placeholder mode if not.
