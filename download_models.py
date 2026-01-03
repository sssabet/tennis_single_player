#!/usr/bin/env python3
"""
Script to download SAM3D Body model weights and repository
"""
import os
import sys
from pathlib import Path
import subprocess

def check_huggingface_hub():
    """Check if huggingface_hub is installed"""
    try:
        import huggingface_hub
        return True
    except ImportError:
        return False

def download_with_huggingface():
    """Download models using huggingface_hub"""
    from huggingface_hub import hf_hub_download
    
    print("Downloading SAM3D Body model from HuggingFace...")
    
    # Create directories
    model_dir = Path("models/sam3d_body")
    assets_dir = model_dir / "assets"
    model_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Download main model
        print("  Downloading model.ckpt (~2GB, this may take a while)...")
        model_path = hf_hub_download(
            repo_id='facebook/sam-3d-body-dinov3',
            filename='model.ckpt',
            local_dir=str(model_dir),
            local_dir_use_symlinks=False
        )
        print(f"  ✓ Downloaded model to: {model_path}")
        
        # Download MHR model (optional)
        try:
            print("  Downloading mhr_model.pt (optional, for hand refinement)...")
            mhr_path = hf_hub_download(
                repo_id='facebook/sam-3d-body-dinov3',
                filename='assets/mhr_model.pt',
                local_dir=str(model_dir),
                local_dir_use_symlinks=False
            )
            print(f"  ✓ Downloaded MHR model to: {mhr_path}")
        except Exception as e:
            print(f"  ⚠ MHR model not available: {e}")
            print("  (Hand refinement will be disabled, but model will still work)")
        
        return True
    except Exception as e:
        print(f"  ✗ Download failed: {e}")
        return False

def clone_sam3d_repo():
    """Clone SAM3D Body repository"""
    if Path("sam3d_repo").exists():
        print("sam3d_repo already exists, skipping clone")
        return True
    
    print("\nCloning SAM3D Body repository...")
    try:
        result = subprocess.run(
            ["git", "clone", "https://github.com/facebookresearch/sam-3d-body.git", "sam3d_repo"],
            check=True,
            capture_output=True,
            text=True
        )
        print("  ✓ Cloned SAM3D Body repository")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Failed to clone repository: {e}")
        print(f"  Error output: {e.stderr}")
        return False
    except FileNotFoundError:
        print("  ✗ Git not found. Please install git or clone manually:")
        print("    git clone https://github.com/facebookresearch/sam-3d-body.git sam3d_repo")
        return False

def main():
    print("=" * 60)
    print("SAM3D Body Model Setup")
    print("=" * 60)
    print()
    
    # Check if models already exist
    model_path = Path("models/sam3d_body/model.ckpt")
    if model_path.exists():
        print(f"✓ Model already exists at: {model_path}")
        print("  To re-download, delete it first.")
        download_models = False
    else:
        download_models = True
    
    # Download models
    if download_models:
        if check_huggingface_hub():
            success = download_with_huggingface()
            if not success:
                print("\n⚠ Automatic download failed.")
                print("Please download manually from:")
                print("  https://huggingface.co/facebook/sam-3d-body-dinov3")
                print("\nPlace files in:")
                print("  models/sam3d_body/model.ckpt")
                print("  models/sam3d_body/assets/mhr_model.pt (optional)")
        else:
            print("huggingface_hub not installed.")
            print("Installing huggingface_hub...")
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "huggingface-hub"], check=True)
                print("✓ Installed huggingface_hub")
                download_with_huggingface()
            except Exception as e:
                print(f"✗ Failed to install huggingface_hub: {e}")
                print("\nPlease install manually:")
                print("  pip install huggingface-hub")
                print("\nOr download models manually from:")
                print("  https://huggingface.co/facebook/sam-3d-body-dinov3")
    
    # Clone repository
    clone_sam3d_repo()
    
    print("\n" + "=" * 60)
    print("Setup Complete!")
    print("=" * 60)
    print("\nTo verify installation, run:")
    print("  python -c \"from sam3d_reconstructor import SAM3DReconstructor; r = SAM3DReconstructor(); r.initialize_model(); print('Model ready:', r.is_initialized)\"")

if __name__ == "__main__":
    main()







