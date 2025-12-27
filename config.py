"""
Configuration file for Tennis Swing 3D Analysis
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
TEMP_DIR = PROJECT_ROOT / "temp"

# Create directories if they don't exist
for directory in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, TEMP_DIR]:
    directory.mkdir(exist_ok=True)

# Video processing settings
VIDEO_FPS = 30  # Frames per second for extraction
FRAME_EXTRACTION_FPS = 30  # Can be lower for faster processing

# Pose detection settings
POSE_CONFIDENCE_THRESHOLD = 0.5
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Swing detection settings
SWING_WINDOW_SECONDS = 1.0  # Extract 1 second around detected swing
SWING_PRE_BUFFER_SECONDS = 0.5  # Time before swing peak
SWING_POST_BUFFER_SECONDS = 0.5  # Time after swing peak
VELOCITY_THRESHOLD = 0.5  # Threshold for detecting significant movement
SWING_MIN_VELOCITY = 2.0  # Minimum velocity to consider as swing

# 3D reconstruction settings
IMAGE_SIZE = 512  # Input image size for reconstruction model
RENDER_RESOLUTION = 1024  # Resolution for 3D rendering

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000
UPLOAD_MAX_SIZE = 500 * 1024 * 1024  # 500 MB

# Model paths (will be downloaded if not present)
SMPL_MODEL_PATH = MODELS_DIR / "smpl"
RECONSTRUCTION_MODEL_PATH = MODELS_DIR / "reconstruction"

# Multi-person settings
ENABLE_MULTI_PERSON = True  # Enable multi-person detection and reconstruction
MAX_PERSONS = 5  # Maximum number of people to track
MIN_PERSON_CONFIDENCE = 0.5  # Minimum confidence for person detection
IOU_TRACKING_THRESHOLD = 0.3  # IoU threshold for person tracking across frames


