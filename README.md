# Tennis Swing 3D Analysis

An AI-powered system for analyzing tennis swing videos using 3D pose estimation and reconstruction. This project provides automatic swing detection, 3D body reconstruction, and an interactive web-based viewer for detailed movement analysis.

## Features

- 🎾 **Automatic Swing Detection**: Detects tennis swing moments using pose velocity analysis
- 🎬 **Video Processing**: Extracts and processes video frames efficiently
- 🤖 **Pose Estimation**: Uses MediaPipe for accurate body keypoint tracking
- 🎨 **3D Reconstruction**: Generates 3D body models for swing analysis (SAM3D-compatible structure)
- 👥 **Multi-Person Support**: NEW! Detect, track, and reconstruct multiple people simultaneously
- 🌐 **Interactive Viewer**: Web-based 3D viewer with rotation, zoom, and frame navigation
- 📊 **Analysis Reports**: Detailed swing metrics including velocity, acceleration, and timing

## Architecture

```
Tennis Video → Frame Extraction → Pose Detection → Swing Detection
                                        ↓
                                  3D Reconstruction
                                        ↓
                              Interactive 3D Viewer
```

## Installation

### Prerequisites

- Python 3.8+
- Node.js 14+ (for web viewer)
- GPU with CUDA support (optional, for faster processing)

### Backend Setup

1. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

### Frontend Setup

1. **Navigate to frontend directory:**
```bash
cd viewer/frontend
```

2. **Install Node dependencies:**
```bash
npm install
```

3. **Build frontend (optional):**
```bash
npm run build
```

## Usage

### Command Line Analysis

Analyze a tennis video directly from command line:

```bash
python main.py path/to/tennis_video.mp4 --side right
```

**Options:**
- `--side`: Which arm to track (`left` or `right`, default: `right`)
- `--fps`: Target FPS for processing (default: video FPS)
- `--output-dir`: Custom output directory
- `--visualize-poses`: Generate pose visualization images
- `--multi-person`: Enable multi-person detection and reconstruction
- `--single-person`: Force single-person mode
- `--person-id`: In multi-person mode, analyze specific person ID

**Examples:**
```bash
# Single person analysis
python main.py example_swing.mp4 --side right --fps 30 --visualize-poses

# Multi-person analysis (automatically selects most prominent person)
python main.py doubles_match.mp4 --multi-person

# Analyze specific person in multi-person video
python main.py doubles_match.mp4 --multi-person --person-id 0
```

### Multi-Person Mode

For videos with multiple people (doubles, training sessions, etc.):

```bash
# Detect and track all people, analyze the most prominent one
python main.py video.mp4 --multi-person

# Analyze specific person
python main.py video.mp4 --multi-person --person-id 0
```

### Web-Based Analysis

1. **Start the backend API server:**
```bash
python viewer/app.py
```

The API will be available at `http://localhost:8000`

2. **Start the frontend (in development mode):**
```bash
cd viewer/frontend
npm start
```

The web interface will open at `http://localhost:3000`

3. **Upload and analyze:**
   - Open the web interface
   - Upload a tennis swing video
   - Select which arm to track
   - Click "Analyze Swing"
   - View 3D reconstruction and analysis

### API Documentation

Once the backend is running, visit `http://localhost:8000/docs` for interactive API documentation.

**Key Endpoints:**
- `POST /api/upload` - Upload video file
- `POST /api/analyze/{job_id}` - Start analysis
- `GET /api/status/{job_id}` - Check analysis status
- `GET /api/results/{job_id}` - Get analysis results
- `GET /api/models/{job_id}` - List 3D model files
- `GET /api/download/{job_id}/{filename}` - Download files

## Project Structure

```
tennis_single_player/
├── config.py                 # Configuration settings
├── video_processor.py        # Video frame extraction
├── pose_detector.py          # MediaPipe pose detection
├── swing_detector.py         # Swing moment detection
├── sam3d_reconstructor.py    # 3D reconstruction module
├── main.py                   # Main pipeline orchestration
├── requirements.txt          # Python dependencies
│
├── viewer/
│   ├── app.py               # FastAPI backend server
│   └── frontend/            # React frontend
│       ├── src/
│       │   ├── App.js
│       │   └── components/
│       │       ├── UploadSection.js
│       │       ├── Viewer3D.js
│       │       └── AnalysisPanel.js
│       └── package.json
│
├── data/                    # Input videos (create this)
├── outputs/                 # Analysis results
├── models/                  # Model weights
└── temp/                    # Temporary files
```

## Output Files

After analysis, the following files are generated in `outputs/<video_name>/`:

- **`meshes_3d/`**: 3D model files (GLB format) for each frame
- **`swing_frames/`**: Extracted video frames of the swing
- **`velocity_profile.png`**: Velocity analysis visualization
- **`analysis_report.json`**: Complete analysis results
- **`reconstruction_metadata.json`**: 3D reconstruction metadata

## 3D Reconstruction Notes

### SAM3D Integration

This project is structured to support Meta's SAM3D Body model. The current implementation provides:

1. **Compatible Interface**: The `SAM3DReconstructor` class provides a standardized interface for 3D reconstruction
2. **Placeholder Mode**: Uses pose-based placeholder meshes by default (works out of the box)
3. **Optional SAM3D Integration**: To use the real SAM3D Body model (recommended for full 3D reconstruction):
   
   **Quick Setup (Recommended):**
   ```bash
   python download_models.py
   ```
   
   This will automatically download the model weights (~2.7GB) and set up everything.
   
   **For detailed manual setup instructions, see [MODEL_SETUP.md](MODEL_SETUP.md)**
   
   **Note:** 
   - Model files are **NOT in the repository** (they're in `.gitignore` due to size)
   - Without SAM3D, the system uses placeholder mode (simple stick-figure meshes)
   - For full 3D body reconstruction, you must download the models (see `MODEL_SETUP.md`)

### Alternative Models

The architecture supports other 3D reconstruction models:
- HMR 2.0
- 4D-Humans
- PyMAF
- SMPL/SMPL-X based models

## Configuration

Edit `config.py` to customize:

```python
# Video processing
VIDEO_FPS = 30
FRAME_EXTRACTION_FPS = 30

# Swing detection
SWING_WINDOW_SECONDS = 1.0
SWING_MIN_VELOCITY = 2.0

# 3D reconstruction
IMAGE_SIZE = 512
RENDER_RESOLUTION = 1024

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000
```

## Best Practices for Videos

For optimal results:

✅ **Good Video Characteristics:**
- Side view of the player
- Clear visibility of the swinging arm
- Good lighting conditions
- 30+ FPS
- Stable camera (not shaking)
- Player is the main subject

❌ **Avoid:**
- Frontal views
- Occluded players
- Very low resolution
- Excessive motion blur
- Multiple players in frame

## Troubleshooting

### No poses detected
- Check video quality and visibility
- Ensure player is clearly visible
- Try reducing FPS for faster motion

### No swing detected
- Adjust `SWING_MIN_VELOCITY` in `config.py`
- Check that the correct arm is being tracked
- Visualize velocity profile to debug

### Memory issues
- Reduce `FRAME_EXTRACTION_FPS` to process fewer frames
- Process shorter video segments
- Use GPU if available

## Development

### Running Tests

```bash
# Test video processor
python video_processor.py path/to/video.mp4

# Test pose detector
python pose_detector.py path/to/video.mp4

# Test swing detector
python swing_detector.py path/to/video.mp4

# Test reconstructor
python sam3d_reconstructor.py path/to/video.mp4
```

### Adding Features

The modular architecture makes it easy to:
- Swap pose detection models
- Integrate different 3D reconstruction methods
- Add new analysis metrics
- Customize the web viewer

## Technical Details

### Pose Detection
- Uses MediaPipe Pose (33 landmarks)
- Tracks body keypoints in 2D + depth
- Calculates joint angles and positions

### Swing Detection Algorithm
1. Extract wrist positions from pose data
2. Calculate velocity magnitudes
3. Apply Savitzky-Golay smoothing
4. Detect velocity peaks
5. Extract time window around peak

### 3D Reconstruction
- Processes swing segment frames
- Generates 3D mesh for each frame
- Exports in GLB format (compatible with Three.js, Blender, Unity)

### Web Viewer
- Built with React + Three.js
- Real-time 3D rendering with WebGL
- Interactive controls (orbit, zoom, pan)
- Frame-by-frame navigation

## License

This project uses several open-source components:
- MediaPipe (Apache 2.0)
- Three.js (MIT)
- React (MIT)
- FastAPI (MIT)

SAM3D Body (when integrated) is licensed under Apache 2.0 by Meta.

## References

- **SAM3D**: https://sam3d.org/
- **MediaPipe Pose**: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
- **Three.js**: https://threejs.org/
- **React Three Fiber**: https://docs.pmnd.rs/react-three-fiber

## Contributing

Contributions are welcome! Areas for improvement:
- Integration with actual SAM3D Body model
- Support for more video formats
- Additional analysis metrics
- Mobile-friendly web viewer
- Batch processing multiple videos

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review API documentation at `/docs`
3. Check video quality requirements
4. Open an issue with detailed information

---

**Built for tennis players, coaches, and analysts who want deep insights into swing mechanics through 3D motion analysis.**


