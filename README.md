# Tennis Swing 3D Analysis

An AI-powered system for analyzing tennis swing videos using 3D pose estimation and reconstruction. This project provides automatic swing detection, 3D body reconstruction, and an interactive web-based viewer for detailed movement analysis.

## Features

- 🎾 **Swing Detection**: Detects tennis swing moments using pose velocity analysis
- 🤖 **Pose Estimation**: Uses MediaPipe for accurate body keypoint tracking
- 🎨 **3D Reconstruction**: Generates 3D body models for swing analysis (SAM3D-compatible structure)
- 🌐 **Interactive Viewer**: Web-based 3D viewer with rotation, zoom, and frame navigation

<img width="1338" height="584" alt="image" src="https://github.com/user-attachments/assets/ac1ef286-b5ff-4a7b-8a11-08bc6b4b0388" />

## Architecture

```
Tennis Video → Frame Extraction → Pose Detection → Swing Detection
                                        ↓
                                  3D Reconstruction
                                        ↓
                              Interactive 3D Viewer
```

## Installation

### Backend Setup


 **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

### Frontend Setup

**Navigate to frontend directory:**
```bash
cd viewer/frontend
```

**Install Node dependencies:**
```bash
npm install
```

3. **Build frontend (optional):**
```bash
npm run build
```

**Examples:**
```bash
# Single person analysis
python main.py example_swing.mp4 --side right --fps 30 --visualize-poses

# Multi-person analysis (automatically selects most prominent person)
python main.py doubles_match.mp4 --multi-person

# Analyze specific person in multi-person video
python main.py doubles_match.mp4 --multi-person --person-id 0
```

## 3D Reconstruction Notes

### SAM3D Integration

This project is structured to support Meta's SAM3D Body model. 
   **Quick Setup:**
   ```bash
   python download_models.py
   ```
   
   This will automatically download the model weights (~2.7GB) and set up everything.

### Alternative Models

The architecture supports other 3D reconstruction models:
- HMR 2.0
- 4D-Humans
- PyMAF
- SMPL/SMPL-X based models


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

## References

- **SAM3D**: https://sam3d.org/
- **MediaPipe Pose**: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
- **Three.js**: https://threejs.org/
- **React Three Fiber**: https://docs.pmnd.rs/react-three-fiber

