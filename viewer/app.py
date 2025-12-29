"""
FastAPI Backend for Tennis Swing 3D Viewer
Serves 3D models and provides API for video processing
"""
import sys
from pathlib import Path

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List
import shutil
import uuid
import logging
import json
import cv2
import numpy as np

from config import OUTPUT_DIR, UPLOAD_MAX_SIZE, API_HOST, API_PORT
from main import TennisSwingAnalyzer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Tennis Swing 3D Analysis API",
    description="API for analyzing tennis swing videos and viewing 3D reconstructions",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage for analysis jobs
JOBS = {}
UPLOADS_DIR = OUTPUT_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Tennis Swing 3D Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/api/upload",
            "analyze": "/api/analyze/{job_id}",
            "status": "/api/status/{job_id}",
            "results": "/api/results/{job_id}",
            "models": "/api/models/{job_id}",
            "download": "/api/download/{job_id}/{filename}"
        }
    }


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a tennis video for analysis
    
    Returns:
        job_id for tracking the analysis
    """
    # Validate file type
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Supported: MP4, AVI, MOV, MKV"
        )
    
    # Check file size (approximate)
    file_size = 0
    chunk_size = 1024 * 1024  # 1MB chunks
    
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    # Save uploaded file
    upload_path = UPLOADS_DIR / f"{job_id}_{file.filename}"
    
    try:
        with open(upload_path, 'wb') as f:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                
                file_size += len(chunk)
                
                if file_size > UPLOAD_MAX_SIZE:
                    # Clean up and reject
                    f.close()
                    upload_path.unlink()
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Max size: {UPLOAD_MAX_SIZE / (1024*1024):.0f}MB"
                    )
                
                f.write(chunk)
        
        # Store job info
        JOBS[job_id] = {
            'job_id': job_id,
            'filename': file.filename,
            'upload_path': str(upload_path),
            'file_size': file_size,
            'status': 'uploaded',
            'progress': 0,
            'results': None,
            'error': None
        }
        
        logger.info(f"Video uploaded: {job_id} - {file.filename} ({file_size} bytes)")
        
        return {
            'job_id': job_id,
            'filename': file.filename,
            'file_size': file_size,
            'message': 'Video uploaded successfully. Use /api/analyze/{job_id} to start analysis.'
        }
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        if upload_path.exists():
            upload_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze/{job_id}")
async def analyze_video(
    job_id: str,
    background_tasks: BackgroundTasks,
    side: str = 'right',
    fps: Optional[int] = None,
    multi_person: bool = False,
    person_id: Optional[int] = None
):
    """
    Start analysis of uploaded video
    
    Args:
        job_id: Job ID from upload
        side: Which arm to track ('left' or 'right')
        fps: Target FPS for processing (optional)
        multi_person: Enable multi-person mode (optional)
        person_id: Target person ID for multi-person mode (optional)
    """
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    
    if job['status'] not in ['uploaded', 'error']:
        return {
            'job_id': job_id,
            'status': job['status'],
            'message': f"Job already {job['status']}"
        }
    
    # Update status
    job['status'] = 'processing'
    job['progress'] = 10
    
    # Start analysis in background
    background_tasks.add_task(
        run_analysis,
        job_id=job_id,
        video_path=job['upload_path'],
        side=side,
        fps=fps,
        multi_person=multi_person,
        person_id=person_id
    )
    
    logger.info(f"Analysis started: {job_id} (multi_person={multi_person})")
    
    return {
        'job_id': job_id,
        'status': 'processing',
        'message': 'Analysis started. Check /api/status/{job_id} for progress.'
    }


def run_analysis(job_id: str, video_path: str, side: str, fps: Optional[int], 
                 multi_person: bool = False, person_id: Optional[int] = None):
    """
    Run analysis in background
    
    Args:
        job_id: Job ID
        video_path: Path to video file
        side: Which arm to track
        fps: Target FPS
        multi_person: Enable multi-person mode
        person_id: Target person ID (multi-person only)
    """
    job = JOBS[job_id]
    
    try:
        logger.info(f"Starting analysis for job {job_id} (multi_person={multi_person})")
        
        # Create analyzer
        output_dir = OUTPUT_DIR / job_id
        analyzer = TennisSwingAnalyzer(video_path, output_dir, multi_person=multi_person)
        
        # Run pipeline
        job['progress'] = 20
        result = analyzer.run_full_pipeline(side=side, extract_fps=fps, target_person_id=person_id)
        
        if result.get('success', False):
            job['status'] = 'completed'
            job['progress'] = 100
            job['results'] = result
            logger.info(f"Analysis completed: {job_id}")
        else:
            job['status'] = 'error'
            job['error'] = result.get('error', 'Unknown error')
            logger.error(f"Analysis failed: {job_id} - {job['error']}")
        
    except Exception as e:
        job['status'] = 'error'
        job['error'] = str(e)
        logger.error(f"Analysis error: {job_id} - {e}", exc_info=True)


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """Get status of analysis job"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    
    return {
        'job_id': job_id,
        'status': job['status'],
        'progress': job['progress'],
        'error': job['error']
    }


@app.get("/api/results/{job_id}")
async def get_results(job_id: str):
    """Get analysis results"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    
    if job['status'] != 'completed':
        return {
            'job_id': job_id,
            'status': job['status'],
            'message': 'Analysis not completed yet'
        }
    
    return {
        'job_id': job_id,
        'status': job['status'],
        'results': job['results']
    }


@app.get("/api/models/{job_id}")
async def list_models(job_id: str):
    """List available 3D model files for a job"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    
    if job['status'] != 'completed':
        raise HTTPException(status_code=400, detail="Analysis not completed")
    
    # Get mesh directory
    mesh_dir = OUTPUT_DIR / job_id / 'meshes_3d'
    
    if not mesh_dir.exists():
        logger.warning(f"Mesh directory not found for job {job_id}")
        raise HTTPException(status_code=404, detail="Mesh directory not found. Analysis may not be complete.")
    
    # Load reconstruction metadata if available (contains bbox and camera info)
    metadata_path = mesh_dir / 'reconstruction_metadata.json'
    metadata = None
    if metadata_path.exists():
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load metadata: {e}")
    
    # List GLB files and parse names
    import re
    models_by_frame = {}
    multi_person = False
    person_ids = set()
    
    glb_files = list(mesh_dir.glob('*.glb'))
    logger.info(f"Found {len(glb_files)} GLB files for job {job_id}")
    
    for model_file in sorted(glb_files):
        filename = model_file.name
        logger.debug(f"Processing file: {filename}")
        
        # Try to parse multi-person format: frame_NNNNNN_personX.glb
        match_multi = re.match(r'frame_(\d+)_person(\d+)\.glb', filename)
        if match_multi:
            logger.debug(f"Matched multi-person format: {filename}")
            multi_person = True
            frame_idx = int(match_multi.group(1))
            person_id = int(match_multi.group(2))
            person_ids.add(person_id)
            
            if frame_idx not in models_by_frame:
                models_by_frame[frame_idx] = {}
            
            # Get bbox and camera data from metadata if available
            bbox = None
            camera = None
            if metadata and 'frames' in metadata:
                for frame_meta in metadata['frames']:
                    if frame_meta.get('frame_index') == frame_idx and 'persons' in frame_meta:
                        for person_meta in frame_meta['persons']:
                            if person_meta.get('person_id') == person_id:
                                bbox = person_meta.get('bbox')
                                camera = person_meta.get('camera')
                                break
            
            models_by_frame[frame_idx][person_id] = {
                'filename': filename,
                'size': model_file.stat().st_size,
                'url': f"/api/download/{job_id}/{filename}",
                'person_id': person_id,
                'bbox': bbox,
                'camera': camera
            }
        else:
            # Try single-person format: frame_NNNNNN.glb
            match_single = re.match(r'frame_(\d+)\.glb', filename)
            if match_single:
                logger.debug(f"Matched single-person format: {filename}")
                frame_idx = int(match_single.group(1))
                
                # Get camera data from metadata if available
                camera = None
                if metadata and 'frames' in metadata:
                    for frame_meta in metadata['frames']:
                        if frame_meta.get('frame_index') == frame_idx:
                            camera = frame_meta.get('camera')
                            break
                
                models_by_frame[frame_idx] = {
                    'filename': filename,
                    'size': model_file.stat().st_size,
                    'url': f"/api/download/{job_id}/{filename}",
                    'camera': camera
                }
    
    # Get video dimensions if available
    video_width = 1920  # default
    video_height = 1080  # default
    if job.get('results') and job['results'].get('video_info'):
        video_width = job['results']['video_info'].get('width', 1920)
        video_height = job['results']['video_info'].get('height', 1080)
    
    # Format response based on mode
    logger.info(f"Job {job_id}: multi_person={multi_person}, frames={len(models_by_frame)}, video_size={video_width}x{video_height}")
    
    if multi_person:
        # Multi-person: group by frame
        frames = []
        for frame_idx in sorted(models_by_frame.keys()):
            persons = []
            # Collect all persons for this frame
            for person_id in models_by_frame[frame_idx].keys():
                person_data = models_by_frame[frame_idx][person_id]
                persons.append(person_data)
            
            # Sort persons by bbox x-coordinate (left to right) for consistent visual ordering
            # This ensures persons appear in the same order as they appear in the video
            def get_bbox_x(person):
                bbox = person.get('bbox')
                if bbox and len(bbox) >= 2:
                    return bbox[0]  # x_min (left edge)
                return float('inf')  # Put persons without bbox at the end
            
            persons.sort(key=get_bbox_x)
            
            # Log for debugging
            for person_data in persons:
                logger.debug(f"Frame {frame_idx}, Person {person_data.get('person_id')}: bbox={person_data.get('bbox')}, url={person_data.get('url')}")
            
            # Verify bbox data is present
            bbox_count = sum(1 for p in persons if p.get('bbox') is not None)
            if bbox_count < len(persons):
                logger.warning(f"Frame {frame_idx}: {len(persons)} persons but only {bbox_count} have bbox data")
            
            frames.append({
                'frame_index': frame_idx,
                'num_persons': len(persons),
                'persons': persons
            })
        
        return {
            'job_id': job_id,
            'multi_person': True,
            'num_frames': len(frames),
            'num_persons': len(person_ids),
            'person_ids': sorted(list(person_ids)),
            'frames': frames,
            'video_width': video_width,
            'video_height': video_height
        }
    else:
        # Single-person: return flat list
        models = []
        for frame_idx in sorted(models_by_frame.keys()):
            models.append(models_by_frame[frame_idx])
        
        return {
            'job_id': job_id,
            'multi_person': False,
            'num_models': len(models),
            'models': models,
            'video_width': video_width,
            'video_height': video_height
        }


@app.get("/api/download/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
    """Download a specific file from job results"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Construct file path (sanitize filename)
    safe_filename = Path(filename).name  # Remove any path components
    
    # Try different possible locations
    possible_paths = [
        OUTPUT_DIR / job_id / 'meshes_3d' / safe_filename,
        OUTPUT_DIR / job_id / 'swing_frames' / safe_filename,
        OUTPUT_DIR / job_id / safe_filename
    ]
    
    for file_path in possible_paths:
        if file_path.exists():
            return FileResponse(
                path=str(file_path),
                filename=safe_filename,
                media_type='application/octet-stream'
            )
    
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/api/frames/{job_id}/{frame_index}")
async def get_frame(job_id: str, frame_index: int):
    """Get original video frame by index"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    
    # First, try to get saved swing frame
    swing_frames_dir = OUTPUT_DIR / job_id / 'swing_frames'
    if swing_frames_dir.exists():
        # List frames and get by index
        frame_files = sorted(swing_frames_dir.glob('swing_*.jpg'))
        if 0 <= frame_index < len(frame_files):
            return FileResponse(
                path=str(frame_files[frame_index]),
                media_type='image/jpeg'
            )
    
    # If no saved frames, extract from video
    try:
        video_path = Path(job['upload_path'])
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Video file not found")
        
        # Open video and get frame
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail="Could not open video")
        
        # Get total frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Check if we have swing info to map frame index
        if job.get('results') and job['results'].get('swing_info'):
            swing_info = job['results']['swing_info']
            start_frame = swing_info.get('start_frame', 0)
            # Map frame_index to actual video frame
            actual_frame = start_frame + frame_index
        else:
            actual_frame = frame_index
        
        if actual_frame < 0 or actual_frame >= total_frames:
            cap.release()
            raise HTTPException(status_code=400, detail=f"Frame index {frame_index} out of range")
        
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame)
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            raise HTTPException(status_code=404, detail="Could not read frame")
        
        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        return Response(content=frame_bytes, media_type='image/jpeg')
        
    except Exception as e:
        logger.error(f"Error getting frame {frame_index} for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/frames/{job_id}")
async def list_frames(job_id: str):
    """List available original frames for a job"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    frames = []
    
    # Check for saved swing frames first
    swing_frames_dir = OUTPUT_DIR / job_id / 'swing_frames'
    if swing_frames_dir.exists():
        frame_files = sorted(swing_frames_dir.glob('swing_*.jpg'))
        for idx, frame_file in enumerate(frame_files):
            frames.append({
                'index': idx,
                'url': f"/api/frames/{job_id}/{idx}"
            })
    else:
        # If no saved frames, get count from video or results
        if job.get('results') and job['results'].get('swing_info'):
            swing_info = job['results']['swing_info']
            num_frames = swing_info.get('end_frame', 0) - swing_info.get('start_frame', 0) + 1
        else:
            # Try to get from video
            try:
                video_path = Path(job['upload_path'])
                if video_path.exists():
                    cap = cv2.VideoCapture(str(video_path))
                    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.release()
                else:
                    num_frames = 0
            except:
                num_frames = 0
        
        for idx in range(num_frames):
            frames.append({
                'index': idx,
                'url': f"/api/frames/{job_id}/{idx}"
            })
    
    return {
        'job_id': job_id,
        'num_frames': len(frames),
        'frames': frames
    }


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job and its data"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = JOBS[job_id]
    
    # Delete upload file
    upload_path = Path(job['upload_path'])
    if upload_path.exists():
        upload_path.unlink()
    
    # Delete output directory
    output_dir = OUTPUT_DIR / job_id
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    # Remove from jobs
    del JOBS[job_id]
    
    logger.info(f"Job deleted: {job_id}")
    
    return {
        'job_id': job_id,
        'message': 'Job deleted successfully'
    }


@app.get("/api/jobs")
async def list_jobs():
    """List all jobs"""
    jobs_list = []
    
    for job_id, job in JOBS.items():
        jobs_list.append({
            'job_id': job_id,
            'filename': job['filename'],
            'status': job['status'],
            'progress': job['progress']
        })
    
    return {
        'num_jobs': len(jobs_list),
        'jobs': jobs_list
    }


def main():
    """Run the server"""
    import uvicorn
    
    logger.info(f"Starting Tennis Swing 3D Analysis API server...")
    logger.info(f"Server: http://{API_HOST}:{API_PORT}")
    logger.info(f"API Docs: http://{API_HOST}:{API_PORT}/docs")
    
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level="info"
    )


if __name__ == "__main__":
    main()

