"""
Video Processing Module
Extracts frames from tennis swing videos
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import logging

from config import FRAME_EXTRACTION_FPS, TEMP_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessor:
    """Process tennis videos and extract frames"""
    
    def __init__(self, video_path: str):
        """
        Initialize video processor
        
        Args:
            video_path: Path to input video file
        """
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        
        logger.info(f"Video loaded: {self.width}x{self.height}, "
                   f"{self.fps:.2f} fps, {self.duration:.2f}s, "
                   f"{self.total_frames} frames")
    
    def extract_all_frames(self, output_dir: Optional[Path] = None, 
                          target_fps: Optional[int] = None) -> List[np.ndarray]:
        """
        Extract all frames from video
        
        Args:
            output_dir: Directory to save frames (optional)
            target_fps: Target FPS for extraction (defaults to FRAME_EXTRACTION_FPS)
        
        Returns:
            List of frames as numpy arrays
        """
        if target_fps is None:
            target_fps = FRAME_EXTRACTION_FPS
        
        frames = []
        frame_indices = []
        
        # Calculate frame skip
        frame_skip = max(1, int(self.fps / target_fps))
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_count = 0
        
        logger.info(f"Extracting frames at {target_fps} fps (skip={frame_skip})...")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                frames.append(frame.copy())
                frame_indices.append(frame_count)
                
                if output_dir:
                    output_path = output_dir / f"frame_{frame_count:06d}.jpg"
                    cv2.imwrite(str(output_path), frame)
            
            frame_count += 1
        
        logger.info(f"Extracted {len(frames)} frames")
        return frames
    
    def extract_segment(self, start_frame: int, end_frame: int) -> List[np.ndarray]:
        """
        Extract a specific segment of frames
        
        Args:
            start_frame: Starting frame index
            end_frame: Ending frame index
        
        Returns:
            List of frames in the segment
        """
        frames = []
        
        start_frame = max(0, start_frame)
        end_frame = min(self.total_frames - 1, end_frame)
        
        logger.info(f"Extracting segment: frames {start_frame} to {end_frame}")
        
        for frame_idx in range(start_frame, end_frame + 1):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            
            if ret:
                frames.append(frame.copy())
            else:
                logger.warning(f"Could not read frame {frame_idx}")
        
        logger.info(f"Extracted {len(frames)} frames from segment")
        return frames
    
    def extract_time_segment(self, start_time: float, end_time: float) -> List[np.ndarray]:
        """
        Extract frames within a time range
        
        Args:
            start_time: Start time in seconds
            end_time: End time in seconds
        
        Returns:
            List of frames in the time segment
        """
        start_frame = int(start_time * self.fps)
        end_frame = int(end_time * self.fps)
        
        return self.extract_segment(start_frame, end_frame)
    
    def get_frame_at_time(self, timestamp: float) -> Optional[np.ndarray]:
        """
        Get a single frame at specific timestamp
        
        Args:
            timestamp: Time in seconds
        
        Returns:
            Frame as numpy array or None
        """
        frame_idx = int(timestamp * self.fps)
        
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        
        return frame.copy() if ret else None
    
    def get_frame_at_index(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get a single frame at specific index
        
        Args:
            frame_idx: Frame index
        
        Returns:
            Frame as numpy array or None
        """
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        
        return frame.copy() if ret else None
    
    def save_frames(self, frames: List[np.ndarray], output_dir: Path, 
                   prefix: str = "frame") -> List[Path]:
        """
        Save frames to disk
        
        Args:
            frames: List of frames to save
            output_dir: Output directory
            prefix: Filename prefix
        
        Returns:
            List of saved file paths
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = []
        
        for idx, frame in enumerate(frames):
            output_path = output_dir / f"{prefix}_{idx:06d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_paths.append(output_path)
        
        logger.info(f"Saved {len(saved_paths)} frames to {output_dir}")
        return saved_paths
    
    def get_video_info(self) -> dict:
        """Get video metadata"""
        return {
            "path": str(self.video_path),
            "fps": self.fps,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height,
            "duration": self.duration
        }
    
    def __del__(self):
        """Release video capture"""
        if hasattr(self, 'cap'):
            self.cap.release()


def main():
    """Test video processor"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python video_processor.py <video_path>")
        return
    
    video_path = sys.argv[1]
    
    processor = VideoProcessor(video_path)
    print("Video Info:", processor.get_video_info())
    
    # Extract first 30 frames for testing
    output_dir = TEMP_DIR / "test_frames"
    output_dir.mkdir(exist_ok=True)
    
    frames = processor.extract_segment(0, 30)
    processor.save_frames(frames, output_dir)
    print(f"Extracted {len(frames)} test frames to {output_dir}")


if __name__ == "__main__":
    main()








