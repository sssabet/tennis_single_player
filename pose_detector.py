"""
Pose Detection Module using MediaPipe
Tracks body keypoints for tennis swing analysis
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging

from config import POSE_CONFIDENCE_THRESHOLD, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE

# MediaPipe imports - handle version differences
try:
    import mediapipe as mp
    # Try new API (0.10+)
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_NEW_API = True
except (ImportError, AttributeError):
    # Fall back to old API
    import mediapipe as mp
    MEDIAPIPE_NEW_API = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoseDetector:
    """Detect and track human pose using MediaPipe"""
    
    # MediaPipe pose landmarks indices
    LANDMARK_NAMES = {
        0: 'nose', 1: 'left_eye_inner', 2: 'left_eye', 3: 'left_eye_outer',
        4: 'right_eye_inner', 5: 'right_eye', 6: 'right_eye_outer',
        7: 'left_ear', 8: 'right_ear', 9: 'mouth_left', 10: 'mouth_right',
        11: 'left_shoulder', 12: 'right_shoulder',
        13: 'left_elbow', 14: 'right_elbow',
        15: 'left_wrist', 16: 'right_wrist',
        17: 'left_pinky', 18: 'right_pinky',
        19: 'left_index', 20: 'right_index',
        21: 'left_thumb', 22: 'right_thumb',
        23: 'left_hip', 24: 'right_hip',
        25: 'left_knee', 26: 'right_knee',
        27: 'left_ankle', 28: 'right_ankle',
        29: 'left_heel', 30: 'right_heel',
        31: 'left_foot_index', 32: 'right_foot_index'
    }
    
    def __init__(self):
        """Initialize MediaPipe pose detector"""
        if MEDIAPIPE_NEW_API:
            # New API (0.10+) - simpler initialization
            try:
                from mediapipe.python.solutions import pose as mp_pose
                from mediapipe.python.solutions import drawing_utils as mp_drawing
                from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
                
                self.mp_pose = mp_pose
                self.mp_drawing = mp_drawing
                self.mp_drawing_styles = mp_drawing_styles
                
                self.pose = self.mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=2,
                    smooth_landmarks=True,
                    enable_segmentation=False,
                    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
                )
                logger.info("MediaPipe Pose initialized (new API)")
            except Exception as e:
                logger.warning(f"New API failed, using basic mode: {e}")
                # Fallback to basic implementation
                self.mp_pose = None
                self.mp_drawing = None
                self.mp_drawing_styles = None
                self.pose = None
                logger.info("MediaPipe Pose - basic mode (detection only)")
        else:
            # Old API (pre-0.10)
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                enable_segmentation=False,
                smooth_segmentation=False,
                min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=MIN_TRACKING_CONFIDENCE
            )
            logger.info("MediaPipe Pose initialized (legacy API)")
    
    def detect_pose(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Detect pose in a single frame
        
        Args:
            frame: Input frame (BGR format from OpenCV)
        
        Returns:
            Dictionary containing landmarks and metadata, or None if no pose detected
        """
        if self.pose is None:
            # Basic mode - return None (no detection available)
            return None
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        try:
            results = self.pose.process(frame_rgb)
            
            if not results.pose_landmarks:
                return None
            
            # Extract landmarks
            landmarks = []
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                landmarks.append({
                    'id': idx,
                    'name': self.LANDMARK_NAMES.get(idx, f'landmark_{idx}'),
                    'x': landmark.x,  # Normalized [0, 1]
                    'y': landmark.y,  # Normalized [0, 1]
                    'z': landmark.z,  # Depth (relative to hips)
                    'visibility': landmark.visibility
                })
            
            return {
                'landmarks': landmarks,
                'landmarks_raw': results.pose_landmarks,
                'world_landmarks': results.pose_world_landmarks
            }
        except Exception as e:
            logger.debug(f"Pose detection failed: {e}")
            return None
    
    def process_video_frames(self, frames: List[np.ndarray]) -> List[Optional[Dict]]:
        """
        Process multiple frames and extract poses
        
        Args:
            frames: List of video frames
        
        Returns:
            List of pose data for each frame
        """
        poses = []
        
        logger.info(f"Processing {len(frames)} frames for pose detection...")
        
        for idx, frame in enumerate(frames):
            pose_data = self.detect_pose(frame)
            poses.append(pose_data)
            
            if (idx + 1) % 10 == 0:
                logger.debug(f"Processed {idx + 1}/{len(frames)} frames")
        
        detected_count = sum(1 for p in poses if p is not None)
        logger.info(f"Detected poses in {detected_count}/{len(frames)} frames")
        
        return poses
    
    def get_landmark_by_name(self, pose_data: Dict, name: str) -> Optional[Dict]:
        """
        Get specific landmark by name
        
        Args:
            pose_data: Pose detection result
            name: Landmark name (e.g., 'right_wrist')
        
        Returns:
            Landmark data or None
        """
        if not pose_data:
            return None
        
        for landmark in pose_data['landmarks']:
            if landmark['name'] == name:
                return landmark
        
        return None
    
    def get_landmark_position(self, pose_data: Dict, name: str, 
                            frame_shape: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        Get pixel position of landmark
        
        Args:
            pose_data: Pose detection result
            name: Landmark name
            frame_shape: (height, width) of frame
        
        Returns:
            (x, y) pixel coordinates or None
        """
        landmark = self.get_landmark_by_name(pose_data, name)
        
        if not landmark:
            return None
        
        height, width = frame_shape[:2]
        x = int(landmark['x'] * width)
        y = int(landmark['y'] * height)
        
        return (x, y)
    
    def calculate_angle(self, point1: Dict, point2: Dict, point3: Dict) -> float:
        """
        Calculate angle between three points
        
        Args:
            point1, point2, point3: Landmark dictionaries (point2 is the vertex)
        
        Returns:
            Angle in degrees
        """
        # Extract coordinates
        p1 = np.array([point1['x'], point1['y']])
        p2 = np.array([point2['x'], point2['y']])
        p3 = np.array([point3['x'], point3['y']])
        
        # Calculate vectors
        v1 = p1 - p2
        v2 = p3 - p2
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def get_arm_angle(self, pose_data: Dict, side: str = 'right') -> Optional[float]:
        """
        Calculate arm angle (shoulder-elbow-wrist)
        
        Args:
            pose_data: Pose detection result
            side: 'left' or 'right'
        
        Returns:
            Angle in degrees or None
        """
        if not pose_data:
            return None
        
        shoulder = self.get_landmark_by_name(pose_data, f'{side}_shoulder')
        elbow = self.get_landmark_by_name(pose_data, f'{side}_elbow')
        wrist = self.get_landmark_by_name(pose_data, f'{side}_wrist')
        
        if not all([shoulder, elbow, wrist]):
            return None
        
        return self.calculate_angle(shoulder, elbow, wrist)
    
    def draw_pose(self, frame: np.ndarray, pose_data: Dict) -> np.ndarray:
        """
        Draw pose landmarks on frame
        
        Args:
            frame: Input frame
            pose_data: Pose detection result
        
        Returns:
            Frame with pose drawn
        """
        if not pose_data or 'landmarks_raw' not in pose_data:
            return frame
        
        frame_copy = frame.copy()
        
        # Draw landmarks
        self.mp_drawing.draw_landmarks(
            frame_copy,
            pose_data['landmarks_raw'],
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )
        
        return frame_copy
    
    def get_keypoints_array(self, pose_data: Dict) -> Optional[np.ndarray]:
        """
        Get landmarks as numpy array
        
        Args:
            pose_data: Pose detection result
        
        Returns:
            Array of shape (33, 4) containing [x, y, z, visibility] or None
        """
        if not pose_data:
            return None
        
        keypoints = []
        for landmark in pose_data['landmarks']:
            keypoints.append([
                landmark['x'],
                landmark['y'],
                landmark['z'],
                landmark['visibility']
            ])
        
        return np.array(keypoints)
    
    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'pose') and self.pose is not None:
            try:
                self.pose.close()
            except:
                pass  # Ignore cleanup errors


def main():
    """Test pose detector"""
    import sys
    from video_processor import VideoProcessor
    
    if len(sys.argv) < 2:
        print("Usage: python pose_detector.py <video_path>")
        return
    
    video_path = sys.argv[1]
    
    # Load video
    processor = VideoProcessor(video_path)
    frames = processor.extract_segment(0, 30)
    
    # Detect poses
    detector = PoseDetector()
    poses = detector.process_video_frames(frames)
    
    # Draw poses on frames
    output_frames = []
    for frame, pose in zip(frames, poses):
        if pose:
            frame_with_pose = detector.draw_pose(frame, pose)
            output_frames.append(frame_with_pose)
    
    # Save first frame with pose
    if output_frames:
        cv2.imwrite('pose_detection_test.jpg', output_frames[0])
        print(f"Saved test image with {len(output_frames)} poses detected")


if __name__ == "__main__":
    main()

