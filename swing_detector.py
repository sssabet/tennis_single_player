"""
Swing Detection Module
Analyzes pose data to detect tennis swing moments
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from scipy.signal import find_peaks, savgol_filter

from config import (
    SWING_WINDOW_SECONDS, 
    SWING_PRE_BUFFER_SECONDS, 
    SWING_POST_BUFFER_SECONDS,
    SWING_MIN_VELOCITY
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SwingDetector:
    """Detect tennis swing moments from pose data"""
    
    def __init__(self, fps: float = 30.0):
        """
        Initialize swing detector
        
        Args:
            fps: Video frame rate
        """
        self.fps = fps
        self.frame_time = 1.0 / fps
        
        logger.info(f"Swing detector initialized (fps={fps})")
    
    def calculate_velocity(self, positions: np.ndarray) -> np.ndarray:
        """
        Calculate velocity from position data
        
        Args:
            positions: Array of shape (n_frames, 2) or (n_frames, 3)
        
        Returns:
            Velocity magnitudes for each frame
        """
        if len(positions) < 2:
            return np.zeros(len(positions))
        
        # Calculate differences between consecutive positions
        diffs = np.diff(positions, axis=0)
        
        # Calculate velocity (magnitude of displacement / time)
        velocities = np.linalg.norm(diffs, axis=1) / self.frame_time
        
        # Pad to match original length
        velocities = np.concatenate([[0], velocities])
        
        return velocities
    
    def calculate_acceleration(self, velocities: np.ndarray) -> np.ndarray:
        """
        Calculate acceleration from velocity data
        
        Args:
            velocities: Array of velocity values
        
        Returns:
            Acceleration values
        """
        if len(velocities) < 2:
            return np.zeros(len(velocities))
        
        accelerations = np.diff(velocities) / self.frame_time
        accelerations = np.concatenate([[0], accelerations])
        
        return accelerations
    
    def smooth_signal(self, signal: np.ndarray, window_length: int = 7, 
                     polyorder: int = 3) -> np.ndarray:
        """
        Smooth signal using Savitzky-Golay filter
        
        Args:
            signal: Input signal
            window_length: Length of filter window (must be odd)
            polyorder: Order of polynomial
        
        Returns:
            Smoothed signal
        """
        if len(signal) < window_length:
            return signal
        
        # Ensure window_length is odd
        if window_length % 2 == 0:
            window_length += 1
        
        return savgol_filter(signal, window_length, polyorder)
    
    def extract_wrist_positions(self, poses: List[Optional[Dict]], 
                                side: str = 'right', person_id: Optional[int] = None) -> np.ndarray:
        """
        Extract wrist positions from pose data
        
        Supports both MediaPipe (2D) and SAM3D Body (3D) formats
        Supports both single-person and multi-person data
        
        Args:
            poses: List of pose detection results (MediaPipe) or reconstruction results (SAM3D)
                   Can be List[Dict] for single-person or List[List[Dict]] for multi-person
            side: 'left' or 'right'
            person_id: If poses is multi-person, extract data for this person ID (None = first person)
        
        Returns:
            Array of shape (n_frames, 3) containing [x, y, z] positions
        """
        positions = []
        
        for frame_data in poses:
            # Handle multi-person data: extract specific person
            if isinstance(frame_data, list):
                # Multi-person frame
                if not frame_data:
                    # No detections in this frame
                    pose = None
                elif person_id is not None:
                    # Find specific person
                    pose = None
                    for p in frame_data:
                        if p.get('person_id') == person_id:
                            pose = p
                            break
                else:
                    # Use first person
                    pose = frame_data[0]
            else:
                # Single-person frame
                pose = frame_data
            
            # Now process the single pose
            if pose is None:
                # Fill missing poses with last known position or zeros
                if positions:
                    positions.append(positions[-1])
                else:
                    positions.append([0.0, 0.0, 0.0])
                continue
            
            # Check if this is SAM3D Body format (has 'joints' key with 3D keypoints)
            if 'joints' in pose and isinstance(pose['joints'], np.ndarray):
                # SAM3D Body format: 70 keypoints, indices:
                # Right wrist: typically index 16 or 20 (depends on model)
                # Left wrist: typically index 15 or 19
                # Try common indices for wrist
                if side == 'right':
                    # Try indices: 16 (right wrist), 20 (right hand), 14 (right elbow) + offset
                    wrist_idx = 16  # Common right wrist index in SAM3D
                    if len(pose['joints']) > wrist_idx:
                        wrist_3d = pose['joints'][wrist_idx]
                        positions.append([float(wrist_3d[0]), float(wrist_3d[1]), float(wrist_3d[2])])
                    else:
                        # Fallback to last known
                        if positions:
                            positions.append(positions[-1])
                        else:
                            positions.append([0.0, 0.0, 0.0])
                else:  # left
                    wrist_idx = 15  # Common left wrist index
                    if len(pose['joints']) > wrist_idx:
                        wrist_3d = pose['joints'][wrist_idx]
                        positions.append([float(wrist_3d[0]), float(wrist_3d[1]), float(wrist_3d[2])])
                    else:
                        if positions:
                            positions.append(positions[-1])
                        else:
                            positions.append([0.0, 0.0, 0.0])
            
            # MediaPipe format (has 'landmarks' key)
            elif 'landmarks' in pose:
                # Find wrist landmark
                wrist_name = f'{side}_wrist'
                wrist = None
                
                for landmark in pose['landmarks']:
                    if landmark.get('name') == wrist_name:
                        wrist = landmark
                        break
                
                if wrist:
                    positions.append([wrist['x'], wrist['y'], wrist.get('z', 0.0)])
                else:
                    # Fill with last known or zeros
                    if positions:
                        positions.append(positions[-1])
                    else:
                        positions.append([0.0, 0.0, 0.0])
            else:
                # Unknown format, fill with zeros
                if positions:
                    positions.append(positions[-1])
                else:
                    positions.append([0.0, 0.0, 0.0])
        
        return np.array(positions)
    
    def detect_swing_peaks(self, velocities: np.ndarray, 
                          min_velocity: float = SWING_MIN_VELOCITY,
                          prominence: float = 0.5) -> np.ndarray:
        """
        Detect swing peaks in velocity signal
        
        Args:
            velocities: Array of velocity values
            min_velocity: Minimum velocity threshold
            prominence: Minimum peak prominence
        
        Returns:
            Array of peak indices
        """
        # Smooth velocities
        velocities_smooth = self.smooth_signal(velocities)
        
        # Find peaks
        peaks, properties = find_peaks(
            velocities_smooth,
            height=min_velocity,
            prominence=prominence,
            distance=int(self.fps * 0.5)  # Minimum 0.5 seconds between swings
        )
        
        return peaks
    
    def detect_swing_moment(self, poses: List[Optional[Dict]], 
                          side: str = 'right', track_both: bool = True, 
                          person_id: Optional[int] = None) -> Optional[Dict]:
        """
        Detect the primary swing moment in a sequence of poses
        
        Args:
            poses: List of pose detection results (single or multi-person)
            side: Which arm to use as primary ('left' or 'right')
            track_both: If True, track both arms and analyze both
            person_id: If poses is multi-person, analyze this person (None = first person)
        
        Returns:
            Dictionary with swing information or None
        """
        if len(poses) < 3:
            logger.warning("Not enough frames to detect swing")
            return None
        
        # Extract wrist positions for primary arm
        positions_primary = self.extract_wrist_positions(poses, side=side, person_id=person_id)
        velocities_primary = self.calculate_velocity(positions_primary)
        
        # Detect peaks for primary arm
        peaks_primary = self.detect_swing_peaks(velocities_primary)
        
        if len(peaks_primary) == 0:
            logger.warning("No swing peaks detected")
            return None
        
        # Find the peak with maximum velocity
        max_peak_idx = peaks_primary[np.argmax(velocities_primary[peaks_primary])]
        
        # Calculate swing characteristics for primary arm
        max_velocity = velocities_primary[max_peak_idx]
        accelerations_primary = self.calculate_acceleration(velocities_primary)
        max_acceleration = accelerations_primary[max_peak_idx] if max_peak_idx < len(accelerations_primary) else 0
        
        # Calculate swing window
        pre_frames = int(SWING_PRE_BUFFER_SECONDS * self.fps)
        post_frames = int(SWING_POST_BUFFER_SECONDS * self.fps)
        
        start_frame = max(0, max_peak_idx - pre_frames)
        end_frame = min(len(poses) - 1, max_peak_idx + post_frames)
        
        swing_info = {
            'peak_frame': int(max_peak_idx),
            'peak_time': max_peak_idx / self.fps,
            'start_frame': int(start_frame),
            'end_frame': int(end_frame),
            'max_velocity': float(max_velocity),
            'max_acceleration': float(max_acceleration),
            'side': side,
            'all_peaks': peaks_primary.tolist(),
            'velocities': velocities_primary.tolist(),
            'positions': positions_primary.tolist()
        }
        
        # Track both arms if requested
        if track_both:
            other_side = 'left' if side == 'right' else 'right'
            positions_other = self.extract_wrist_positions(poses, side=other_side, person_id=person_id)
            velocities_other = self.calculate_velocity(positions_other)
            accelerations_other = self.calculate_acceleration(velocities_other)
            
            # Get values at peak frame
            other_velocity_at_peak = velocities_other[max_peak_idx] if max_peak_idx < len(velocities_other) else 0
            other_accel_at_peak = accelerations_other[max_peak_idx] if max_peak_idx < len(accelerations_other) else 0
            
            swing_info.update({
                'both_arms_tracked': True,  # Python bool, JSON serializable
                'primary_arm': {
                    'side': side,
                    'max_velocity': float(max_velocity),
                    'max_acceleration': float(max_acceleration),
                    'velocity_at_peak': float(max_velocity),
                    'positions': positions_primary.tolist(),
                    'velocities': velocities_primary.tolist()
                },
                'other_arm': {
                    'side': other_side,
                    'max_velocity': float(np.max(velocities_other)) if len(velocities_other) > 0 else 0,
                    'max_acceleration': float(np.max(accelerations_other)) if len(accelerations_other) > 0 else 0,
                    'velocity_at_peak': float(other_velocity_at_peak),
                    'acceleration_at_peak': float(other_accel_at_peak),
                    'positions': positions_other.tolist(),
                    'velocities': velocities_other.tolist()
                },
                'arm_coordination': {
                    'velocity_ratio': float(max_velocity / other_velocity_at_peak) if other_velocity_at_peak > 0 else 0,
                    'both_moving': bool(max_velocity > 0.5 and other_velocity_at_peak > 0.5)
                }
            })
        else:
            swing_info['both_arms_tracked'] = False  # Python bool, JSON serializable
        
        logger.info(f"Swing detected at frame {max_peak_idx} "
                   f"(t={swing_info['peak_time']:.2f}s), "
                   f"velocity={max_velocity:.2f}")
        if track_both:
            logger.info(f"Both arms tracked: {side} arm velocity={max_velocity:.2f}, "
                       f"{other_side} arm velocity={other_velocity_at_peak:.2f}")
        
        return swing_info
    
    def detect_all_swings(self, poses: List[Optional[Dict]], 
                         side: str = 'right', person_id: Optional[int] = None) -> List[Dict]:
        """
        Detect all swing moments in a sequence
        
        Args:
            poses: List of pose detection results (single or multi-person)
            side: Which arm to track
            person_id: If poses is multi-person, analyze this person (None = first person)
        
        Returns:
            List of swing information dictionaries
        """
        if len(poses) < 3:
            return []
        
        # Extract wrist positions and velocities
        positions = self.extract_wrist_positions(poses, side=side, person_id=person_id)
        velocities = self.calculate_velocity(positions)
        accelerations = self.calculate_acceleration(velocities)
        
        # Detect all peaks
        peaks = self.detect_swing_peaks(velocities)
        
        if len(peaks) == 0:
            return []
        
        swings = []
        
        for peak_idx in peaks:
            pre_frames = int(SWING_PRE_BUFFER_SECONDS * self.fps)
            post_frames = int(SWING_POST_BUFFER_SECONDS * self.fps)
            
            start_frame = max(0, peak_idx - pre_frames)
            end_frame = min(len(poses) - 1, peak_idx + post_frames)
            
            swing_info = {
                'peak_frame': int(peak_idx),
                'peak_time': peak_idx / self.fps,
                'start_frame': int(start_frame),
                'end_frame': int(end_frame),
                'max_velocity': float(velocities[peak_idx]),
                'max_acceleration': float(accelerations[peak_idx]) if peak_idx < len(accelerations) else 0.0,
                'side': side
            }
            
            swings.append(swing_info)
        
        logger.info(f"Detected {len(swings)} swings")
        
        return swings
    
    def visualize_velocity_profile(self, velocities: np.ndarray, 
                                   peaks: np.ndarray, 
                                   output_path: str = 'velocity_profile.png',
                                   velocities_other: Optional[np.ndarray] = None,
                                   side: str = 'right'):
        """
        Create a visualization of velocity profile with detected peaks
        
        Args:
            velocities: Velocity array (primary arm)
            peaks: Peak indices
            output_path: Path to save plot
            velocities_other: Optional velocity array for other arm
            side: Which arm is primary ('left' or 'right')
        """
        try:
            import matplotlib
            matplotlib.use('Agg')  # Use non-interactive backend
            import matplotlib.pyplot as plt
            
            times = np.arange(len(velocities)) / self.fps
            other_side = 'left' if side == 'right' else 'right'
            
            plt.figure(figsize=(14, 7))
            
            # Plot primary arm
            plt.plot(times, velocities, label=f'{side.capitalize()} Arm Velocity', 
                    linewidth=2, color='#00ff88')
            plt.plot(times, self.smooth_signal(velocities), 
                    label=f'{side.capitalize()} Arm (Smoothed)', 
                    linewidth=2, alpha=0.7, color='#00cc6a')
            
            # Plot other arm if provided
            if velocities_other is not None and len(velocities_other) > 0:
                plt.plot(times[:len(velocities_other)], velocities_other, 
                        label=f'{other_side.capitalize()} Arm Velocity', 
                        linewidth=2, color='#ff6b6b', linestyle='--')
                plt.plot(times[:len(velocities_other)], self.smooth_signal(velocities_other), 
                        label=f'{other_side.capitalize()} Arm (Smoothed)', 
                        linewidth=2, alpha=0.7, color='#cc5555', linestyle='--')
            
            # Mark detected peaks
            if len(peaks) > 0:
                plt.plot(times[peaks], velocities[peaks], 'ro', 
                        label='Detected Swings', markersize=10)
            
            plt.xlabel('Time (s)', fontsize=12)
            plt.ylabel('Velocity (normalized units/s)', fontsize=12)
            title = 'Tennis Swing Detection - Both Arms Velocity Profile' if velocities_other is not None else 'Tennis Swing Detection - Wrist Velocity Profile'
            plt.title(title, fontsize=14, fontweight='bold')
            plt.legend(loc='best')
            plt.grid(True, alpha=0.3)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            plt.savefig(output_path, dpi=150)
            plt.close()
            
            logger.info(f"Saved velocity profile to {output_path}")
        except ImportError:
            logger.warning("Matplotlib not available, skipping visualization")


def main():
    """Test swing detector"""
    import sys
    from video_processor import VideoProcessor
    from pose_detector import PoseDetector
    
    if len(sys.argv) < 2:
        print("Usage: python swing_detector.py <video_path>")
        return
    
    video_path = sys.argv[1]
    
    # Load video and extract frames
    processor = VideoProcessor(video_path)
    fps = processor.fps
    frames = processor.extract_all_frames()
    
    # Detect poses
    detector = PoseDetector()
    poses = detector.process_video_frames(frames)
    
    # Detect swing
    swing_detector = SwingDetector(fps=fps)
    swing_info = swing_detector.detect_swing_moment(poses, side='right')
    
    if swing_info:
        print(f"\nSwing detected!")
        print(f"  Peak frame: {swing_info['peak_frame']}")
        print(f"  Peak time: {swing_info['peak_time']:.2f}s")
        print(f"  Segment: frames {swing_info['start_frame']}-{swing_info['end_frame']}")
        print(f"  Max velocity: {swing_info['max_velocity']:.2f}")
        
        # Extract velocity for visualization
        positions = swing_detector.extract_wrist_positions(poses, side='right')
        velocities = swing_detector.calculate_velocity(positions)
        peaks = swing_detector.detect_swing_peaks(velocities)
        
        swing_detector.visualize_velocity_profile(velocities, peaks)
    else:
        print("No swing detected")


if __name__ == "__main__":
    main()

