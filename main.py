"""
Main Pipeline for Tennis Swing 3D Analysis
Orchestrates video processing, pose detection, swing detection, and 3D reconstruction
"""
import argparse
import logging
from pathlib import Path
from typing import Optional
import json
import time
import numpy as np

from config import OUTPUT_DIR, TEMP_DIR
from video_processor import VideoProcessor
from pose_detector import PoseDetector
from swing_detector import SwingDetector
from sam3d_reconstructor import SAM3DReconstructor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TennisSwingAnalyzer:
    """Main pipeline for analyzing tennis swing videos"""
    
    def __init__(self, video_path: str, output_dir: Optional[Path] = None):
        """
        Initialize analyzer
        
        Args:
            video_path: Path to input video
            output_dir: Output directory for results
        """
        self.video_path = Path(video_path)
        self.output_dir = output_dir or OUTPUT_DIR / self.video_path.stem
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Tennis Swing Analyzer initialized")
        logger.info(f"Video: {self.video_path}")
        logger.info(f"Output: {self.output_dir}")
        
        # Initialize components
        self.video_processor = None
        self.pose_detector = None
        self.swing_detector = None
        self.reconstructor = None
        
        # Store results
        self.frames = None
        self.poses = None
        self.swing_info = None
        self.reconstructions = None
    
    def run_full_pipeline(self, side: str = 'right', 
                         extract_fps: Optional[int] = None) -> dict:
        """
        Run complete analysis pipeline
        
        Args:
            side: Which arm to track ('left' or 'right')
            extract_fps: FPS for frame extraction (None = use video FPS)
        
        Returns:
            Dictionary with analysis results
        """
        start_time = time.time()
        
        logger.info("=" * 60)
        logger.info("STARTING TENNIS SWING ANALYSIS PIPELINE")
        logger.info("=" * 60)
        
        # Step 1: Load and extract frames
        logger.info("\n[1/6] Loading video and extracting frames...")
        self.video_processor = VideoProcessor(str(self.video_path))
        video_info = self.video_processor.get_video_info()
        
        self.frames = self.video_processor.extract_all_frames(target_fps=extract_fps)
        logger.info(f"Extracted {len(self.frames)} frames")
        
        # Step 2: Detect poses
        logger.info("\n[2/6] Detecting poses...")
        self.pose_detector = PoseDetector()
        self.poses = self.pose_detector.process_video_frames(self.frames)
        
        detected_count = sum(1 for p in self.poses if p is not None)
        logger.info(f"Detected poses in {detected_count}/{len(self.poses)} frames")
        
        if detected_count == 0:
            logger.error("No poses detected! Check video quality and visibility.")
            return {'success': False, 'error': 'No poses detected'}
        
        # Step 3: Detect swing moment (track both arms)
        logger.info("\n[3/6] Detecting swing moment...")
        self.swing_detector = SwingDetector(fps=self.video_processor.fps)
        self.swing_info = self.swing_detector.detect_swing_moment(self.poses, side=side, track_both=True)
        
        if self.swing_info is None:
            logger.error("No swing detected! Try adjusting detection parameters.")
            return {'success': False, 'error': 'No swing detected'}
        
        logger.info(f"Swing detected at frame {self.swing_info['peak_frame']} "
                   f"({self.swing_info['peak_time']:.2f}s)")
        logger.info(f"Velocity: {self.swing_info['max_velocity']:.2f}")
        
        # Save velocity profile visualization (both arms if tracked)
        positions = self.swing_detector.extract_wrist_positions(self.poses, side=side)
        velocities = self.swing_detector.calculate_velocity(positions)
        peaks = self.swing_detector.detect_swing_peaks(velocities)
        
        # Get other arm velocities if both arms tracked
        velocities_other = None
        if self.swing_info and self.swing_info.get('both_arms_tracked'):
            other_side = 'left' if side == 'right' else 'right'
            positions_other = self.swing_detector.extract_wrist_positions(self.poses, side=other_side)
            velocities_other = self.swing_detector.calculate_velocity(positions_other)
        
        velocity_plot_path = self.output_dir / 'velocity_profile.png'
        self.swing_detector.visualize_velocity_profile(
            velocities, peaks, str(velocity_plot_path),
            velocities_other=velocities_other,
            side=side
        )
        
        # Step 4: Extract swing segment
        logger.info("\n[4/6] Extracting swing segment...")
        swing_frames = self.frames[
            self.swing_info['start_frame']:self.swing_info['end_frame'] + 1
        ]
        swing_poses = self.poses[
            self.swing_info['start_frame']:self.swing_info['end_frame'] + 1
        ]
        
        logger.info(f"Extracted {len(swing_frames)} frames for reconstruction")
        
        # Save swing segment frames
        swing_frames_dir = self.output_dir / 'swing_frames'
        self.video_processor.save_frames(swing_frames, swing_frames_dir, prefix='swing')
        
        # Step 5: 3D Reconstruction
        logger.info("\n[5/6] Performing 3D reconstruction...")
        self.reconstructor = SAM3DReconstructor()
        self.reconstructions = self.reconstructor.reconstruct_sequence(
            swing_frames, swing_poses
        )
        
        # Step 5b: Re-detect swing using accurate SAM3D 3D keypoints (both arms)
        logger.info("\n[5b/6] Re-analyzing swing with SAM3D 3D keypoints...")
        if self.reconstructions and any(r is not None for r in self.reconstructions):
            # Use SAM3D 3D keypoints for more accurate swing detection (both arms)
            swing_info_3d = self.swing_detector.detect_swing_moment(
                self.reconstructions, side=side, track_both=True
            )
            if swing_info_3d:
                logger.info(f"3D Swing analysis: peak at frame {swing_info_3d['peak_frame']}, "
                          f"velocity={swing_info_3d['max_velocity']:.2f}")
                # Update swing info with more accurate 3D data
                self.swing_info.update({
                    'peak_frame_3d': swing_info_3d['peak_frame'],
                    'max_velocity_3d': swing_info_3d['max_velocity'],
                    'max_acceleration_3d': swing_info_3d['max_acceleration']
                })
        
        logger.info(f"Reconstructed {len(self.reconstructions)} 3D poses")
        
        # Export 3D meshes
        mesh_dir = self.output_dir / 'meshes_3d'
        mesh_paths = self.reconstructor.export_sequence(
            self.reconstructions, mesh_dir, format='glb'
        )
        
        # Save reconstruction metadata
        metadata_path = mesh_dir / 'reconstruction_metadata.json'
        self.reconstructor.save_metadata(self.reconstructions, metadata_path)
        
        # Step 6: Generate analysis report
        logger.info("\n[6/6] Generating analysis report...")
        report = self._generate_report(video_info, swing_frames, mesh_paths)
        
        # Save report
        report_path = self.output_dir / 'analysis_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Report saved to {report_path}")
        
        elapsed_time = time.time() - start_time
        logger.info(f"\n{'=' * 60}")
        logger.info(f"ANALYSIS COMPLETE in {elapsed_time:.2f} seconds")
        logger.info(f"Results saved to: {self.output_dir}")
        logger.info(f"{'=' * 60}\n")
        
        report['success'] = True
        report['elapsed_time'] = elapsed_time
        
        return report
    
    def _generate_report(self, video_info: dict, swing_frames: list, 
                        mesh_paths: list) -> dict:
        """
        Generate analysis report
        
        Args:
            video_info: Video metadata
            swing_frames: List of swing segment frames
            mesh_paths: List of exported mesh file paths
        
        Returns:
            Report dictionary
        """
        # Helper to convert numpy types to Python types (must be first!)
        def to_json_serializable(obj):
            if isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, (np.integer, int)):
                return int(obj)
            elif isinstance(obj, (np.floating, float)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [to_json_serializable(item) for item in obj]
            return obj
        
        # Build swing analysis report (include both arms if tracked)
        swing_analysis = {
            'peak_frame': self.swing_info['peak_frame'],
            'peak_time': self.swing_info['peak_time'],
            'start_frame': self.swing_info['start_frame'],
            'end_frame': self.swing_info['end_frame'],
            'duration_seconds': (
                self.swing_info['end_frame'] - self.swing_info['start_frame']
            ) / self.video_processor.fps,
            'max_velocity': self.swing_info['max_velocity'],
            'max_acceleration': self.swing_info['max_acceleration'],
            'side': self.swing_info['side']
        }
        
        # Add both arms data if available
        if self.swing_info.get('both_arms_tracked'):
            swing_analysis['both_arms_tracked'] = True
            swing_analysis['primary_arm'] = self.swing_info.get('primary_arm', {})
            swing_analysis['other_arm'] = self.swing_info.get('other_arm', {})
            swing_analysis['arm_coordination'] = self.swing_info.get('arm_coordination', {})
        else:
            swing_analysis['both_arms_tracked'] = False
        
        report = {
            'video_info': video_info,
            'swing_analysis': swing_analysis,
            'reconstruction': {
                'num_frames': len(swing_frames),
                'num_meshes_exported': len(mesh_paths),
                'mesh_format': 'glb',
                'mesh_directory': str(self.output_dir / 'meshes_3d')
            },
            'outputs': {
                'swing_frames_dir': str(self.output_dir / 'swing_frames'),
                'meshes_dir': str(self.output_dir / 'meshes_3d'),
                'velocity_plot': str(self.output_dir / 'velocity_profile.png'),
                'report': str(self.output_dir / 'analysis_report.json')
            }
        }
        
        # Convert entire report to ensure all numpy types are converted
        report = to_json_serializable(report)
        
        return report
    
    def visualize_poses_on_frames(self, output_subdir: str = 'pose_visualization'):
        """
        Create visualization of detected poses on frames
        
        Args:
            output_subdir: Subdirectory name for output
        """
        if self.frames is None or self.poses is None:
            logger.error("No frames or poses available for visualization")
            return
        
        output_dir = self.output_dir / output_subdir
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Creating pose visualizations...")
        
        for idx, (frame, pose) in enumerate(zip(self.frames, self.poses)):
            if pose is not None:
                vis_frame = self.pose_detector.draw_pose(frame, pose)
                output_path = output_dir / f'pose_{idx:06d}.jpg'
                import cv2
                cv2.imwrite(str(output_path), vis_frame)
        
        logger.info(f"Pose visualizations saved to {output_dir}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Analyze tennis swing videos and generate 3D reconstructions'
    )
    parser.add_argument(
        'video_path',
        type=str,
        help='Path to input tennis video'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for results'
    )
    parser.add_argument(
        '--side',
        type=str,
        choices=['left', 'right'],
        default='right',
        help='Which arm to track (default: right)'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=None,
        help='Target FPS for frame extraction (default: use video FPS)'
    )
    parser.add_argument(
        '--visualize-poses',
        action='store_true',
        help='Generate pose visualization images'
    )
    
    args = parser.parse_args()
    
    # Validate input
    if not Path(args.video_path).exists():
        logger.error(f"Video file not found: {args.video_path}")
        return 1
    
    # Run analysis
    try:
        analyzer = TennisSwingAnalyzer(
            args.video_path,
            output_dir=Path(args.output_dir) if args.output_dir else None
        )
        
        result = analyzer.run_full_pipeline(
            side=args.side,
            extract_fps=args.fps
        )
        
        if not result.get('success', False):
            logger.error(f"Analysis failed: {result.get('error', 'Unknown error')}")
            return 1
        
        # Optional: visualize poses
        if args.visualize_poses:
            analyzer.visualize_poses_on_frames()
        
        logger.info("Analysis completed successfully!")
        logger.info(f"\nNext steps:")
        logger.info(f"1. View 3D models in: {result['outputs']['meshes_dir']}")
        logger.info(f"2. Check analysis report: {result['outputs']['report']}")
        logger.info(f"3. Launch web viewer: python viewer/app.py")
        
        return 0
        
    except Exception as e:
        logger.error(f"Analysis failed with error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())


