"""
3D Body Reconstruction Module
Integrates with SAM3D Body for real 3D human reconstruction
"""
import numpy as np
import cv2
import trimesh
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging
import json
import sys
import torch

# Add SAM3D Body to path (optional - only if sam3d_repo exists)
sam3d_path = Path(__file__).parent / "sam3d_repo"
SAM3D_AVAILABLE = sam3d_path.exists() and (sam3d_path / "sam_3d_body").exists()
if SAM3D_AVAILABLE and str(sam3d_path) not in sys.path:
    sys.path.insert(0, str(sam3d_path))

from config import IMAGE_SIZE, RENDER_RESOLUTION, MODELS_DIR, OUTPUT_DIR, ENABLE_MULTI_PERSON, MAX_PERSONS, MIN_PERSON_CONFIDENCE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SAM3DReconstructor:
    """
    3D Body Reconstruction using SAM3D Body or compatible models
    
    This class provides a unified interface for 3D human body reconstruction.
    It can be adapted to use different backend models (SAM3D, HMR2.0, 4D-Humans, etc.)
    """
    
    def __init__(self, model_path: Optional[Path] = None, device: str = 'auto', use_detector: bool = True, 
                 multi_person: bool = ENABLE_MULTI_PERSON):
        """
        Initialize 3D reconstructor with real SAM3D Body
        
        Args:
            model_path: Path to model weights
            device: 'cpu', 'cuda', or 'auto'
            use_detector: Whether to use YOLO for person detection
            multi_person: Enable multi-person reconstruction
        """
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model_path = model_path or MODELS_DIR / "sam3d_body" / "model.ckpt"
        
        self.model = None
        self.estimator = None
        self.is_initialized = False
        self.faces = None
        self.detector = None
        self.use_detector = use_detector
        self.multi_person = multi_person
        
        logger.info(f"SAM3D Body Reconstructor initialized (device={self.device})")
        logger.info(f"Model path: {self.model_path}")
        logger.info(f"Person detector: {'enabled' if use_detector else 'disabled'}")
        logger.info(f"Multi-person mode: {'enabled' if multi_person else 'disabled'}")
    
    def initialize_model(self):
        """
        Initialize the real SAM3D Body model
        """
        if not SAM3D_AVAILABLE:
            logger.warning("SAM3D Body repository not found. Using placeholder mode.")
            logger.info("To enable SAM3D Body, clone the repository:")
            logger.info("  git clone https://github.com/facebookresearch/sam-3d-body.git sam3d_repo")
            self.is_initialized = False
            return
        
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"SAM3D Body checkpoint not found at: {self.model_path}\n"
                    f"Please download from: https://huggingface.co/facebook/sam-3d-body-dinov3"
                )
            
            logger.info("Loading SAM3D Body model...")
            
            # Import SAM3D Body
            from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
            
            # Load model
            torch_device = torch.device(self.device)
            
            # Check for MHR model (hand refinement)
            mhr_path = self.model_path.parent / "assets" / "mhr_model.pt"
            if not mhr_path.exists():
                mhr_path = None
                logger.info("MHR model not found - hand refinement disabled")
            
            self.model, model_cfg = load_sam_3d_body(
                str(self.model_path),
                device=torch_device,
                mhr_path=str(mhr_path) if mhr_path else None
            )
            
            # Create estimator
            self.estimator = SAM3DBodyEstimator(
                sam_3d_body_model=self.model,
                model_cfg=model_cfg,
                human_detector=None,  # We provide bboxes from pose detection
                human_segmentor=None,  # Optional
                fov_estimator=None    # We'll use default FOV
            )
            
            # Get faces for mesh export
            self.faces = self.estimator.faces
            
            self.is_initialized = True
            logger.info("✓ SAM3D Body model loaded successfully!")
            
            # Initialize YOLO detector if requested
            if self.use_detector:
                try:
                    from ultralytics import YOLO
                    self.detector = YOLO('yolov8n.pt')  # Nano model (fast)
                    logger.info("✓ YOLO person detector loaded")
                except Exception as e:
                    logger.warning(f"Could not load YOLO detector: {e}")
                    self.detector = None
            
        except Exception as e:
            logger.error(f"Failed to initialize SAM3D Body: {e}")
            logger.error("Falling back to placeholder mode")
            self.is_initialized = False
            raise
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for reconstruction
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            Preprocessed image
        """
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        image_resized = cv2.resize(image_rgb, (IMAGE_SIZE, IMAGE_SIZE))
        
        # Normalize (adjust based on model requirements)
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        return image_normalized
    
    def reconstruct_frame(self, image: np.ndarray, 
                         pose_data: Optional[Dict] = None) -> Optional[Dict]:
        """
        Reconstruct 3D body from a single frame using SAM3D Body
        
        Args:
            image: Input frame (BGR format)
            pose_data: Optional pose data from MediaPipe (provides better bbox)
        
        Returns:
            If multi_person=False: Dictionary containing 3D reconstruction data
            If multi_person=True: List of dictionaries, one per detected person
            Each dictionary contains:
            - vertices: 3D mesh vertices  
            - faces: Mesh faces
            - joints: 3D joint positions
            - camera: Camera parameters
            - bbox: Bounding box
            - person_id: Person identifier (multi-person only)
        """
        if not self.is_initialized:
            self.initialize_model()
        
        if not self.is_initialized or self.estimator is None:
            # Fallback to placeholder if model failed to load
            logger.warning("Using placeholder - SAM3D Body not available")
            return self._create_placeholder_reconstruction(image, pose_data)
        
        try:
            # SAM3D expects RGB format when passing numpy array
            # OpenCV loads as BGR, so convert
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Get bounding box - try YOLO first, then MediaPipe, then full image
            h, w = image_rgb.shape[:2]
            
            # Try YOLO detector first (best results)
            person_confs = []
            if self.detector is not None:
                try:
                    results = self.detector(image_rgb, verbose=False, classes=[0])  # class 0 = person
                    if len(results) > 0 and len(results[0].boxes) > 0:
                        boxes_data = results[0].boxes.xyxy.cpu().numpy()
                        confs = results[0].boxes.conf.cpu().numpy()
                        
                        if self.multi_person:
                            # Use ALL person detections above confidence threshold
                            valid_indices = confs >= MIN_PERSON_CONFIDENCE
                            boxes_data = boxes_data[valid_indices]
                            confs = confs[valid_indices]
                            
                            # Sort by confidence and limit to MAX_PERSONS
                            sorted_indices = np.argsort(confs)[::-1][:MAX_PERSONS]
                            bboxes = boxes_data[sorted_indices].astype(np.float32)
                            person_confs = confs[sorted_indices].tolist()
                            logger.debug(f"Using YOLO: {len(bboxes)} persons detected")
                        else:
                            # Single person mode: use the most confident detection
                            best_idx = np.argmax(confs)
                            bbox = boxes_data[best_idx]
                            bboxes = np.array([bbox], dtype=np.float32)
                            person_confs = [float(confs[best_idx])]
                            logger.debug(f"Using YOLO bbox: {bbox}, conf={confs[best_idx]:.2f}")
                    else:
                        raise ValueError("No person detected by YOLO")
                except Exception as e:
                    logger.debug(f"YOLO detection failed: {e}, trying MediaPipe bbox")
                    self.detector = None  # Disable for next frames
            
            # Fallback to MediaPipe-based bbox
            if 'bboxes' not in locals() and pose_data and pose_data.get('landmarks'):
                landmarks = pose_data['landmarks']
                x_coords = [lm['x'] * w for lm in landmarks]
                y_coords = [lm['y'] * h for lm in landmarks]
                
                # Add margin (20%)
                margin_x = (max(x_coords) - min(x_coords)) * 0.2
                margin_y = (max(y_coords) - min(y_coords)) * 0.2
                
                x_min = max(0, min(x_coords) - margin_x)
                y_min = max(0, min(y_coords) - margin_y)
                x_max = min(w, max(x_coords) + margin_x)
                y_max = min(h, max(y_coords) + margin_y)
                
                bboxes = np.array([[x_min, y_min, x_max, y_max]], dtype=np.float32)
                logger.debug(f"Using MediaPipe-based bbox: {bboxes[0]}")
            
            # Last resort: use full image bbox
            if 'bboxes' not in locals():
                bboxes = np.array([[0, 0, w, h]], dtype=np.float32)
                logger.debug("Using full-image bbox")
            
            # Process with SAM3D Body
            outputs = self.estimator.process_one_image(
                image_rgb,
                bboxes=bboxes,  # Provide full-image bbox
                bbox_thr=0.5,
                use_mask=False,
                inference_type='body'  # Body-only inference (faster)
            )
            
            if outputs is None or len(outputs) == 0:
                logger.warning("No body detected by SAM3D Body")
                if self.multi_person:
                    return []
                return self._create_placeholder_reconstruction(image, pose_data)
            
            # Extract reconstruction data (convert tensors to numpy if needed)
            def to_numpy(x):
                if hasattr(x, 'cpu'):
                    return x.cpu().numpy()
                return np.array(x) if not isinstance(x, np.ndarray) else x
            
            # Process all outputs (multi-person) or just first one (single-person)
            outputs_to_process = outputs if self.multi_person else [outputs[0] if isinstance(outputs, list) else outputs]
            
            reconstructions = []
            for person_idx, output in enumerate(outputs_to_process):
                vertices = to_numpy(output['pred_vertices'])
                joints = to_numpy(output['pred_keypoints_3d'])
                cam_t = to_numpy(output['pred_cam_t'])
                focal_length = float(to_numpy(output['focal_length']))
                
                # Use the INPUT bbox (from YOLO/MediaPipe), not the output bbox from SAM3D
                # The output bbox might be modified by SAM3D, but we want the original detection bbox
                # for correct positioning in the scene
                if person_idx < len(bboxes):
                    input_bbox = bboxes[person_idx].copy() if hasattr(bboxes[person_idx], 'copy') else bboxes[person_idx]
                    logger.debug(f"Frame reconstruction: person_idx={person_idx}, using input bbox={input_bbox}")
                else:
                    # Fallback to output bbox if input bbox not available
                    input_bbox = to_numpy(output.get('bbox', [0, 0, w, h]))
                    logger.warning(f"Frame reconstruction: person_idx={person_idx}, input bbox not available, using output bbox={input_bbox}")
                
                reconstruction = {
                    'vertices': vertices,
                    'faces': self.faces,
                    'joints': joints,
                    'camera': {
                        'focal_length': focal_length,
                        'translation': cam_t.tolist() if hasattr(cam_t, 'tolist') else list(cam_t)
                    },
                    'is_placeholder': False,
                    'bbox': input_bbox,  # Use original input bbox for correct positioning
                    'person_id': person_idx,  # Temporary ID (will be updated by tracker)
                    'confidence': person_confs[person_idx] if person_idx < len(person_confs) else 1.0
                }
                reconstructions.append(reconstruction)
            
            # Return list for multi-person, single dict for single-person
            if self.multi_person:
                return reconstructions
            else:
                return reconstructions[0] if reconstructions else self._create_placeholder_reconstruction(image, pose_data)
            
        except Exception as e:
            logger.error(f"SAM3D Body reconstruction failed: {e}")
            logger.debug("Falling back to placeholder", exc_info=True)
            return self._create_placeholder_reconstruction(image, pose_data)
    
    def reconstruct_sequence(self, images: List[np.ndarray], 
                           poses: List[Optional[Dict]] = None) -> List[Optional[Dict]]:
        """
        Reconstruct 3D bodies from a sequence of frames
        
        Args:
            images: List of input frames
            poses: Optional list of pose data
        
        Returns:
            If multi_person=False: List[Optional[Dict]] - one reconstruction per frame
            If multi_person=True: List[List[Dict]] - list of persons per frame
        """
        if poses is None:
            poses = [None] * len(images)
        
        reconstructions = []
        
        logger.info(f"Reconstructing {len(images)} frames...")
        
        for idx, (image, pose) in enumerate(zip(images, poses)):
            reconstruction = self.reconstruct_frame(image, pose)
            reconstructions.append(reconstruction)
            
            if (idx + 1) % 10 == 0:
                if self.multi_person:
                    total_persons = sum(len(r) if isinstance(r, list) else 0 for r in reconstructions)
                    logger.debug(f"Reconstructed {idx + 1}/{len(images)} frames ({total_persons} total persons)")
                else:
                    logger.debug(f"Reconstructed {idx + 1}/{len(images)} frames")
        
        if self.multi_person:
            total_persons = sum(len(r) if isinstance(r, list) else 0 for r in reconstructions)
            logger.info(f"Reconstruction complete: {len(reconstructions)} frames, {total_persons} total person instances")
        else:
            logger.info(f"Reconstruction complete: {len(reconstructions)} frames")
        
        return reconstructions
    
    def _create_placeholder_reconstruction(self, image: np.ndarray, 
                                          pose_data: Optional[Dict]) -> Dict:
        """
        Create a placeholder reconstruction for testing
        Uses pose data to create a simple stick figure mesh
        
        Args:
            image: Input image
            pose_data: Pose detection data
        
        Returns:
            Placeholder reconstruction dictionary
        """
        if pose_data is None:
            # Return minimal placeholder
            return {
                'vertices': np.zeros((1, 3)),
                'faces': np.zeros((1, 3), dtype=np.int32),
                'joints': np.zeros((33, 3)),
                'camera': {'focal_length': 5000, 'translation': [0, 0, 0]},
                'is_placeholder': True
            }
        
        # Extract 3D positions from pose data
        joints = []
        for landmark in pose_data['landmarks']:
            # Use normalized coordinates and estimated depth
            joints.append([
                landmark['x'] - 0.5,  # Center around origin
                landmark['y'] - 0.5,
                landmark['z']
            ])
        
        joints = np.array(joints)
        
        # Create simple mesh connecting joints
        vertices = joints.copy()
        
        # Create proper skeleton connections
        connections = [
            # Face
            (0, 1), (1, 2), (2, 3), (3, 7),  # Left face
            (0, 4), (4, 5), (5, 6), (6, 8),  # Right face
            # Torso
            (11, 12),  # Shoulders
            (11, 23), (12, 24),  # Shoulder to hips
            (23, 24),  # Hips
            # Left arm
            (11, 13), (13, 15), (15, 19), (15, 21),  # Shoulder to hand
            # Right arm
            (12, 14), (14, 16), (16, 20), (16, 22),  # Shoulder to hand
            # Left leg
            (23, 25), (25, 27), (27, 29), (27, 31),  # Hip to foot
            # Right leg
            (24, 26), (26, 28), (28, 30), (28, 32),  # Hip to foot
        ]
        
        # Create tube-like geometry around each connection
        faces = []
        for i, (start, end) in enumerate(connections):
            if start < len(vertices) and end < len(vertices):
                # Create a simple triangle for each connection
                # This creates a visible "stick figure"
                mid = (vertices[start] + vertices[end]) / 2
                vertices = np.vstack([vertices, [mid]])
                mid_idx = len(vertices) - 1
                
                faces.append([start, end, mid_idx])
        
        if not faces:
            faces = [[0, 1, 2]]  # Fallback minimal face
        
        faces = np.array(faces, dtype=np.int32)
        
        return {
            'vertices': vertices,
            'faces': np.array(faces, dtype=np.int32),
            'joints': joints,
            'camera': {
                'focal_length': 5000,
                'translation': [0, 0, 2]
            },
            'is_placeholder': True
        }
    
    def export_mesh(self, reconstruction: Dict, output_path: Path, 
                   format: str = 'glb') -> Path:
        """
        Export 3D mesh to file
        
        Args:
            reconstruction: Reconstruction data
            output_path: Output file path
            format: Output format ('glb', 'obj', 'ply')
        
        Returns:
            Path to saved file
        """
        vertices = reconstruction['vertices']
        faces = reconstruction['faces']
        
        # Create trimesh object
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Export based on format
        if format == 'glb':
            mesh.export(str(output_path), file_type='glb')
        elif format == 'obj':
            mesh.export(str(output_path), file_type='obj')
        elif format == 'ply':
            mesh.export(str(output_path), file_type='ply')
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Exported mesh to {output_path}")
        
        return output_path
    
    def export_sequence(self, reconstructions: List[Dict], 
                       output_dir: Path, 
                       prefix: str = 'frame',
                       format: str = 'glb') -> List[Path]:
        """
        Export a sequence of meshes
        
        Args:
            reconstructions: List of reconstruction results (single or multi-person)
            output_dir: Output directory
            prefix: Filename prefix
            format: Output format
        
        Returns:
            List of saved file paths
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = []
        
        logger.info(f"Exporting {len(reconstructions)} frames...")
        
        for frame_idx, reconstruction in enumerate(reconstructions):
            if reconstruction is None:
                continue
            
            # Handle multi-person (list) or single-person (dict)
            if isinstance(reconstruction, list):
                # Multi-person: export each person separately
                for person_idx, person_recon in enumerate(reconstruction):
                    if person_recon is None:
                        continue
                    
                    person_id = person_recon.get('person_id', person_idx)
                    output_path = output_dir / f"{prefix}_{frame_idx:06d}_person{person_id}.{format}"
                    
                    try:
                        path = self.export_mesh(person_recon, output_path, format)
                        saved_paths.append(path)
                    except Exception as e:
                        logger.warning(f"Failed to export frame {frame_idx}, person {person_id}: {e}")
            else:
                # Single-person: export as before
                output_path = output_dir / f"{prefix}_{frame_idx:06d}.{format}"
                
                try:
                    path = self.export_mesh(reconstruction, output_path, format)
                    saved_paths.append(path)
                except Exception as e:
                    logger.warning(f"Failed to export frame {frame_idx}: {e}")
        
        logger.info(f"Exported {len(saved_paths)} meshes to {output_dir}")
        
        return saved_paths
    
    def save_metadata(self, reconstructions: List[Dict], output_path: Path):
        """
        Save reconstruction metadata to JSON
        
        Args:
            reconstructions: List of reconstruction results (single or multi-person)
            output_path: Output JSON path
        """
        metadata = {
            'num_frames': len(reconstructions),
            'multi_person': self.multi_person,
            'frames': []
        }
        
        for frame_idx, recon in enumerate(reconstructions):
            if recon is None:
                continue
            
            # Handle multi-person (list) or single-person (dict)
            if isinstance(recon, list):
                # Multi-person frame
                persons_meta = []
                for person_recon in recon:
                    if person_recon is None:
                        continue
                    
                    person_meta = {
                        'person_id': person_recon.get('person_id', -1),
                        'num_vertices': len(person_recon['vertices']),
                        'num_faces': len(person_recon['faces']),
                        'num_joints': len(person_recon['joints']),
                        'joints_3d': person_recon['joints'].tolist() if 'joints' in person_recon else [],
                        'camera': person_recon.get('camera', {}),
                        'bbox': person_recon.get('bbox', []).tolist() if hasattr(person_recon.get('bbox', []), 'tolist') else person_recon.get('bbox', []),
                        'confidence': person_recon.get('confidence', 1.0),
                        'is_placeholder': person_recon.get('is_placeholder', False)
                    }
                    persons_meta.append(person_meta)
                
                frame_meta = {
                    'frame_index': frame_idx,
                    'num_persons': len(persons_meta),
                    'persons': persons_meta
                }
            else:
                # Single-person frame
                frame_meta = {
                    'frame_index': frame_idx,
                    'num_persons': 1,
                    'num_vertices': len(recon['vertices']),
                    'num_faces': len(recon['faces']),
                    'num_joints': len(recon['joints']),
                    'joints_3d': recon['joints'].tolist() if 'joints' in recon else [],
                    'camera': recon.get('camera', {}),
                    'is_placeholder': recon.get('is_placeholder', False)
                }
            
            metadata['frames'].append(frame_meta)
        
        with open(output_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved metadata to {output_path}")


def main():
    """Test reconstructor"""
    import sys
    from video_processor import VideoProcessor
    from pose_detector import PoseDetector
    
    if len(sys.argv) < 2:
        print("Usage: python sam3d_reconstructor.py <video_path>")
        return
    
    video_path = sys.argv[1]
    
    # Load video and extract frames
    processor = VideoProcessor(video_path)
    frames = processor.extract_segment(0, 10)
    
    # Detect poses
    pose_detector = PoseDetector()
    poses = pose_detector.process_video_frames(frames)
    
    # Reconstruct 3D
    reconstructor = SAM3DReconstructor()
    reconstructions = reconstructor.reconstruct_sequence(frames, poses)
    
    # Export
    output_dir = OUTPUT_DIR / "test_reconstruction"
    saved_paths = reconstructor.export_sequence(reconstructions, output_dir)
    
    print(f"Exported {len(saved_paths)} 3D meshes to {output_dir}")
    
    # Save metadata
    reconstructor.save_metadata(reconstructions, output_dir / "metadata.json")


if __name__ == "__main__":
    main()

