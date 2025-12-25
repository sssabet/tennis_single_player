"""
System Test Script
Tests all components of the tennis swing analysis system
"""
import sys
import logging
from pathlib import Path
import numpy as np
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all required packages can be imported"""
    logger.info("Testing imports...")
    
    try:
        import torch
        logger.info(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        logger.warning(f"✗ PyTorch: {e}")
    
    try:
        import cv2
        logger.info(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        logger.error(f"✗ OpenCV: {e}")
        return False
    
    try:
        import mediapipe as mp
        logger.info(f"✓ MediaPipe")
    except ImportError as e:
        logger.error(f"✗ MediaPipe: {e}")
        return False
    
    try:
        import trimesh
        logger.info(f"✓ Trimesh")
    except ImportError as e:
        logger.error(f"✗ Trimesh: {e}")
        return False
    
    try:
        from fastapi import FastAPI
        logger.info(f"✓ FastAPI")
    except ImportError as e:
        logger.error(f"✗ FastAPI: {e}")
        return False
    
    return True


def test_modules():
    """Test that all custom modules can be imported"""
    logger.info("\nTesting custom modules...")
    
    modules = [
        'config',
        'video_processor',
        'pose_detector',
        'swing_detector',
        'sam3d_reconstructor',
        'main'
    ]
    
    for module in modules:
        try:
            __import__(module)
            logger.info(f"✓ {module}")
        except Exception as e:
            logger.error(f"✗ {module}: {e}")
            return False
    
    return True


def test_video_processor():
    """Test video processor with synthetic video"""
    logger.info("\nTesting VideoProcessor...")
    
    try:
        from video_processor import VideoProcessor
        
        # Create a test video
        test_video_path = Path("temp/test_video.mp4")
        test_video_path.parent.mkdir(exist_ok=True)
        
        # Create synthetic video (10 frames, 30 FPS)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(test_video_path), fourcc, 30.0, (640, 480))
        
        for i in range(10):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, f"Frame {i}", (200, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            out.write(frame)
        
        out.release()
        
        # Test processor
        processor = VideoProcessor(str(test_video_path))
        info = processor.get_video_info()
        
        assert info['total_frames'] == 10
        assert info['fps'] == 30.0
        
        frames = processor.extract_segment(0, 5)
        assert len(frames) == 6  # 0 to 5 inclusive
        
        logger.info("✓ VideoProcessor working correctly")
        
        # Cleanup
        test_video_path.unlink()
        
        return True
        
    except Exception as e:
        logger.error(f"✗ VideoProcessor test failed: {e}")
        return False


def test_pose_detector():
    """Test pose detector with synthetic image"""
    logger.info("\nTesting PoseDetector...")
    
    try:
        from pose_detector import PoseDetector
        
        # Create a test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test detector initialization
        detector = PoseDetector()
        
        # Note: This will likely not detect poses in blank image,
        # but we're testing that the detector runs without errors
        result = detector.detect_pose(test_image)
        
        logger.info("✓ PoseDetector initialized and runs")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ PoseDetector test failed: {e}")
        return False


def test_swing_detector():
    """Test swing detector with synthetic data"""
    logger.info("\nTesting SwingDetector...")
    
    try:
        from swing_detector import SwingDetector
        
        detector = SwingDetector(fps=30.0)
        
        # Create synthetic velocity data
        velocities = np.random.rand(100)
        velocities[50] = 5.0  # Create a peak
        
        smoothed = detector.smooth_signal(velocities)
        assert len(smoothed) == len(velocities)
        
        logger.info("✓ SwingDetector working correctly")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ SwingDetector test failed: {e}")
        return False


def test_reconstructor():
    """Test 3D reconstructor"""
    logger.info("\nTesting SAM3DReconstructor...")
    
    try:
        from sam3d_reconstructor import SAM3DReconstructor
        
        reconstructor = SAM3DReconstructor()
        
        # Create test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test reconstruction (will use placeholder)
        reconstruction = reconstructor.reconstruct_frame(test_image)
        
        assert reconstruction is not None
        assert 'vertices' in reconstruction
        assert 'faces' in reconstruction
        
        logger.info("✓ SAM3DReconstructor working correctly")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ SAM3DReconstructor test failed: {e}")
        return False


def test_config():
    """Test configuration"""
    logger.info("\nTesting configuration...")
    
    try:
        from config import OUTPUT_DIR, MODELS_DIR, DATA_DIR, TEMP_DIR
        
        # Check directories exist
        for directory in [OUTPUT_DIR, MODELS_DIR, DATA_DIR, TEMP_DIR]:
            assert directory.exists(), f"Directory not found: {directory}"
        
        logger.info("✓ Configuration valid")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Configuration test failed: {e}")
        return False


def main():
    """Run all tests"""
    logger.info("=" * 60)
    logger.info("TENNIS SWING 3D ANALYSIS - SYSTEM TEST")
    logger.info("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Modules", test_modules),
        ("Configuration", test_config),
        ("VideoProcessor", test_video_processor),
        ("PoseDetector", test_pose_detector),
        ("SwingDetector", test_swing_detector),
        ("Reconstructor", test_reconstructor),
    ]
    
    results = {}
    
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            logger.error(f"Test '{name}' crashed: {e}")
            results[name] = False
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status}: {name}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("\n🎉 All tests passed! System is ready.")
        return 0
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed. Check errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())


