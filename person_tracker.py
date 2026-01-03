"""
Person Tracking Module
Tracks multiple people across frames using IoU-based matching
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging

from config import IOU_TRACKING_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PersonTracker:
    """Track multiple people across video frames using bounding box IoU"""
    
    def __init__(self, iou_threshold: float = IOU_TRACKING_THRESHOLD):
        """
        Initialize person tracker
        
        Args:
            iou_threshold: Minimum IoU to consider as same person
        """
        self.iou_threshold = iou_threshold
        self.next_person_id = 0
        self.active_tracks = {}  # person_id -> last known bbox
        self.track_history = {}  # person_id -> list of (frame_idx, bbox)
        
        logger.info(f"Person tracker initialized (IoU threshold={iou_threshold})")
    
    def calculate_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """
        Calculate IoU (Intersection over Union) between two bounding boxes
        
        Args:
            bbox1: [x1, y1, x2, y2]
            bbox2: [x1, y1, x2, y2]
        
        Returns:
            IoU score (0 to 1)
        """
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        inter_width = max(0, inter_x_max - inter_x_min)
        inter_height = max(0, inter_y_max - inter_y_min)
        inter_area = inter_width * inter_height
        
        # Calculate union
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def match_detections(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """
        Match new detections to existing tracks and assign person IDs
        
        Args:
            detections: List of detection dictionaries (must have 'bbox' key)
            frame_idx: Current frame index
        
        Returns:
            List of detections with updated 'person_id' field
        """
        if not detections:
            return []
        
        # Extract bboxes from detections
        det_bboxes = []
        for det in detections:
            bbox = det.get('bbox')
            if bbox is not None:
                if isinstance(bbox, np.ndarray):
                    bbox = bbox.flatten()[:4]  # Ensure it's 1D and has 4 elements
                det_bboxes.append(bbox)
            else:
                det_bboxes.append(None)
        
        # Match detections to existing tracks
        matched_track_ids = []
        unmatched_detections = []
        
        for det_idx, (det, bbox) in enumerate(zip(detections, det_bboxes)):
            if bbox is None:
                # No bbox, assign new ID
                det['person_id'] = self._get_next_id()
                continue
            
            # Find best matching track
            best_iou = 0
            best_track_id = None
            
            for track_id, track_bbox in self.active_tracks.items():
                if track_id in matched_track_ids:
                    continue  # Already matched
                
                iou = self.calculate_iou(bbox, track_bbox)
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_track_id = track_id
            
            if best_track_id is not None:
                # Match found
                det['person_id'] = best_track_id
                matched_track_ids.append(best_track_id)
                self.active_tracks[best_track_id] = bbox
                
                # Update history
                if best_track_id not in self.track_history:
                    self.track_history[best_track_id] = []
                self.track_history[best_track_id].append((frame_idx, bbox))
            else:
                # New person
                new_id = self._get_next_id()
                det['person_id'] = new_id
                self.active_tracks[new_id] = bbox
                self.track_history[new_id] = [(frame_idx, bbox)]
        
        return detections
    
    def track_sequence(self, reconstructions_sequence: List[List[Dict]]) -> List[List[Dict]]:
        """
        Track people across entire sequence and assign consistent person IDs
        
        Args:
            reconstructions_sequence: List of frames, each containing list of person detections
        
        Returns:
            Same sequence with updated person_id fields
        """
        logger.info(f"Tracking {len(reconstructions_sequence)} frames...")
        
        tracked_sequence = []
        
        for frame_idx, frame_detections in enumerate(reconstructions_sequence):
            if not isinstance(frame_detections, list):
                # Handle single-person or None
                tracked_sequence.append(frame_detections)
                continue
            
            # Match and assign IDs
            tracked_detections = self.match_detections(frame_detections, frame_idx)
            tracked_sequence.append(tracked_detections)
            
            if (frame_idx + 1) % 50 == 0:
                logger.debug(f"Tracked {frame_idx + 1}/{len(reconstructions_sequence)} frames, "
                           f"{len(self.active_tracks)} active tracks")
        
        logger.info(f"Tracking complete: {len(self.active_tracks)} unique persons detected")
        
        return tracked_sequence
    
    def get_person_tracks(self, person_id: int) -> List[Tuple[int, np.ndarray]]:
        """
        Get all tracked positions for a specific person
        
        Args:
            person_id: Person identifier
        
        Returns:
            List of (frame_idx, bbox) tuples
        """
        return self.track_history.get(person_id, [])
    
    def get_all_person_ids(self) -> List[int]:
        """Get list of all tracked person IDs"""
        return list(self.track_history.keys())
    
    def get_track_statistics(self) -> Dict:
        """Get statistics about tracked persons"""
        stats = {
            'num_persons': len(self.track_history),
            'persons': []
        }
        
        for person_id, history in self.track_history.items():
            person_stats = {
                'person_id': person_id,
                'num_frames': len(history),
                'first_frame': history[0][0] if history else -1,
                'last_frame': history[-1][0] if history else -1
            }
            stats['persons'].append(person_stats)
        
        return stats
    
    def _get_next_id(self) -> int:
        """Get next available person ID"""
        person_id = self.next_person_id
        self.next_person_id += 1
        return person_id
    
    def reset(self):
        """Reset tracker state"""
        self.next_person_id = 0
        self.active_tracks = {}
        self.track_history = {}


def extract_person_by_id(reconstructions_sequence: List[List[Dict]], 
                        person_id: int) -> List[Optional[Dict]]:
    """
    Extract a single person's data across all frames
    
    Args:
        reconstructions_sequence: Multi-person reconstruction sequence
        person_id: Target person ID
    
    Returns:
        List with one reconstruction per frame (None if person not in frame)
    """
    person_sequence = []
    
    for frame_detections in reconstructions_sequence:
        if not isinstance(frame_detections, list):
            person_sequence.append(None)
            continue
        
        # Find person in this frame
        person_found = None
        for detection in frame_detections:
            if detection.get('person_id') == person_id:
                person_found = detection
                break
        
        person_sequence.append(person_found)
    
    return person_sequence


def main():
    """Test person tracker"""
    # Simulate some detections
    test_sequence = [
        # Frame 0: 2 people
        [
            {'bbox': np.array([100, 100, 200, 300]), 'data': 'person1_frame0'},
            {'bbox': np.array([300, 100, 400, 300]), 'data': 'person2_frame0'}
        ],
        # Frame 1: Same 2 people, slightly moved
        [
            {'bbox': np.array([105, 105, 205, 305]), 'data': 'person1_frame1'},
            {'bbox': np.array([305, 105, 405, 305]), 'data': 'person2_frame1'}
        ],
        # Frame 2: Person 1 left, person 2 stays
        [
            {'bbox': np.array([310, 110, 410, 310]), 'data': 'person2_frame2'}
        ],
        # Frame 3: Person 2 stays, new person 3 appears
        [
            {'bbox': np.array([315, 115, 415, 315]), 'data': 'person2_frame3'},
            {'bbox': np.array([500, 100, 600, 300]), 'data': 'person3_frame3'}
        ]
    ]
    
    tracker = PersonTracker()
    tracked = tracker.track_sequence(test_sequence)
    
    print("\nTracking Results:")
    for frame_idx, frame in enumerate(tracked):
        print(f"\nFrame {frame_idx}:")
        for detection in frame:
            print(f"  Person {detection['person_id']}: {detection['data']}")
    
    print("\nTrack Statistics:")
    stats = tracker.get_track_statistics()
    print(f"Total persons: {stats['num_persons']}")
    for person in stats['persons']:
        print(f"  Person {person['person_id']}: frames {person['first_frame']}-{person['last_frame']} "
              f"({person['num_frames']} frames)")


if __name__ == "__main__":
    main()







