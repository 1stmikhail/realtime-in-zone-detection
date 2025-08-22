import argparse
import time
import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Set

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# // IMPROVEMENT: Centralized logging for better debugging and monitoring.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Attempt import, handle if supervision is not installed
try:
    import supervision as sv
except ImportError:
    logging.error("The 'supervision' library is not found. Please install it: pip install supervision")
    exit()

# --- Configuration & Constants ---

# // IMPROVEMENT: Using a dataclass to hold settings. Makes passing configuration around cleaner.
from dataclasses import dataclass

@dataclass
class Settings:
    rtsp_url: str
    zone_configuration_path: str
    weights: str
    device: str
    confidence: float
    iou: float
    classes: List[int]
    display_width: int
    enable_heatmap: bool
    output_video_path: Optional[str]
    output_excel_path: Optional[str]
    output_heatmap_path: Optional[str]

# // IMPROVEMENT: Constants are clearly defined at the top.
COLORS = sv.ColorPalette.from_hex(["#E6194B", "#3CB44B", "#FFE119", "#3C76D1"])
MAIN_WINDOW_NAME = "Processed Stream"
DEFAULT_VIDEO_FPS = 25.0
TRACKER_INACTIVITY_LIMIT_SECONDS = 5 # Seconds of inactivity before a tracker is purged

# --- Core Logic Classes ---

# // REFACTOR: The timer logic is now part of a more robust TrackerManager.
class TrackerManager:
    """Manages trackers, their time in zones, and handles inactivity."""

    def __init__(self, video_fps: float, inactivity_limit_seconds: float):
        self.video_fps = max(video_fps, 1.0)
        self.inactivity_frame_limit = int(inactivity_limit_seconds * self.video_fps)
        
        # tracker_id -> frame_count
        self.frames_in_zone: Dict[int, int] = {}
        # tracker_id -> last_seen_frame_index
        self.last_seen_frame: Dict[int, int] = {}
        # Set of all unique tracker IDs ever seen in this zone
        self.all_ever_in_zone: Set[int] = set()
        
    def update(self, detections_in_zone: sv.Detections, current_frame_index: int) -> List[float]:
        """
        Updates trackers for the current frame, calculates their time in the zone, and purges inactive ones.
        Returns a list of times (in seconds) for each detection currently in the zone.
        """
        if detections_in_zone.tracker_id is None:
            self._purge_inactive(current_frame_index)
            return []

        active_ids = set(detections_in_zone.tracker_id)
        times_in_zone_seconds = []

        for tracker_id in active_ids:
            tid = int(tracker_id)
            self.frames_in_zone[tid] = self.frames_in_zone.get(tid, 0) + 1
            self.last_seen_frame[tid] = current_frame_index
            self.all_ever_in_zone.add(tid)
            
            frame_count = self.frames_in_zone.get(tid, 0)
            times_in_zone_seconds.append(frame_count / self.video_fps)

        self._purge_inactive(current_frame_index)
        return times_in_zone_seconds

    def _purge_inactive(self, current_frame_index: int):
        """Removes trackers that have not been seen for a specified number of frames."""
        inactive_ids = [
            tid for tid, last_frame in self.last_seen_frame.items()
            if current_frame_index - last_frame > self.inactivity_frame_limit
        ]
        if inactive_ids:
            for tid in inactive_ids:
                del self.frames_in_zone[tid]
                del self.last_seen_frame[tid]
            logging.info(f"Purged {len(inactive_ids)} inactive trackers.")

    def get_final_times(self) -> Dict[int, float]:
        """Returns the final calculated times for all trackers that ever entered the zone."""
        final_times = {}
        # // IMPROVEMENT: Final times are now correctly calculated only for trackers that have been seen.
        for tracker_id in self.all_ever_in_zone:
            # Check if tracker is still active or was purged
            if tracker_id in self.frames_in_zone:
                final_times[tracker_id] = self.frames_in_zone[tracker_id] / self.video_fps
        return final_times

# // REFACTOR: The entire logic is encapsulated in a VideoProcessor class.
class VideoProcessor:
    """Handles video stream processing, object detection, tracking, and annotation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = self._load_model()
        self.zones = self._load_zones()
        
        self.resolution_wh: Optional[Tuple[int, int]] = None
        self.video_fps = DEFAULT_VIDEO_FPS
        
        self.tracker = sv.BoTSORT()
        self.fps_monitor = sv.FPSMonitor()
        
        # Annotators will be initialized on the first frame
        self.box_annotator: Optional[sv.BoxAnnotator] = None
        self.label_annotator: Optional[sv.LabelAnnotator] = None
        self.zone_annotators: List[sv.PolygonZoneAnnotator] = []
        self.heat_map_annotator: Optional[sv.HeatMapAnnotator] = None
        
        # // IMPROVEMENT: One TrackerManager per zone, held in a list.
        self.tracker_managers: List[TrackerManager] = []
        
        self.frame_index = 0
        
    def _load_model(self) -> YOLO:
        """Loads the YOLO model."""
        try:
            model = YOLO(self.settings.weights)
            model.to(self.settings.device)
            logging.info(f"Model '{self.settings.weights}' loaded on device '{self.settings.device}'.")
            logging.info(f"Model Class Names: {model.names}")
            return model
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            raise

    def _load_zones(self) -> List[sv.PolygonZone]:
        """Loads polygon zones from the configuration file."""
        try:
            with open(self.settings.zone_configuration_path, 'r') as f:
                config = json.load(f)
            if not isinstance(config, list):
                raise ValueError(f"Expected JSON root to be a list, but got {type(config)}")
            
            polygons = [np.array(coords, dtype=np.int32) for coords in config]
            if not polygons:
                raise ValueError("No zones found in the configuration file.")
                
            logging.info(f"Successfully loaded {len(polygons)} polygon zones.")
            return [sv.PolygonZone(polygon=p, triggering_anchors=(sv.Position.BOTTOM_CENTER,)) for p in polygons]
        except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
            logging.error(f"Error loading zones from '{self.settings.zone_configuration_path}': {e}")
            raise

    def process_video(self):
        """Main loop to process the video stream."""
        cap = cv2.VideoCapture(self.settings.rtsp_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            logging.error(f"Could not open video stream: {self.settings.rtsp_url}")
            return

        video_writer = None
        original_image_for_heatmap = None
        heatmap_canvas = None

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    logging.warning("Failed to grab frame. End of stream or stream error.")
                    break # Or implement reconnection logic here

                if self.resolution_wh is None:
                    self.resolution_wh = (frame.shape[1], frame.shape[0])
                    self._initialize_stream_properties(cap, self.resolution_wh)
                    video_writer = self._initialize_video_writer(self.resolution_wh)
                    if self.settings.enable_heatmap:
                        original_image_for_heatmap = frame.copy()
                        heatmap_canvas = np.zeros_like(frame, dtype=np.uint8)
                
                annotated_frame = self._process_frame(frame, heatmap_canvas)

                self._display_and_write_frame(annotated_frame, video_writer)
                
                self.frame_index += 1
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logging.info("'q' pressed, exiting.")
                    break
        
        except KeyboardInterrupt:
            logging.info("Ctrl+C pressed, exiting gracefully.")
        finally:
            self._release_resources(cap, video_writer, original_image_for_heatmap, heatmap_canvas)

    def _initialize_stream_properties(self, cap: cv2.VideoCapture, resolution: Tuple[int, int]):
        """Initializes annotators and other properties based on the first frame."""
        width, height = resolution
        
        # Get Video FPS
        current_fps = cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = current_fps if 0 < current_fps < 100 else DEFAULT_VIDEO_FPS
        logging.info(f"Video FPS detected: {self.video_fps:.2f}")

        # // IMPROVEMENT: Tracker managers are now initialized with the correct FPS.
        self.tracker_managers = [TrackerManager(self.video_fps, TRACKER_INACTIVITY_LIMIT_SECONDS) for _ in self.zones]

        thickness = sv.calculate_optimal_line_thickness(resolution_wh=resolution)
        text_scale = sv.calculate_optimal_text_scale(resolution_wh=resolution)

        self.box_annotator = sv.BoxAnnotator(color=COLORS, thickness=thickness)
        self.label_annotator = sv.LabelAnnotator(color=COLORS, text_color=sv.Color.WHITE, text_scale=text_scale)
        self.zone_annotators = [
            sv.PolygonZoneAnnotator(zone=z, color=COLORS.by_idx(i), thickness=thickness, text_thickness=thickness, text_scale=text_scale)
            for i, z in enumerate(self.zones)
        ]
        if self.settings.enable_heatmap:
            self.heat_map_annotator = sv.HeatMapAnnotator(position=sv.Position.BOTTOM_CENTER, opacity=0.5, radius=25)
            logging.info("Heatmap enabled and initialized.")
            
        logging.info(f"Frame resolution detected: {resolution}. Annotators initialized.")

    def _initialize_video_writer(self, resolution: Tuple[int, int]) -> Optional[cv2.VideoWriter]:
        """Initializes the video writer if an output path is provided."""
        if not self.settings.output_video_path:
            return None
        
        width, height = resolution
        display_height = int(height * (self.settings.display_width / width))
        output_size = (self.settings.display_width, display_height)
        
        writer = cv2.VideoWriter(
            self.settings.output_video_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            self.video_fps,
            output_size
        )
        if writer.isOpened():
            logging.info(f"Output video will be saved to '{self.settings.output_video_path}' at {self.video_fps:.2f} FPS.")
        else:
            logging.error(f"Could not open video writer for path: {self.settings.output_video_path}")
            return None
        return writer

    def _process_frame(self, frame: np.ndarray, heatmap_canvas: Optional[np.ndarray]) -> np.ndarray:
        """Runs inference, tracking, and annotation on a single frame."""
        self.fps_monitor.tick()
        annotated_frame = frame.copy()

        # Inference and Tracking
        results = self.model(frame, imgsz=640, half=True, verbose=False, conf=self.settings.confidence, iou=self.settings.iou)[0]
        all_detections = sv.Detections.from_ultralytics(results)
        
        if self.settings.classes:
            class_mask = np.isin(all_detections.class_id, self.settings.classes)
            all_detections = all_detections[class_mask]
            
        tracked_detections = self.tracker.update_with_detections(detections=all_detections)

        # Annotate Zones and In-Zone Detections
        detections_in_any_zone_mask = np.zeros(len(tracked_detections), dtype=bool)

        for i, zone in enumerate(self.zones):
            detections_in_zone_mask = zone.trigger(detections=tracked_detections)
            detections_in_zone = tracked_detections[detections_in_zone_mask]
            detections_in_any_zone_mask = np.logical_or(detections_in_any_zone_mask, detections_in_zone_mask)
            
            # // REFACTOR: Using the new TrackerManager to update and get times.
            times = self.tracker_managers[i].update(detections_in_zone, self.frame_index)

            if len(detections_in_zone) > 0:
                labels = [
                    f"#{tid} {self.model.names[cid]} {int(t // 60):02d}:{int(t % 60):02d}"
                    for (_, _, _, cid, tid, _), t in zip(detections_in_zone, times)
                ]
                annotated_frame = self.box_annotator.annotate(annotated_frame, detections_in_zone)
                annotated_frame = self.label_annotator.annotate(annotated_frame, detections_in_zone, labels)
        
        # Heatmap
        if self.settings.enable_heatmap and self.heat_map_annotator and heatmap_canvas is not None:
            detections_in_any_zone = tracked_detections[detections_in_any_zone_mask]
            heatmap_canvas = self.heat_map_annotator.annotate(heatmap_canvas, detections_in_any_zone)
            annotated_frame = cv2.addWeighted(annotated_frame, 0.7, heatmap_canvas, 0.3, 0)
            
        # Annotate zone polygons
        for annotator in self.zone_annotators:
            annotated_frame = annotator.annotate(scene=annotated_frame)
            
        # Add FPS display
        proc_fps_text = f"PROC FPS: {self.fps_monitor.fps:.1f}"
        cv2.putText(annotated_frame, proc_fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated_frame, proc_fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        return annotated_frame

    def _display_and_write_frame(self, frame: np.ndarray, writer: Optional[cv2.VideoWriter]):
        """Resizes frame for display, shows it, and writes to video file."""
        display_frame = frame
        if self.resolution_wh and self.settings.display_width > 0:
            h, w = self.resolution_wh[1], self.resolution_wh[0]
            aspect_ratio = h / w
            display_h = int(self.settings.display_width * aspect_ratio)
            display_frame = cv2.resize(frame, (self.settings.display_width, display_h))
        
        cv2.imshow(MAIN_WINDOW_NAME, display_frame)
        if writer:
            writer.write(display_frame)

    def _release_resources(self, cap, writer, original_image, heatmap_canvas):
        """Cleans up resources and saves final outputs."""
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        logging.info("Video stream and windows released.")

        if self.settings.enable_heatmap and self.settings.output_heatmap_path and original_image is not None:
            self._save_heatmap(original_image, heatmap_canvas)
            
        if self.settings.output_excel_path:
            self._save_excel_data()

    def _save_heatmap(self, original_image: np.ndarray, heatmap_canvas: np.ndarray):
        """Saves the final heatmap image."""
        try:
            heatmap_colored = cv2.applyColorMap(cv2.convertScaleAbs(heatmap_canvas, alpha=15), cv2.COLORMAP_JET)
            final_heatmap = cv2.addWeighted(original_image, 0.6, heatmap_colored, 0.4, 0)
            cv2.imwrite(self.settings.output_heatmap_path, final_heatmap)
            logging.info(f"Final heatmap saved to: {self.settings.output_heatmap_path}")
        except Exception as e:
            logging.error(f"Error saving heatmap image: {e}")

    def _save_excel_data(self):
        """Aggregates time data from all zones and saves to an Excel file."""
        # // IMPROVEMENT: Simplified and more accurate final time aggregation.
        final_times_all_zones: Dict[int, float] = {}
        for manager in self.tracker_managers:
            for tracker_id, time_spent in manager.get_final_times().items():
                final_times_all_zones[tracker_id] = max(final_times_all_zones.get(tracker_id, 0.0), time_spent)
        
        if not final_times_all_zones:
            logging.warning("No time data was recorded to save.")
            return

        df_data = {
            'Tracker ID': list(final_times_all_zones.keys()),
            'Total Time Spent in Any Zone (s)': [round(t, 2) for t in final_times_all_zones.values()]
        }
        df = pd.DataFrame(df_data).sort_values(by='Tracker ID')
        
        try:
            df.to_excel(self.settings.output_excel_path, index=False)
            logging.info(f"Time data saved to Excel: {self.settings.output_excel_path}")
        except Exception as e:
            logging.error(f"Error saving data to Excel: {e}")


def main():
    parser = argparse.ArgumentParser(description="Process video stream with object detection and zone analysis.")
    parser.add_argument("--zone_configuration_path", type=str, required=True)
    parser.add_argument("--rtsp_url", type=str, required=True)
    parser.add_argument("--weights", type=str, default="yolov8s.pt")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--confidence_threshold", type=float, default=0.3)
    parser.add_argument("--iou_threshold", type=float, default=0.7)
    parser.add_argument("--classes", nargs="*", type=int, default=[])
    parser.add_argument("--display_width", type=int, default=960)
    parser.add_argument("--output_video_path", type=str, default=None)
    parser.add_argument("--output_excel_path", type=str, default=None)
    parser.add_argument("--output_heatmap_path", type=str, default=None)
    parser.add_argument("--enable_heatmap", action='store_true')
    parser.add_argument('--results_directory', type=str, help='Optional base folder to save output files')

    args = parser.parse_args()

    # Create settings object
    settings = Settings(
        rtsp_url=args.rtsp_url,
        zone_configuration_path=args.zone_configuration_path,
        weights=args.weights,
        device=args.device,
        confidence=args.confidence_threshold,
        iou=args.iou_threshold,
        classes=args.classes,
        display_width=args.display_width,
        enable_heatmap=args.enable_heatmap,
        output_video_path=args.output_video_path,
        output_excel_path=args.output_excel_path,
        output_heatmap_path=args.output_heatmap_path
    )
    
    try:
        processor = VideoProcessor(settings)
        processor.process_video()
    except (ValueError, FileNotFoundError) as e:
        logging.error(f"Initialization failed: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()