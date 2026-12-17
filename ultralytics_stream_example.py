import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

try:
    import supervision as sv
except ImportError:
    logging.error(
        "The 'supervision' library is not found. Install it with: pip install supervision"
    )
    raise SystemExit(1)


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


COLORS = sv.ColorPalette.from_hex(["#E6194B", "#3CB44B", "#FFE119", "#3C76D1"])
MAIN_WINDOW_NAME = "Processed Stream"
DEFAULT_VIDEO_FPS = 25.0
TRACKER_INACTIVITY_LIMIT_SECONDS = 5.0


class TrackerManager:
    """Tracks per-object dwell time inside a single polygon zone."""

    def __init__(self, video_fps: float, inactivity_limit_seconds: float):
        self.video_fps = max(video_fps, 1.0)
        self.inactivity_frame_limit = int(inactivity_limit_seconds * self.video_fps)

        self.active_frames: Dict[int, int] = {}
        self.total_frames: Dict[int, int] = {}
        self.last_seen_frame: Dict[int, int] = {}
        self.all_ever_in_zone: Set[int] = set()

    def update(
        self, detections_in_zone: sv.Detections, current_frame_index: int
    ) -> List[float]:
        """Update dwell times for detections currently inside the zone.

        Returns dwell times (in seconds) aligned 1-to-1 with detections_in_zone.
        """
        if detections_in_zone.tracker_id is None or len(detections_in_zone) == 0:
            self._purge_inactive(current_frame_index)
            return []

        times_in_zone_seconds: List[float] = []
        seen_this_frame: Set[int] = set()

        for tracker_id in detections_in_zone.tracker_id:
            tid = int(tracker_id)
            if tid not in seen_this_frame:
                self.active_frames[tid] = self.active_frames.get(tid, 0) + 1
                self.total_frames[tid] = self.total_frames.get(tid, 0) + 1
                self.last_seen_frame[tid] = current_frame_index
                self.all_ever_in_zone.add(tid)
                seen_this_frame.add(tid)

            times_in_zone_seconds.append(self.active_frames[tid] / self.video_fps)

        self._purge_inactive(current_frame_index)
        return times_in_zone_seconds

    def _purge_inactive(self, current_frame_index: int) -> None:
        """Reset active state for trackers absent longer than the inactivity limit."""
        inactive_ids = [
            tid
            for tid, last_frame in self.last_seen_frame.items()
            if current_frame_index - last_frame > self.inactivity_frame_limit
        ]
        if inactive_ids:
            for tid in inactive_ids:
                self.active_frames.pop(tid, None)
                self.last_seen_frame.pop(tid, None)
            logging.debug("Purged %d inactive tracker(s) from active state.", len(inactive_ids))

    def get_final_times(self) -> Dict[int, float]:
        """Return total recorded dwell time (in seconds) for every tracker seen in this zone."""
        return {
            tid: self.total_frames[tid] / self.video_fps
            for tid in self.all_ever_in_zone
            if tid in self.total_frames
        }


class VideoProcessor:
    """Handles video/RTSP stream processing, YOLO detection, tracking, and zone analytics."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = self._load_model()
        self.zones = self._load_zones()

        self.resolution_wh: Optional[Tuple[int, int]] = None
        self.video_fps = DEFAULT_VIDEO_FPS

        self.tracker = sv.ByteTrack()
        self.fps_monitor = sv.FPSMonitor()

        self.box_annotator: Optional[sv.BoxAnnotator] = None
        self.label_annotator: Optional[sv.LabelAnnotator] = None
        self.zone_annotators: List[sv.PolygonZoneAnnotator] = []
        self.heat_map_annotator: Optional[sv.HeatMapAnnotator] = None
        self.tracker_managers: List[TrackerManager] = []

        self.heatmap_base_frame: Optional[np.ndarray] = None
        self.latest_heatmap_frame: Optional[np.ndarray] = None
        self.frame_index = 0

    def _load_model(self) -> YOLO:
        try:
            model = YOLO(self.settings.weights)
            model.to(self.settings.device)
            logging.info(
                "Model '%s' loaded on device '%s'.",
                self.settings.weights,
                self.settings.device,
            )
            return model
        except Exception as e:
            logging.error("Error loading model: %s", e)
            raise

    def _load_zones(self) -> List[sv.PolygonZone]:
        try:
            with open(self.settings.zone_configuration_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            if not isinstance(config, list):
                raise ValueError(
                    f"Expected JSON root to be a list, got {type(config).__name__}"
                )

            polygons = [
                np.array(coords, dtype=np.int32)
                for coords in config
                if isinstance(coords, list) and len(coords) >= 3
            ]
            if not polygons:
                raise ValueError("No valid polygons found in the zone configuration file.")

            logging.info("Loaded %d polygon zone(s).", len(polygons))
            return [
                sv.PolygonZone(
                    polygon=p, triggering_anchors=(sv.Position.BOTTOM_CENTER,)
                )
                for p in polygons
            ]
        except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
            logging.error(
                "Error loading zones from '%s': %s",
                self.settings.zone_configuration_path,
                e,
            )
            raise

    def _open_capture(self) -> cv2.VideoCapture:
        source = self.settings.rtsp_url
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
        return cap

    def process_video(self) -> None:
        cap = self._open_capture()
        if not cap.isOpened():
            logging.error("Could not open video stream: %s", self.settings.rtsp_url)
            return

        video_writer: Optional[cv2.VideoWriter] = None

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    logging.info("End of video stream reached.")
                    break

                if self.resolution_wh is None:
                    self.resolution_wh = (frame.shape[1], frame.shape[0])
                    self._initialize_stream_properties(cap, self.resolution_wh)
                    video_writer = self._initialize_video_writer(self.resolution_wh)
                    if self.settings.enable_heatmap:
                        self.heatmap_base_frame = frame.copy()

                annotated_frame = self._process_frame(frame)
                self._display_and_write_frame(annotated_frame, video_writer)

                self.frame_index += 1
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logging.info("'q' pressed, exiting.")
                    break

        except KeyboardInterrupt:
            logging.info("Interrupted by user, exiting gracefully.")
        finally:
            self._release_resources(cap, video_writer)

    def _initialize_stream_properties(
        self, cap: cv2.VideoCapture, resolution: Tuple[int, int]
    ) -> None:
        current_fps = cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = current_fps if 0 < current_fps < 120 else DEFAULT_VIDEO_FPS
        logging.info("Video FPS: %.2f | Resolution: %s", self.video_fps, resolution)

        self.tracker_managers = [
            TrackerManager(self.video_fps, TRACKER_INACTIVITY_LIMIT_SECONDS)
            for _ in self.zones
        ]

        thickness = sv.calculate_optimal_line_thickness(resolution_wh=resolution)
        text_scale = sv.calculate_optimal_text_scale(resolution_wh=resolution)

        self.box_annotator = sv.BoxAnnotator(color=COLORS, thickness=thickness)
        self.label_annotator = sv.LabelAnnotator(
            color=COLORS, text_color=sv.Color.WHITE, text_scale=text_scale
        )
        self.zone_annotators = [
            sv.PolygonZoneAnnotator(
                zone=z,
                color=COLORS.by_idx(i),
                thickness=thickness,
                text_thickness=thickness,
                text_scale=text_scale,
            )
            for i, z in enumerate(self.zones)
        ]

        if self.settings.enable_heatmap:
            self.heat_map_annotator = sv.HeatMapAnnotator(
                position=sv.Position.BOTTOM_CENTER, opacity=0.5, radius=25
            )
            logging.info("Heatmap generation enabled.")

    def _initialize_video_writer(
        self, resolution: Tuple[int, int]
    ) -> Optional[cv2.VideoWriter]:
        if not self.settings.output_video_path:
            return None

        output_path = Path(self.settings.output_video_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        width, height = resolution
        if self.settings.display_width > 0:
            display_height = int(height * (self.settings.display_width / width))
            output_size = (self.settings.display_width, display_height)
        else:
            output_size = (width, height)

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.video_fps,
            output_size,
        )
        if writer.isOpened():
            logging.info(
                "Saving output video to '%s' at %.2f FPS.", output_path, self.video_fps
            )
            return writer

        logging.error("Could not open video writer for path: %s", output_path)
        return None

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        self.fps_monitor.tick()
        annotated_frame = frame.copy()

        use_half = self.settings.device.lower() != "cpu"
        results = self.model(
            frame,
            imgsz=640,
            half=use_half,
            verbose=False,
            conf=self.settings.confidence,
            iou=self.settings.iou,
        )[0]
        all_detections = sv.Detections.from_ultralytics(results)

        if self.settings.classes:
            class_mask = np.isin(all_detections.class_id, self.settings.classes)
            all_detections = all_detections[class_mask]

        tracked_detections = self.tracker.update_with_detections(
            detections=all_detections
        )

        detections_in_any_zone_mask = np.zeros(len(tracked_detections), dtype=bool)

        for i, zone in enumerate(self.zones):
            detections_in_zone_mask = zone.trigger(detections=tracked_detections)
            detections_in_zone = tracked_detections[detections_in_zone_mask]
            detections_in_any_zone_mask = np.logical_or(
                detections_in_any_zone_mask, detections_in_zone_mask
            )

            times = self.tracker_managers[i].update(
                detections_in_zone, self.frame_index
            )

            if len(detections_in_zone) > 0 and self.box_annotator and self.label_annotator:
                labels = [
                    f"#{tid} {self.model.names[int(cid)]} {int(t // 60):02d}:{int(t % 60):02d}"
                    for cid, tid, t in zip(
                        detections_in_zone.class_id,
                        detections_in_zone.tracker_id,
                        times,
                    )
                ]
                annotated_frame = self.box_annotator.annotate(
                    annotated_frame, detections_in_zone
                )
                annotated_frame = self.label_annotator.annotate(
                    annotated_frame, detections_in_zone, labels
                )

        if self.settings.enable_heatmap and self.heat_map_annotator is not None:
            detections_in_any_zone = tracked_detections[detections_in_any_zone_mask]
            annotated_frame = self.heat_map_annotator.annotate(
                scene=annotated_frame, detections=detections_in_any_zone
            )
            if self.heatmap_base_frame is not None:
                self.latest_heatmap_frame = self.heat_map_annotator.annotate(
                    scene=self.heatmap_base_frame.copy(),
                    detections=sv.Detections.empty(),
                )

        for annotator in self.zone_annotators:
            annotated_frame = annotator.annotate(scene=annotated_frame)

        proc_fps_text = f"PROC FPS: {self.fps_monitor.fps:.1f}"
        cv2.putText(
            annotated_frame,
            proc_fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated_frame,
            proc_fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return annotated_frame

    def _display_and_write_frame(
        self, frame: np.ndarray, writer: Optional[cv2.VideoWriter]
    ) -> None:
        display_frame = frame
        if self.resolution_wh and self.settings.display_width > 0:
            w, h = self.resolution_wh
            display_h = int(self.settings.display_width * (h / w))
            display_frame = cv2.resize(frame, (self.settings.display_width, display_h))

        cv2.imshow(MAIN_WINDOW_NAME, display_frame)
        if writer:
            writer.write(display_frame)

    def _release_resources(
        self, cap: cv2.VideoCapture, writer: Optional[cv2.VideoWriter]
    ) -> None:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        logging.info("Video stream and windows released.")

        if (
            self.settings.enable_heatmap
            and self.settings.output_heatmap_path
            and self.latest_heatmap_frame is not None
        ):
            self._save_heatmap(self.latest_heatmap_frame)

        if self.settings.output_excel_path:
            self._save_excel_data()

    def _save_heatmap(self, heatmap_image: np.ndarray) -> None:
        try:
            output_path = Path(self.settings.output_heatmap_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), heatmap_image)
            logging.info("Final heatmap saved to: %s", output_path)
        except Exception as e:
            logging.error("Error saving heatmap image: %s", e)

    def _save_excel_data(self) -> None:
        final_times_all_zones: Dict[int, float] = {}
        for manager in self.tracker_managers:
            for tracker_id, time_spent in manager.get_final_times().items():
                final_times_all_zones[tracker_id] = (
                    final_times_all_zones.get(tracker_id, 0.0) + time_spent
                )

        if not final_times_all_zones:
            logging.warning("No in-zone dwell time data was recorded to save.")
            return

        df = pd.DataFrame(
            {
                "Tracker ID": list(final_times_all_zones.keys()),
                "Total Time Spent in Zones (s)": [
                    round(t, 2) for t in final_times_all_zones.values()
                ],
            }
        ).sort_values(by="Tracker ID")

        try:
            output_path = Path(self.settings.output_excel_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_excel(output_path, index=False)
            logging.info("Dwell time data saved to Excel: %s", output_path)
        except Exception as e:
            logging.error("Error saving data to Excel: %s", e)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time object detection, tracking, and polygon zone dwell-time analytics."
    )
    parser.add_argument(
        "--zone_configuration_path",
        type=str,
        required=True,
        help="Path to the JSON file containing polygon zone coordinates.",
    )
    parser.add_argument(
        "--rtsp_url",
        type=str,
        required=True,
        help="Path to a local video file or an RTSP stream URL.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo12n.pt",
        help="Ultralytics YOLO model name or path to .pt weights (default: yolo12n.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device, e.g. 'cpu', 'cuda', or '0' (default: cpu).",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.3,
        help="Minimum detection confidence threshold (default: 0.3).",
    )
    parser.add_argument(
        "--iou_threshold",
        type=float,
        default=0.7,
        help="NMS IoU threshold (default: 0.7).",
    )
    parser.add_argument(
        "--classes",
        nargs="*",
        type=int,
        default=[],
        help="Optional list of class IDs to track (default: all classes).",
    )
    parser.add_argument(
        "--display_width",
        type=int,
        default=960,
        help="Display and output video width in pixels; 0 keeps original size (default: 960).",
    )
    parser.add_argument(
        "--output_video_path",
        type=str,
        default=None,
        help="Optional path to save the annotated MP4 video.",
    )
    parser.add_argument(
        "--output_excel_path",
        type=str,
        default=None,
        help="Optional path to save per-tracker dwell times as an Excel (.xlsx) file.",
    )
    parser.add_argument(
        "--output_heatmap_path",
        type=str,
        default=None,
        help="Optional path to save the accumulated heatmap image.",
    )
    parser.add_argument(
        "--enable_heatmap",
        action="store_true",
        help="Enable live and exported spatial heatmap overlay.",
    )
    parser.add_argument(
        "--results_directory",
        type=str,
        default=None,
        help="Optional base folder for output files.",
    )

    args = parser.parse_args()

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
        output_heatmap_path=args.output_heatmap_path,
    )

    try:
        processor = VideoProcessor(settings)
        processor.process_video()
    except (ValueError, FileNotFoundError) as e:
        logging.error("Initialization failed: %s", e)
    except Exception as e:
        logging.error("An unexpected error occurred: %s", e)


if __name__ == "__main__":
    main()
