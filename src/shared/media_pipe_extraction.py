"""Frame-preserving MediaPipe Pose landmark extraction.

Pipeline role:
    First stage for both laboratory video and condition-named smartphone video.
    Receives a video path and writes a frame-aligned landmark CSV containing
    decoded dimensions, nominal frame time, detection status, coordinates, and
    visibility. OpenCV orientation handling precedes pose inference; MediaPipe
    segmentation masks are disabled. CSV coordinates remain normalized here.

Notes:
    Undetected frames retain NaNs so downstream smoothing cannot close genuine
    gaps. Dimensions accompany every row for later aspect-ratio correction.
    Running this module's functions writes artifacts; importing it does not.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _pose_dependencies():
    """Import MediaPipe lazily so non-video pipeline tools remain usable.

    Load optional video dependencies only when extraction is requested.

    Returns:
        tuple: OpenCV module followed by the MediaPipe module.

    Raises:
        ImportError: A required video-processing dependency is unavailable.
    """
    import cv2
    import mediapipe as mp

    return cv2, mp


def extract_mediapipe_landmarks(video_path, output_csv):
    """Extract pose landmarks while retaining one output row per video frame.

    Frames without a detected pose are retained with ``pose_detected=False`` and
    missing landmark values. Downstream stages can therefore preserve genuine
    time gaps instead of silently closing them.
    

    Decode, infer, and save all frames without changing the video timebase.

    Args:
        video_path (str or pathlib.Path): Input video, including any display-orientation
            metadata.
        output_csv (str or pathlib.Path): Destination frame/landmark table; parents are
            created.

    Returns:
        pathlib.Path: Written landmark CSV, including rows with no detected pose.

    Raises:
        FileNotFoundError: The video path does not exist.
        RuntimeError: Video cannot be opened, has invalid FPS/dimensions, or decodes no
            frames.
    """
    video_path = Path(video_path)
    output_csv = Path(output_csv)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cv2, mp = _pose_dependencies()
    pose_landmarks = list(mp.solutions.pose.PoseLandmark)
    landmark_names = [landmark.name for landmark in pose_landmarks]
    columns = ["frame", "time", "image_width", "image_height", "pose_detected"]
    columns += [
        f"{name}_{field}"
        for name in landmark_names
        for field in ("x", "y", "z", "visibility")
    ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError("Video metadata is missing a valid FPS.")

    # iPhone MOV files may store portrait orientation as display metadata while
    # their encoded pixels are landscape. Honor that metadata at decode time;
    # otherwise pose estimation sees a sideways person. OpenCV can rotate on
    # decode on most builds. The fallback covers builds without that feature.
    orientation_key = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
    auto_key = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    orientation_value = cap.get(orientation_key) if orientation_key is not None else 0
    orientation = int(orientation_value) if np.isfinite(orientation_value) else 0
    manual_rotation = orientation in (90, 180, 270)
    if manual_rotation and auto_key is not None:
        manual_rotation = cap.get(auto_key) < 0.5 and not cap.set(auto_key, 1)
    rotation_codes = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }

    rows = []
    frame_number = 0
    detected_count = 0
    try:
        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            # Only landmarks are consumed; no silhouette mask is extracted here.
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                success, frame = cap.read()
                if not success:
                    break
                if manual_rotation:
                    frame = cv2.rotate(frame, rotation_codes[orientation])
                # Use dimensions after orientation correction so later x/z and y scaling
                # reflects the actual pixels seen by the pose estimator.
                height, width = frame.shape[:2]
                if width <= 0 or height <= 0:
                    raise RuntimeError(f"Decoded frame {frame_number} has invalid dimensions.")

                # Initialize missingness before inference; a failed detection must still
                # occupy its original frame and timestamp in the output timeline.
                row = {
                    "frame": frame_number,
                    "time": frame_number / fps,
                    "image_width": width,
                    "image_height": height,
                    "pose_detected": False,
                }
                for name in landmark_names:
                    for field in ("x", "y", "z", "visibility"):
                        row[f"{name}_{field}"] = np.nan

                results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.pose_landmarks:
                    row["pose_detected"] = True
                    detected_count += 1
                    for landmark, name in zip(results.pose_landmarks.landmark, landmark_names):
                        row[f"{name}_x"] = landmark.x
                        row[f"{name}_y"] = landmark.y
                        row[f"{name}_z"] = landmark.z
                        row[f"{name}_visibility"] = landmark.visibility

                rows.append(row)
                frame_number += 1
    finally:
        cap.release()

    if not rows:
        raise RuntimeError(f"Video contains no decoded frames: {video_path}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(output_csv, index=False)
    print(
        f"MediaPipe extraction complete: {frame_number} frames, "
        f"{detected_count} detected, {fps:.3f} FPS -> {output_csv}"
    )
    return output_csv
