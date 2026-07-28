from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FacePreprocessResult:
    crop: Image.Image
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    yaw_proxy: float
    roll_deg: float
    blur_var: float
    blockiness: float
    face_width_px: int = 0
    face_height_px: int = 0
    detection_long_side: int = 0
    detector: str = ""


@dataclass(frozen=True)
class FaceDetection:
    bbox_xyxy: tuple[int, int, int, int]
    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    nose_tip: tuple[float, float] | None
    confidence: float
    yaw_proxy: float
    roll_deg: float
    detector: str

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0, x2 - x1) * max(0, y2 - y1)


class FacePreprocessor:
    """Detect, filter, align, and crop the primary face.

    MediaPipe gives robust detector keypoints without requiring CUDA. If MediaPipe is
    unavailable at runtime, OpenCV Haar fallback is used with weaker metadata.
    """

    def __init__(
        self,
        output_size: int = 224,
        min_confidence: float = 0.65,
        min_face_fraction: float = 0.08,
        max_yaw_proxy: float = 0.55,
        min_blur_var: float = 25.0,
        max_blockiness: float = 18.0,
        two_pass: bool = False,
        mediapipe_model_path: Path | None = None,
    ) -> None:
        self.output_size = output_size
        self.min_confidence = min_confidence
        self.min_face_fraction = min_face_fraction
        self.max_yaw_proxy = max_yaw_proxy
        self.min_blur_var = min_blur_var
        self.max_blockiness = max_blockiness
        self.two_pass = two_pass
        self.mediapipe_model_path = mediapipe_model_path or _default_mediapipe_face_model()
        self._mp_face_detection = None
        self._mp_tasks_face_detector = None
        self._mediapipe_unavailable = False
        self._haar = None

    def _load_mediapipe(self):
        if self._mediapipe_unavailable:
            return None
        if self._mp_face_detection is not None:
            return self._mp_face_detection
        try:
            import mediapipe as mp
        except Exception:
            self._mediapipe_unavailable = True
            return None
        try:
            self._mp_face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=self.min_confidence,
            )
        except AttributeError:
            return None
        return self._mp_face_detection

    def _load_mediapipe_tasks(self):
        if self._mediapipe_unavailable:
            return None
        if self._mp_tasks_face_detector is not None:
            return self._mp_tasks_face_detector
        if self.mediapipe_model_path is None or not self.mediapipe_model_path.exists():
            return None
        try:
            import mediapipe as mp
        except Exception:
            self._mediapipe_unavailable = True
            return None
        try:
            options = mp.tasks.vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.mediapipe_model_path)),
                min_detection_confidence=self.min_confidence,
            )
            self._mp_tasks_face_detector = mp.tasks.vision.FaceDetector.create_from_options(options)
        except Exception:
            return None
        return self._mp_tasks_face_detector

    def _load_haar(self):
        if self._haar is not None:
            return self._haar
        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(str(haar_path))
        return self._haar

    def process_path(self, image_path: Path) -> FacePreprocessResult | None:
        image = Image.open(image_path).convert("RGB")
        return self.process_image(image)

    def process_image(self, image: Image.Image) -> FacePreprocessResult | None:
        rgb = np.array(image.convert("RGB"))
        detection = self._detect_primary(rgb)
        if detection is None:
            return None
        height, width = rgb.shape[:2]
        return self._align_and_crop(rgb, detection, max(width, height))

    def process_image_multiscale(
        self,
        image: Image.Image,
        detector_long_sides: tuple[int, ...] = (0, 1280, 1920),
        allow_haar_fallback: bool = True,
    ) -> FacePreprocessResult | None:
        """Detect on original/full-image scales, then crop from original pixels.

        A value of 0 means "try original size". Other values resize the whole image
        to that long side for detection only; detections are mapped back to the
        original image before crop/quality checks.
        """
        original = np.array(image.convert("RGB"))
        original_h, original_w = original.shape[:2]
        original_long = max(original_w, original_h)
        tried_sizes: set[tuple[int, int]] = set()

        for target_long_side in detector_long_sides:
            if target_long_side <= 0:
                scale = 1.0
                rgb = original
                detection_long_side = original_long
            else:
                scale = target_long_side / float(original_long)
                new_w = max(1, int(round(original_w * scale)))
                new_h = max(1, int(round(original_h * scale)))
                if (new_w, new_h) in tried_sizes:
                    continue
                rgb = cv2.resize(original, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                detection_long_side = target_long_side
            tried_sizes.add((rgb.shape[1], rgb.shape[0]))

            detection = self._detect_primary(rgb, allow_haar_fallback=allow_haar_fallback)
            if detection is None:
                continue
            if scale != 1.0:
                detection = _scale_detection(detection, 1.0 / scale, original_w, original_h)
            result = self._align_and_crop(original, detection, detection_long_side)
            if result is not None:
                return result
        return None

    def _detect_primary(self, rgb: np.ndarray, allow_haar_fallback: bool = True) -> FaceDetection | None:
        detections = self._detect_with_mediapipe(rgb)
        if not detections and allow_haar_fallback:
            detections = self._detect_with_haar(rgb)
        if not detections:
            return None
        return max(detections, key=lambda item: (item.confidence, item.area))

    def _detect_with_mediapipe(self, rgb: np.ndarray) -> list[FaceDetection]:
        task_detections = self._detect_with_mediapipe_tasks(rgb)
        if task_detections:
            return task_detections

        detector = self._load_mediapipe()
        if detector is None:
            return []
        height, width = rgb.shape[:2]
        found: list[FaceDetection] = []
        for item in detector.process(rgb).detections or []:
            confidence = float(item.score[0])
            if confidence < self.min_confidence:
                continue

            rel_box = item.location_data.relative_bounding_box
            x1 = int(max(0, rel_box.xmin * width))
            y1 = int(max(0, rel_box.ymin * height))
            x2 = int(min(width, (rel_box.xmin + rel_box.width) * width))
            y2 = int(min(height, (rel_box.ymin + rel_box.height) * height))
            if (x2 - x1) * (y2 - y1) < self.min_face_fraction * width * height:
                continue

            keypoints = item.location_data.relative_keypoints
            points = [(kp.x * width, kp.y * height) for kp in keypoints]
            left_eye, right_eye, nose_tip = points[0], points[1], points[2]
            roll_deg = _roll_from_eyes(left_eye, right_eye)
            yaw_proxy = _yaw_proxy(left_eye, right_eye, nose_tip)
            if yaw_proxy > self.max_yaw_proxy:
                continue

            found.append(
                FaceDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    left_eye=left_eye,
                    right_eye=right_eye,
                    nose_tip=nose_tip,
                    confidence=confidence,
                    yaw_proxy=yaw_proxy,
                    roll_deg=roll_deg,
                    detector="mediapipe",
                )
            )
        return found

    def _detect_with_mediapipe_tasks(self, rgb: np.ndarray) -> list[FaceDetection]:
        detector = self._load_mediapipe_tasks()
        if detector is None:
            return []
        height, width = rgb.shape[:2]
        try:
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)
        except Exception:
            return []

        found: list[FaceDetection] = []
        for item in result.detections or []:
            confidence = float(item.categories[0].score) if item.categories else 0.0
            if confidence < self.min_confidence:
                continue

            box = item.bounding_box
            x1 = int(max(0, box.origin_x))
            y1 = int(max(0, box.origin_y))
            x2 = int(min(width, box.origin_x + box.width))
            y2 = int(min(height, box.origin_y + box.height))
            if (x2 - x1) * (y2 - y1) < self.min_face_fraction * width * height:
                continue

            keypoints = getattr(item, "keypoints", None) or []
            if len(keypoints) >= 3:
                left_eye = (keypoints[0].x * width, keypoints[0].y * height)
                right_eye = (keypoints[1].x * width, keypoints[1].y * height)
                nose_tip = (keypoints[2].x * width, keypoints[2].y * height)
            else:
                face_w = x2 - x1
                face_h = y2 - y1
                left_eye = (x1 + 0.35 * face_w, y1 + 0.42 * face_h)
                right_eye = (x1 + 0.65 * face_w, y1 + 0.42 * face_h)
                nose_tip = None
            roll_deg = _roll_from_eyes(left_eye, right_eye)
            yaw_proxy = _yaw_proxy(left_eye, right_eye, nose_tip) if nose_tip else 0.0
            if yaw_proxy > self.max_yaw_proxy:
                continue

            found.append(
                FaceDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    left_eye=left_eye,
                    right_eye=right_eye,
                    nose_tip=nose_tip,
                    confidence=confidence,
                    yaw_proxy=yaw_proxy,
                    roll_deg=roll_deg,
                    detector="mediapipe_tasks",
                )
            )
        return found

    def _detect_with_haar(self, rgb: np.ndarray) -> list[FaceDetection]:
        haar = self._load_haar()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            return []
        height, width = rgb.shape[:2]
        found: list[FaceDetection] = []
        for x, y, w, h in faces:
            if w * h < self.min_face_fraction * width * height:
                continue
            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
            if self.two_pass:
                x1, y1, x2, y2 = self._refine_haar_bbox(rgb, (x1, y1, x2, y2))
                w = x2 - x1
                h = y2 - y1
            left_eye = (x1 + 0.35 * w, y1 + 0.42 * h)
            right_eye = (x1 + 0.65 * w, y1 + 0.42 * h)
            found.append(
                FaceDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    left_eye=left_eye,
                    right_eye=right_eye,
                    nose_tip=None,
                    confidence=0.5,
                    yaw_proxy=0.0,
                    roll_deg=0.0,
                    detector="haar",
                )
            )
        return found

    def _refine_haar_bbox(
        self,
        rgb: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        """Second-pass detection inside a coarse face crop, mapped back to original coords."""
        height, width = rgb.shape[:2]
        cx1, cy1, cx2, cy2 = _expand_box(bbox, width, height, scale=1.85)
        coarse = rgb[cy1:cy2, cx1:cx2]
        if coarse.size == 0:
            return bbox

        haar = self._load_haar()
        gray = cv2.cvtColor(coarse, cv2.COLOR_RGB2GRAY)
        min_side = max(36, min(gray.shape[:2]) // 5)
        faces = haar.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(min_side, min_side),
        )
        if len(faces) == 0:
            return bbox

        x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
        return int(cx1 + x), int(cy1 + y), int(cx1 + x + w), int(cy1 + y + h)

    def _align_and_crop(
        self,
        rgb: np.ndarray,
        detection: FaceDetection,
        detection_long_side: int,
    ) -> FacePreprocessResult | None:
        bbox = detection.bbox_xyxy
        x1_raw, y1_raw, x2_raw, y2_raw = bbox
        face_width_px = max(0, x2_raw - x1_raw)
        face_height_px = max(0, y2_raw - y1_raw)
        roll_deg = detection.roll_deg
        aligned = _rotate_about_center(rgb, -roll_deg)
        height, width = aligned.shape[:2]
        x1, y1, x2, y2 = _expand_box(bbox, width, height, scale=1.35)
        crop = aligned[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blockiness = _blockiness(gray)
        if blur_var < self.min_blur_var:
            return None
        if blockiness > self.max_blockiness:
            return None

        crop = cv2.resize(crop, (self.output_size, self.output_size), interpolation=cv2.INTER_AREA)
        pil_crop = Image.fromarray(crop)
        return FacePreprocessResult(
            crop=pil_crop,
            bbox_xyxy=(x1, y1, x2, y2),
            confidence=detection.confidence,
            yaw_proxy=detection.yaw_proxy,
            roll_deg=roll_deg,
            blur_var=blur_var,
            blockiness=blockiness,
            face_width_px=face_width_px,
            face_height_px=face_height_px,
            detection_long_side=detection_long_side,
            detector=detection.detector,
        )


def _roll_from_eyes(left_eye: tuple[float, float], right_eye: tuple[float, float]) -> float:
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    return math.degrees(math.atan2(dy, dx))


def _yaw_proxy(
    left_eye: tuple[float, float],
    right_eye: tuple[float, float],
    nose_tip: tuple[float, float],
) -> float:
    eye_dist = max(1.0, abs(right_eye[0] - left_eye[0]))
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
    return abs(nose_tip[0] - eye_mid_x) / eye_dist


def _rotate_about_center(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1.0:
        return rgb
    height, width = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(rgb, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _expand_box(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    scale: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * scale
    nx1 = int(max(0, cx - side / 2.0))
    ny1 = int(max(0, cy - side / 2.0))
    nx2 = int(min(width, cx + side / 2.0))
    ny2 = int(min(height, cy + side / 2.0))
    return nx1, ny1, nx2, ny2


def _scale_detection(
    detection: FaceDetection,
    factor: float,
    width: int,
    height: int,
) -> FaceDetection:
    x1, y1, x2, y2 = detection.bbox_xyxy
    scaled_box = (
        int(max(0, min(width, round(x1 * factor)))),
        int(max(0, min(height, round(y1 * factor)))),
        int(max(0, min(width, round(x2 * factor)))),
        int(max(0, min(height, round(y2 * factor)))),
    )

    def scale_point(point: tuple[float, float]) -> tuple[float, float]:
        return point[0] * factor, point[1] * factor

    return FaceDetection(
        bbox_xyxy=scaled_box,
        left_eye=scale_point(detection.left_eye),
        right_eye=scale_point(detection.right_eye),
        nose_tip=scale_point(detection.nose_tip) if detection.nose_tip else None,
        confidence=detection.confidence,
        yaw_proxy=detection.yaw_proxy,
        roll_deg=detection.roll_deg,
        detector=detection.detector,
    )


def _blockiness(gray: np.ndarray, block: int = 8) -> float:
    if gray.shape[0] < block * 2 or gray.shape[1] < block * 2:
        return 0.0
    vertical = np.abs(np.diff(gray[:, block::block].astype(np.float32), axis=1)).mean()
    horizontal = np.abs(np.diff(gray[block::block, :].astype(np.float32), axis=0)).mean()
    return float((vertical + horizontal) / 2.0)


def _default_mediapipe_face_model() -> Path | None:
    project_root = Path(__file__).resolve().parents[3]
    model_path = project_root / "models" / "mediapipe" / "blaze_face_short_range.tflite"
    return model_path if model_path.exists() else None
