from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Protocol

import numpy as np

from .geometry import Box, Point


class Keypoint(IntEnum):
    """Index order of the 17 COCO keypoints returned by YOLO pose models."""

    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


SKELETON_BONES: tuple[tuple[Keypoint, Keypoint], ...] = (
    (Keypoint.LEFT_SHOULDER, Keypoint.RIGHT_SHOULDER),
    (Keypoint.LEFT_SHOULDER, Keypoint.LEFT_ELBOW), (Keypoint.LEFT_ELBOW, Keypoint.LEFT_WRIST),
    (Keypoint.RIGHT_SHOULDER, Keypoint.RIGHT_ELBOW), (Keypoint.RIGHT_ELBOW, Keypoint.RIGHT_WRIST),
    (Keypoint.LEFT_SHOULDER, Keypoint.LEFT_HIP), (Keypoint.RIGHT_SHOULDER, Keypoint.RIGHT_HIP),
    (Keypoint.LEFT_HIP, Keypoint.RIGHT_HIP),
    (Keypoint.LEFT_HIP, Keypoint.LEFT_KNEE), (Keypoint.LEFT_KNEE, Keypoint.LEFT_ANKLE),
    (Keypoint.RIGHT_HIP, Keypoint.RIGHT_KNEE), (Keypoint.RIGHT_KNEE, Keypoint.RIGHT_ANKLE),
)


class Posture(str, Enum):
    SITTING = "sitting"
    STANDING = "standing"
    UNKNOWN = "unknown"


@dataclass(eq=False)  # compare by identity: keypoint arrays are not comparable with ==
class Person:
    box: Box
    confidence: float
    keypoints: np.ndarray | None = None     # shape (17, 3): x, y, confidence
    posture: Posture = Posture.UNKNOWN
    table_id: str | None = field(default=None)

    MIN_KEYPOINT_CONFIDENCE = 0.35

    def keypoint(self, index: Keypoint) -> Point | None:
        if self.keypoints is None:
            return None
        x, y, confidence = self.keypoints[index]
        return (float(x), float(y)) if confidence >= self.MIN_KEYPOINT_CONFIDENCE else None

    def midpoint(self, left: Keypoint, right: Keypoint) -> Point | None:
        visible = [p for p in (self.keypoint(left), self.keypoint(right)) if p is not None]
        if not visible:
            return None
        return float(np.mean([p[0] for p in visible])), float(np.mean([p[1] for p in visible]))

    @property
    def is_standing(self) -> bool:
        return self.posture is Posture.STANDING

    @property
    def seat_point(self) -> Point:
        # The hips mark where someone sits; without a pose, 70 % down the box is roughly seat height.
        hip = self.midpoint(Keypoint.LEFT_HIP, Keypoint.RIGHT_HIP)
        return hip if hip is not None else self.box.center_at_height(0.7)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Person]: ...


class PersonDetector:
    COCO_PERSON_CLASS = 0

    def __init__(self, model_name: str, confidence: float = 0.4):
        # Imported lazily so the rest of the package and the tests run without PyTorch.
        from ultralytics import YOLO

        self.model_name = model_name
        self.confidence = confidence
        self.model = YOLO(model_name)

    def detect(self, frame: np.ndarray) -> list[Person]:
        result = self.model(frame, classes=[self.COCO_PERSON_CLASS], conf=self.confidence, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        keypoints = None
        if getattr(result, "keypoints", None) is not None and result.keypoints.data is not None:
            keypoints = result.keypoints.data.cpu().numpy()

        return [
            Person(box=Box.from_xyxy(box), confidence=float(score),
                   keypoints=keypoints[i] if keypoints is not None and i < len(keypoints) else None)
            for i, (box, score) in enumerate(zip(boxes, scores))
        ]


class DuplicateFilter:
    """YOLO sometimes returns two boxes for one person (full body and upper body); keep the more confident one."""

    def __init__(self, iou_threshold: float = 0.6, contain_threshold: float = 0.8):
        self.iou_threshold = iou_threshold
        self.contain_threshold = contain_threshold

    def is_duplicate(self, a: Box, b: Box) -> bool:
        return (a.iou(b) > self.iou_threshold
                or a.fraction_inside(b) > self.contain_threshold
                or b.fraction_inside(a) > self.contain_threshold)

    def remove_duplicates(self, people: list[Person]) -> list[Person]:
        kept: list[Person] = []
        for person in sorted(people, key=lambda p: p.confidence, reverse=True):
            if not any(self.is_duplicate(person.box, k.box) for k in kept):
                kept.append(person)
        return kept


class PostureClassifier:
    """Sitting puts the thigh roughly horizontal, so hip→knee is short compared to shoulder→hip.
    Knees hidden under a table fall back to the box shape: standing people are tall and narrow."""

    STANDING_THIGH_TO_TORSO = 0.85
    STANDING_LEG_TO_TORSO = 1.4
    STANDING_BOX_HEIGHT_TO_WIDTH = 2.6
    STANDING_BOX_HEIGHT_TO_WIDTH_WITHOUT_HIPS = 2.4

    def __init__(self, sit_ratio: float = 0.55):
        self.sit_ratio = sit_ratio

    def classify(self, person: Person) -> Posture:
        if person.keypoints is None:
            return Posture.UNKNOWN

        shoulder = person.midpoint(Keypoint.LEFT_SHOULDER, Keypoint.RIGHT_SHOULDER)
        hip = person.midpoint(Keypoint.LEFT_HIP, Keypoint.RIGHT_HIP)
        knee = person.midpoint(Keypoint.LEFT_KNEE, Keypoint.RIGHT_KNEE)
        ankle = person.midpoint(Keypoint.LEFT_ANKLE, Keypoint.RIGHT_ANKLE)
        box_shape = person.box.height_to_width

        if shoulder is None or hip is None:
            if box_shape > self.STANDING_BOX_HEIGHT_TO_WIDTH_WITHOUT_HIPS:
                return Posture.STANDING
            return Posture.UNKNOWN

        torso_height = max(1.0, hip[1] - shoulder[1])

        if knee is not None:
            thigh_to_torso = (knee[1] - hip[1]) / torso_height
            if thigh_to_torso < self.sit_ratio:
                return Posture.SITTING
            if ankle is not None and (ankle[1] - hip[1]) / torso_height > self.STANDING_LEG_TO_TORSO:
                return Posture.STANDING
            return Posture.STANDING if thigh_to_torso > self.STANDING_THIGH_TO_TORSO else Posture.SITTING

        return Posture.STANDING if box_shape > self.STANDING_BOX_HEIGHT_TO_WIDTH else Posture.SITTING

    def classify_all(self, people: list[Person]) -> None:
        for person in people:
            person.posture = self.classify(person)
