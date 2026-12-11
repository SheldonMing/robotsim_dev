from loguru import logger
import os
import abc
from dataclasses import dataclass
from enum import Enum

@dataclass(kw_only=True)
class CameraConfig(abc.ABC):
    fps: int | None = None
    width: int | None = None
    height: int | None = None
    ...
    
@dataclass
class RosCameraConfig(CameraConfig):
    topic_mappings: dict[str, str] | None = None
    """Topic mappings from camera topic names to robot observation names"""
    position: str | None = None
    """Position of the camera"""


@dataclass
class ZmqCameraConfig(CameraConfig):
    obs_mappings: dict[str, str] | None = None
    position: str | None = None