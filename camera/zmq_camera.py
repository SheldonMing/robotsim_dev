from loguru import logger
import os
import abc
from dataclasses import dataclass
from enum import Enum
from camera.camera_config import CameraConfig
from camera.camera import Camera

# TODO implement
class ZmqCamera(Camera):
    ...