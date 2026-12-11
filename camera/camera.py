from loguru import logger
import os
import abc
from dataclasses import dataclass
from enum import Enum
from camera.camera_config import CameraConfig

class Camera(metaclass=abc.ABCMeta):
    """Abstract base class for all cameras."""
    def __init__(self, config:CameraConfig):
        self.config = config
        
    def connect(self):
        pass
    
    def disconnect(self):
        pass
    
    def start(self):
        pass
    
    def get_images(self):
        pass
