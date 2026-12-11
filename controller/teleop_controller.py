from loguru import logger
import os
import abc
from dataclasses import dataclass
from enum import Enum


class TeleopController():
    
    def __init__(self, teleop: Teleop) -> None:
        pass
    
    def control_loop(self):
        # handler image resize
        ...
    ...