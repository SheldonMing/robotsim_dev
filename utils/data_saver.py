import os
import shutil
from tqdm import tqdm
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

LIBERO_FEATURES = {
    "observation.images.head_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.head_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.state": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "action": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "control": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    }
}

LIBERO_FEATURES_JOINT = {
    "observation.images.head_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.head_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.state": {
        "dtype": "float64",
        "shape": (22,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "jr_1", "jr_2", "jr_3", "jr_4", "jr_5", "jr_6", "rfinger",
            # left hand (7-13)
            "jl_1", "jl_2", "jl_3", "jl_4", "jl_5", "jl_6", "lfinger",
        ],
    },
    "action": {
        "dtype": "float64",
        "shape": (22,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "jr_1", "jr_2", "jr_3", "jr_4", "jr_5", "jr_6", "rfinger",
            # left hand (7-13)
            "jl_1", "jl_2", "jl_3", "jl_4", "jl_5", "jl_6", "lfinger",
        ],
    },
    "control": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    }
}

ARM_FEATURES = {
    "observation.images.image_color": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.image_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.wrist_image_color": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.wrist_image_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.state": {
        "dtype": "float64",
        "shape": (16,),
        "names": [
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "action": {
        "dtype": "float64",
        "shape": (16,),
        "names": [
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "control": {
        "dtype": "float64",
        "shape": (16,),
        "names": [
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    }
}

LIBERO_FEATURES_6D = {
    "observation.images.head_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.head_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.head_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_right_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_left_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.state": {
        "dtype": "float64",
        "shape": (28,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r1_x", "r1_y", "r1_z", "r2_x", "r2_y", "r2_z", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l1_x", "l1_y", "l1_z", "l2_x", "l2_y", "l2_z", "l_finger",
        ],
    },
    "action": {
        "dtype": "float64",
        "shape": (28,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r1_x", "r1_y", "r1_z", "r2_x", "r2_y", "r2_z", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l1_x", "l1_y", "l1_z", "l2_x", "l2_y", "l2_z", "l_finger",
        ],
    },
    "control": {
        "dtype": "float64",
        "shape": (28,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r1_x", "r1_y", "r1_z", "r2_x", "r2_y", "r2_z", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l1_x", "l1_y", "l1_z", "l2_x", "l2_y", "l2_z", "l_finger",
        ],
    },
    "control_origin": {
        "dtype": "float64",
        "shape": (28,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r1_x", "r1_y", "r1_z", "r2_x", "r2_y", "r2_z", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l1_x", "l1_y", "l1_z", "l2_x", "l2_y", "l2_z", "l_finger",
        ],
    },
    "is_success": {
        "dtype": "float64",
        "shape": (1,),
        "names": ["is_success"],
    },
    "is_teleop": {
        "dtype": "float64",
        "shape": (1,),
        "names": ["is_teleop"],
    }
}

ARM_FEATURES = {
    "observation.images.image_color": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.image_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.wrist_image_color": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.wrist_image_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.state": {
        "dtype": "float64",
        "shape": (16,),
        "names": [
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "action": {
        "dtype": "float64",
        "shape": (16,),
        "names": [
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "control": {
        "dtype": "float64",
        "shape": (16,),
        "names": [
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    }
}

LIBERO_ROBOT_FEATURES = {
    "observation.images.head_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.head_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.head_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 720,
            "video.width": 1280,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_right": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_right_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_left": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.images.hand_left_depth": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },
    "observation.state": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "action": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "control": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    },
    "control_origin": {
        "dtype": "float64",
        "shape": (24,),
        "names": [
            # base
            "base_x", "base_y", "base_z", "base_pitch",
            # waist
            "waist_height", "waist_roll",
            # head
            "head_rx", "head_rz",
            # right hand
            "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
            # left hand (7-13)
            "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
        ],
    }
}

class DataSaver:
    def __init__(self, dataset_path, features=LIBERO_FEATURES, streaming_encoding=False, video_backend="pyav", encoder_threads=2):
        self.dataset_path = dataset_path
        if os.path.exists(self.dataset_path):
            shutil.rmtree(self.dataset_path)

        self.dataset = LeRobotDataset.create(
            repo_id="test_dataset",
            root=self.dataset_path,
            fps=30,
            features=features,
            vcodec="h264",
            video_backend = video_backend,
            streaming_encoding = streaming_encoding,
            encoder_threads=encoder_threads,
        )

    def add_frame(self, frame_data):
        self.dataset.add_frame(frame_data)

    def save_episode(self, parallel_encoding: bool = True):
        try:
            self.dataset.save_episode(parallel_encoding = parallel_encoding)
        except Exception as e:
            print(e)

    def finalize(self):
        try:
            self.dataset.finalize()
        except Exception as e:
            print(e)
