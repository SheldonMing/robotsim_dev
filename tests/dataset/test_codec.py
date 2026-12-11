import torch
from torchcodec.decoders import VideoDecoder
import ipdb

# 视频路径
video_path = "/home/nvidia/Documents/ZED/sim/real_data/test_data_20260223_121553/videos/observation.images.head_left/chunk-000/file-000.mp4"

# 创建 decoder
decoder = VideoDecoder(video_path)

# 获取 metadata
meta = decoder.metadata
# ipdb.set_trace()
print("Metadata:", meta)

print("FPS:", meta.average_fps)
print("Total frames:", meta.num_frames)
print("Duration (seconds):", meta.duration_seconds)
print("Resolution:", meta.width, "x", meta.height)

# 读取全部帧
frames = []

for frame in decoder:
    # frame 是 H x W x 3 的 uint8 Tensor
    frames.append(frame)

# 堆叠成一个 Tensor
video = torch.stack(frames)  # shape: (T, H, W, C)

print("Video tensor shape:", video.shape)
print("dtype:", video.dtype)