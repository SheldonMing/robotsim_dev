import time
import numpy as np
from loguru import logger
from utils.data_saver import DataSaver, LIBERO_FEATURES_6D


def generate_random_frame(features: dict) -> dict:
    """根据 features 定义随机生成一帧数据"""
    frame_data = {}
    for key, spec in features.items():
        shape = spec["shape"]
        dtype = spec["dtype"]
        
        if dtype == "video":
            # 图像数据：生成 uint8 随机图像
            frame_data[key] = np.random.randint(0, 256, size=shape, dtype=np.uint8)
        elif dtype == "float64":
            # 浮点数据：生成随机浮点数
            frame_data[key] = np.random.randn(*shape).astype(np.float64)
        elif dtype == "float32":
            frame_data[key] = np.random.randn(*shape).astype(np.float32)
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
    
    frame_data["task"] = "demo"
    return frame_data


def test_add_frame_perf():
    """测试 add_frame 写入性能"""
    num_frames = 100  # 测试帧数
    num_episodes = 1  # 测试 episode 数
    # Time cost Episode 4 done: add_frame total=23.70s, save_episode=16.35s, cpu 100% 
    data_saver = DataSaver("/tmp/ds_test_0311", LIBERO_FEATURES_6D)
    
    # Time cost Episode 9 done: add_frame total=6.96s, save_episode=3.46s  cpu 500% , 消耗比较大
    # data_saver = DataSaver("/tmp/ds_test_0311", LIBERO_FEATURES_6D, streaming_encoding=True, video_backend="torchcodec")
    
    total_add_frame_time = 0.0
    total_save_episode_time = 0.0
    
    for ep in range(num_episodes):
        logger.info(f"Episode {ep + 1}/{num_episodes}")
        
        # 测试 add_frame 耗时
        ep_add_frame_time = 0.0
        for i in range(num_frames):
            frame_data = generate_random_frame(LIBERO_FEATURES_6D)
            
            start_time = time.perf_counter()
            data_saver.add_frame(frame_data)
            elapsed = time.perf_counter() - start_time
            
            ep_add_frame_time += elapsed
            
            if (i + 1) % 20 == 0:
                logger.info(f"  Frame {i + 1}/{num_frames}, add_frame avg: {ep_add_frame_time / (i + 1) * 1000:.2f} ms")
        
        total_add_frame_time += ep_add_frame_time
        
        # 测试 save_episode 耗时
        start_time = time.perf_counter()
        data_saver.save_episode()
        save_time = time.perf_counter() - start_time
        total_save_episode_time += save_time
        
        logger.info(f"  Episode {ep + 1} done: add_frame total={ep_add_frame_time:.2f}s, save_episode={save_time:.2f}s")
    
    # 测试 finalize 耗时
    start_time = time.perf_counter()
    data_saver.finalize()
    finalize_time = time.perf_counter() - start_time
    
    # 打印汇总结果
    total_frames = num_frames * num_episodes
    logger.info("=" * 50)
    logger.info(f"Performance Summary:")
    logger.info(f"  Total frames: {total_frames}")
    logger.info(f"  Total episodes: {num_episodes}")
    logger.info(f"  add_frame total: {total_add_frame_time:.2f}s, avg: {total_add_frame_time / total_frames * 1000:.2f} ms/frame")
    logger.info(f"  save_episode total: {total_save_episode_time:.2f}s, avg: {total_save_episode_time / num_episodes:.2f}s/episode")
    logger.info(f"  finalize: {finalize_time:.2f}s")
    logger.info(f"  Overall: {total_add_frame_time + total_save_episode_time + finalize_time:.2f}s")


if __name__ == "__main__":
    test_add_frame_perf()
