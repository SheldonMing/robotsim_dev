#!/usr/bin/env python3
"""TurboJPEG vs OpenCV imdecode 性能对比测试"""
from __future__ import annotations

import time
import numpy as np
import cv2
from typing import Callable, Any

# 尝试导入 TurboJPEG
try:
    from turbojpeg import TurboJPEG, TJPF_BGR
    TURBOJPEG_AVAILABLE = True
except ImportError:
    TURBOJPEG_AVAILABLE = False
    TurboJPEG = None
    TJPF_BGR = None
    print("WARNING: TurboJPEG not installed. Install with:")
    print("  sudo apt install libturbojpeg")
    print("  pip install PyTurboJPEG")


def generate_test_image(width: int, height: int) -> np.ndarray:
    """生成测试图像（模拟真实场景的复杂图像）"""
    # 创建渐变背景
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        img[i, :, 0] = int(255 * i / height)  # B
        img[i, :, 1] = int(255 * (1 - i / height))  # G
    for j in range(width):
        img[:, j, 2] = int(255 * j / width)  # R
    
    # 添加噪声（模拟真实图像）
    noise = np.random.randint(0, 30, (height, width, 3), dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # 添加一些几何形状
    cv2.rectangle(img, (50, 50), (width-50, height-50), (255, 255, 255), 3)
    cv2.circle(img, (width//2, height//2), min(width, height)//4, (0, 255, 255), -1)
    cv2.putText(img, "Benchmark Test", (width//4, height//2), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
    
    return img


def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    """将图像编码为 JPEG"""
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    _, encoded = cv2.imencode('.jpg', image, encode_param)
    return encoded.tobytes()


def benchmark_decode(
    decode_fn: Callable[[bytes], np.ndarray],
    jpeg_data: bytes,
    iterations: int,
    warmup: int = 10
) -> dict:
    """运行解码基准测试"""
    # 预热
    for _ in range(warmup):
        decode_fn(jpeg_data)
    
    # 正式测试
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        img = decode_fn(jpeg_data)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
        
        if img is None:
            raise RuntimeError("Decode failed!")
    
    times = np.array(times)
    return {
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'p50_ms': np.percentile(times, 50),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
    }


def opencv_decode(jpeg_data: bytes) -> np.ndarray:
    """OpenCV 解码"""
    np_arr = np.frombuffer(jpeg_data, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def turbojpeg_decode(tj: Any, jpeg_data: bytes) -> np.ndarray:
    """TurboJPEG 解码"""
    return tj.decode(jpeg_data, pixel_format=TJPF_BGR)


def run_benchmark(
    resolutions: list[tuple[int, int]],
    iterations: int = 200,
    jpeg_quality: int = 90
):
    """运行完整基准测试"""
    print("=" * 70)
    print("JPEG Decode Benchmark: TurboJPEG vs OpenCV")
    print("=" * 70)
    print(f"Iterations per test: {iterations}")
    print(f"JPEG Quality: {jpeg_quality}")
    print(f"TurboJPEG available: {TURBOJPEG_AVAILABLE}")
    print()
    
    if TURBOJPEG_AVAILABLE:
        tj = TurboJPEG()
    
    results = []
    
    for width, height in resolutions:
        print(f"\n{'='*70}")
        print(f"Resolution: {width}x{height}")
        print("-" * 70)
        
        # 生成测试图像
        img = generate_test_image(width, height)
        jpeg_data = encode_jpeg(img, jpeg_quality)
        data_size_kb = len(jpeg_data) / 1024
        
        print(f"JPEG size: {data_size_kb:.1f} KB")
        print()
        
        # OpenCV 测试
        print("Testing OpenCV imdecode...")
        cv_result = benchmark_decode(opencv_decode, jpeg_data, iterations)
        print(f"  Mean: {cv_result['mean_ms']:.2f} ms")
        print(f"  Std:  {cv_result['std_ms']:.2f} ms")
        print(f"  P50:  {cv_result['p50_ms']:.2f} ms")
        print(f"  P95:  {cv_result['p95_ms']:.2f} ms")
        print(f"  FPS:  {1000/cv_result['mean_ms']:.1f}")
        
        tj_result = None
        speedup = None
        
        if TURBOJPEG_AVAILABLE:
            # TurboJPEG 测试
            print("\nTesting TurboJPEG...")
            tj_decode = lambda data: turbojpeg_decode(tj, data)
            tj_result = benchmark_decode(tj_decode, jpeg_data, iterations)
            print(f"  Mean: {tj_result['mean_ms']:.2f} ms")
            print(f"  Std:  {tj_result['std_ms']:.2f} ms")
            print(f"  P50:  {tj_result['p50_ms']:.2f} ms")
            print(f"  P95:  {tj_result['p95_ms']:.2f} ms")
            print(f"  FPS:  {1000/tj_result['mean_ms']:.1f}")
            
            # 对比
            speedup = cv_result['mean_ms'] / tj_result['mean_ms']
            print(f"\n>>> TurboJPEG is {speedup:.2f}x faster than OpenCV <<<")
        
        results.append({
            'resolution': f"{width}x{height}",
            'jpeg_kb': data_size_kb,
            'opencv_ms': cv_result['mean_ms'],
            'turbojpeg_ms': tj_result['mean_ms'] if tj_result else None,
            'speedup': speedup
        })
    
    # 汇总表格
    print("\n")
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Resolution':<15} {'JPEG KB':<10} {'OpenCV(ms)':<12} {'TurboJPEG(ms)':<14} {'Speedup':<10}")
    print("-" * 70)
    for r in results:
        tj_ms = f"{r['turbojpeg_ms']:.2f}" if r['turbojpeg_ms'] else "N/A"
        speedup = f"{r['speedup']:.2f}x" if r['speedup'] else "N/A"
        print(f"{r['resolution']:<15} {r['jpeg_kb']:<10.1f} {r['opencv_ms']:<12.2f} {tj_ms:<14} {speedup:<10}")
    
    return results


if __name__ == "__main__":
    # 常见相机分辨率
    resolutions = [
        (640, 480),    # VGA
        (1280, 720),   # 720p
        # (1920, 1080),  # 1080p
        # (2560, 1440),  # 2K
    ]
    
    run_benchmark(resolutions, iterations=2000, jpeg_quality=90)
