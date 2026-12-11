import os
import time
import unittest
import cv2
import numpy as np

from utils.image_util import resize_pad_square, resize_pad_square_v2

TEST_IMAGE_PATH = "/tmp/head_color_image.jpg"


class TestResizePadSquare(unittest.TestCase):
    """resize_pad_square v1 vs v2 性能与质量对比测试"""

    @classmethod
    def setUpClass(cls):
        cls.img = cv2.imread(TEST_IMAGE_PATH)
        if cls.img is None:
            raise FileNotFoundError(f"测试图片不存在: {TEST_IMAGE_PATH}")
        h, w = cls.img.shape[:2]
        print(f"\n原始图片尺寸: {w}x{h}, 路径: {TEST_IMAGE_PATH}")

    # ---------- 功能正确性 ----------
    def test_v1_output_shape(self):
        result = resize_pad_square(self.img, size=256)
        self.assertEqual(result.shape, (256, 256, 3))

    def test_v2_output_shape(self):
        result = resize_pad_square_v2(self.img, size=256)
        self.assertEqual(result.shape, (256, 256, 3))

    def test_none_input(self):
        self.assertIsNone(resize_pad_square(None))
        self.assertIsNone(resize_pad_square_v2(None))

    # ---------- 性能对比 ----------
    def test_performance_comparison(self):
        """对比 v1 / v2 的执行耗时（各跑 100 次取平均）"""
        n_iter = 100

        # warmup
        for _ in range(5):
            resize_pad_square(self.img, size=256)
            resize_pad_square_v2(self.img, size=256)

        # v1
        t0 = time.perf_counter()
        for _ in range(n_iter):
            resize_pad_square(self.img, size=256)
        v1_total = time.perf_counter() - t0
        v1_avg = v1_total / n_iter * 1000  # ms

        # v2
        t0 = time.perf_counter()
        for _ in range(n_iter):
            resize_pad_square_v2(self.img, size=256)
        v2_total = time.perf_counter() - t0
        v2_avg = v2_total / n_iter * 1000  # ms

        print(f"\n{'='*50}")
        print(f"性能对比 ({n_iter} 次迭代):")
        print(f"  v1 (resize_pad_square)    平均: {v1_avg:.3f} ms")
        print(f"  v2 (resize_pad_square_v2) 平均: {v2_avg:.3f} ms")
        print(f"  v2/v1 耗时比: {v2_avg/v1_avg:.2f}x")
        print(f"{'='*50}")

    # ---------- 质量对比 ----------
    def test_quality_comparison(self):
        """对比 v1 / v2 输出图片的有效像素占比，并保存结果到 /tmp"""
        r1 = resize_pad_square(self.img, size=256)
        r2 = resize_pad_square_v2(self.img, size=256)

        # 计算非黑色像素占比（有效像素）
        non_black_v1 = np.count_nonzero(np.any(r1 > 0, axis=2))
        non_black_v2 = np.count_nonzero(np.any(r2 > 0, axis=2))
        total_pixels = 256 * 256

        print(f"\n{'='*50}")
        print(f"质量对比:")
        print(f"  v1 有效像素占比: {non_black_v1/total_pixels*100:.1f}%")
        print(f"  v2 有效像素占比: {non_black_v2/total_pixels*100:.1f}%")

        # 保存对比图
        out_v1 = "/tmp/resize_v1.jpg"
        out_v2 = "/tmp/resize_v2.jpg"
        out_cmp = "/tmp/resize_compare.jpg"
        cv2.imwrite(out_v1, r1)
        cv2.imwrite(out_v2, r2)
        # 拼接对比图
        compare = np.hstack([r1, r2])
        cv2.imwrite(out_cmp, compare)
        print(f"  v1 输出: {out_v1}")
        print(f"  v2 输出: {out_v2}")
        print(f"  拼接对比: {out_cmp} (左v1 | 右v2)")
        print(f"{'='*50}")

        # v2 有效像素应 >= v1（非正方形图片时 v2 更优）
        self.assertGreaterEqual(non_black_v2, non_black_v1)


if __name__ == "__main__":
    unittest.main()
