import pyzed.sl as sl
import numpy as np
import cv2
import math
import multiprocessing as mp
import time
import zmq
import pickle


class ZEDImageService(mp.Process):
    """
    ZED 相机后台进程
    - 持续 grab
    - 永远只保存最新一帧
    - get_latest() 直接取
    """

    def __init__(self, frame_queue: mp.Queue, fps=30):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.fps = fps
        self.running = True

    def run(self):
        zed = sl.Camera()

        # -------- InitParameters --------
        init_params = sl.InitParameters()
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units = sl.UNIT.MILLIMETER
        init_params.camera_resolution = sl.RESOLUTION.HD720
        init_params.camera_fps = self.fps

        status = zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print("[ZED] Open failed:", status)
            return

        runtime = sl.RuntimeParameters()
        img_left = sl.Mat()
        img_right = sl.Mat()
        depth = sl.Mat()
        point_cloud = sl.Mat()

        interval = 1.0 / self.fps
        last_time = time.time()

        print("[ZED] Image service started")

        try:
            while self.running:
                # 控制帧率
                if time.time() - last_time < interval:
                    time.sleep(0.001)
                    continue
                last_time = time.time()

                if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                    continue

                zed.retrieve_image(img_left, sl.VIEW.LEFT)
                zed.retrieve_image(img_right, sl.VIEW.RIGHT)
                zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
                zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)

                left = img_left.get_data()[:, :, :3].copy()
                right = img_right.get_data()[:, :, :3].copy()
                depth_map = depth.get_data().copy()

                # 中心点距离
                h, w = depth_map.shape[:2]
                cx, cy = w // 2, h // 2
                err, pc = point_cloud.get_value(cx, cy)
                dist = None
                if err == sl.ERROR_CODE.SUCCESS and math.isfinite(pc[2]):
                    dist = math.sqrt(pc[0]**2 + pc[1]**2 + pc[2]**2)

                frame = {
                    "left": left,
                    "right": right,
                    "depth": depth_map,
                    "distance_mm": dist,
                    "timestamp": time.time()
                }

                # -------- 核心：只保留最新一帧 --------
                try:
                    self.frame_queue.put_nowait(frame)
                except mp.queues.Full:
                    try:
                        _ = self.frame_queue.get_nowait()
                    except:
                        pass
                    self.frame_queue.put_nowait(frame)

        finally:
            zed.close()
            print("[ZED] Image service stopped")


class ZEDSubscriber:
    def __init__(self, fps=30):
        self.queue = mp.Queue(maxsize=30)  # 队列最大 1，保证只保留最新帧
        self.proc = ZEDImageService(self.queue, fps=fps)
        self.proc.start()

    def get_latest(self):
        """
        非阻塞获取最新帧
        """
        try:
            return self.queue.get_nowait()
        except:
            return None

    def close(self):
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()


def visualize_depth(depth):
    depth_vis = np.nan_to_num(depth, nan=0.0, posinf=0.0)
    depth_vis = cv2.normalize(depth_vis, None, 0, 255, cv2.NORM_MINMAX)
    depth_vis = depth_vis.astype(np.uint8)
    return cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)


BROADCAST_PORT = 8201


if __name__ == "__main__":
    zed = ZEDSubscriber(fps=30)

    # ZMQ 广播：8200 端口
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind(f"tcp://*:{BROADCAST_PORT}")
    print(f"[ZED] 广播已启动: tcp://*:{BROADCAST_PORT}")

    try:
        while True:
            start = time.time()
            data = zed.get_latest()
            end = time.time()
            if data is None:
                continue

            left = data["left"]
            right = data["right"]
            depth = data["depth"]
            dist = data["distance_mm"]

            # 广播当前帧（订阅端可用 pickle.loads 解析）
            # 注意：这里将 numpy 数组先转成纯 Python list，避免在另一端反序列化时
            # 依赖 numpy 内部模块路径（例如 numpy._core.numeric），从而规避版本不兼容的报错。
            try:
                payload = pickle.dumps(
                    {
                        "left": left.tolist(),
                        "right": right.tolist(),
                        "depth": depth.tolist(),
                        "distance_mm": float(dist) if dist is not None else None,
                    },
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                pub.send(payload, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass

            # 显示中心点距离
            if dist is not None:
                cv2.putText(left, f"{dist:.1f} mm",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 0), 2)

            # cv2.imshow("ZED Left", left)
            # cv2.imshow("ZED Right", right)
            # cv2.imshow("ZED Depth", visualize_depth(depth))

            # if cv2.waitKey(1) & 0xFF == 27:
            #     break
    finally:
        pub.close()
        ctx.term()
        zed.close()
        cv2.destroyAllWindows()
