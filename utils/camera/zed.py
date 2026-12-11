import pyzed.sl as sl
import numpy as np
import cv2
import math
import multiprocessing as mp
import time
import zmq
import threading
import logging
import pickle
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
#     handlers=[
#         logging.StreamHandler(),
#         # logging.FileHandler(LOG_FILE, encoding='utf-8'),
#     ]
# )

logger = logging.getLogger(__name__)

# --------------------- 工具函数 ---------------------
def resize_pad_square(img, size=256, pad_color=(0, 0, 0)):
    """
    将图像填充为正方形后 resize
    """
    if img is None:
        return None
    h, w = img.shape[:2]
    max_side = max(h, w)
    pad_top = (max_side - h) // 2
    pad_bottom = max_side - h - pad_top
    pad_left = (max_side - w) // 2
    pad_right = max_side - w - pad_left
    padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=pad_color)
    resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
    return resized

class ZEDImageService(mp.Process):
    """
    ZED 相机后台进程
    - 持续 grab
    - 永远只保存最新一帧
    - get_latest() 直接取
    """

    def __init__(self, frame_queue: mp.Queue, fps=30, resize_to=None):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.fps = fps
        self.running = True
        self.resize_to = resize_to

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
                    print("[ZED] Grab failed")
                    continue
                t1 = time.time()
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

                if self.resize_to is not None:
                    left = cv2.cvtColor(resize_pad_square(left, 256), cv2.COLOR_BGR2RGB)
                    right = cv2.cvtColor(resize_pad_square(right, 256), cv2.COLOR_BGR2RGB)
                    depth_map = resize_pad_square(depth_map, 256)
                
                frame = {
                    "left": left,
                    "right": right,
                    "depth": depth_map,
                    "distance_mm": dist,
                    "timestamp": time.time()
                }
                t2 = time.time()
                # print(f"[ZED] Grab and process time: {(t2-t1) * 1000} ms")
                # -------- 核心：只保留最新一帧 --------
                try:
                    self.frame_queue.put(frame)
                except mp.queues.Full:
                    try:
                        _ = self.frame_queue.get()
                    except:
                        pass
                    self.frame_queue.put(frame)

        finally:
            zed.close()
            print("[ZED] Image service stopped")


class ZEDSubscriber:
    def __init__(self, fps=30, resize_to=None):
        self.queue = mp.Queue(maxsize=1)
        self.proc = ZEDImageService(self.queue, fps=fps, resize_to=resize_to)
        self.proc.start()

        self.latest_frame = None
        self.running = True

        # 后台接收线程
        self.recv_thread = threading.Thread(
            target=self._recv_loop,
            daemon=True
        )
        self.recv_thread.start()

    def _recv_loop(self):
        """持续从 multiprocessing.Queue 接收最新帧"""
        while self.running:
            try:
                frame = self.queue.get()   # 阻塞等
                self.latest_frame = frame  # 只存最新
            except Exception as e:
                print("[ZEDSubscriber] recv error:", e)

    def get_latest(self):
        """
        O(1) 返回，不做 IPC
        """
        return self.latest_frame

    def close(self):
        self.running = False
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()


def visualize_depth(depth):
    depth_vis = np.nan_to_num(depth, nan=0.0, posinf=0.0)
    depth_vis = cv2.normalize(depth_vis, None, 0, 255, cv2.NORM_MINMAX)
    depth_vis = depth_vis.astype(np.uint8)
    return cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)


if __name__ == "__main__":
    zed = ZEDSubscriber(fps=30, resize_to=256)
    context = zmq.Context()
    socket_xr = context.socket(zmq.PUB)
    socket_xr.bind("tcp://*:5310")  # 监听5300端口
    # 额外起一个 PUB 在 8201 端口，供 show_pp.py 或其它客户端使用
    socket_xr_8201 = context.socket(zmq.PUB)
    socket_xr_8201.bind("tcp://*:8201")
    try:
        while True:
            start = time.time()
            zed_frame = zed.get_latest()
            end = time.time()
            # print(f"💡 接收图像耗时: {(end - start)*1000}ms")
            if zed_frame is None:
                # print("zed_frame is None")
                continue

            if zed_frame is not None:
                    try:
                        payload = pickle.dumps(
                            {
                                "left": zed_frame["left"].tolist(),
                                "right": zed_frame["right"].tolist(),
                                "depth": zed_frame["depth"].tolist(),
                                "distance_mm": float(zed_frame["distance_mm"]) if zed_frame["distance_mm"] is not None else None,
                            },
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                        socket_xr_8201.send(payload, flags=zmq.NOBLOCK)
                    except zmq.Again:
                        pass
                    left_frame = cv2.resize(zed_frame["left"], (1280, 720))
                    right_frame = cv2.resize(zed_frame["right"], (1280, 720))
                    depth_frame = cv2.resize(zed_frame["depth"], (1280, 720))
                    
                    end_rs = time.time()
                    print(f"resize cost: {(end_rs - start)*1000}ms")
                # if all_frames is not None:
                #     left_frame = cv2.resize(all_frames["218622270068"][0], (1280, 720))
                #     right_frame = cv2.resize(all_frames["218622270068"][0], (1280, 720))
                    
                    alpha_channel = np.ones((720, 2560), dtype=np.uint8) * 255
                    draw_pic = np.ones((720, 2560, 3), dtype=np.uint8) * 255
                    
                    draw_pic[0:720,0:1280] = left_frame
                    draw_pic[:,1280:] = right_frame
                    img_with_alpha = np.dstack((draw_pic, alpha_channel))  # RGB+Alpha (H,W,4)
                    _, buf = cv2.imencode('.jpg', img_with_alpha)
                    socket_xr.send(buf.tobytes())
    finally:
        zed.close()
        cv2.destroyAllWindows()
