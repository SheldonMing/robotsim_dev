"""真实机器人的通信封装：状态订阅（读）与控制指令下发（写）。

结构上分两层：
  1. ControlSenderThread —— 发送侧。业务线程只把指令塞进队列，真正的 ZMQ send
     在后台线程里按固定间隔执行，避免网络阻塞拖慢控制主循环。
  2. Robot —— 对外接口。聚合三路输入（双臂状态、底盘/腰部状态）与一路输出
     （控制指令），并按 24 维协议拼装/下发。

两条 ZMQ 通道互相独立：
  状态（SUB）  机器人驱动板 → 本进程     tcp://{ip}:5555 右臂 / :5565 左臂
  控制（PUB/DEALER） 本进程 → 机器人     ipc:///tmp/teleop_8848（默认）

24 维状态/控制向量协议（与 utils/teleop_utils.py 的 control_action 一致）：
  [0:3]   底盘 base_x / base_y / base_z
  [3]     底盘朝向角
  [4]     腰部升降高度
  [5]     腰部侧倾角
  [6:8]   头部两关节
  [8:15]  右手末端位姿 [x,y,z, qw,qx,qy,qz]
  [15]    右夹爪开度
  [16:23] 左手末端位姿
  [23]    左夹爪开度
（权威说明见 PROJECT_GUIDE.md 第 2.1 节；四元数为 wxyz 序。）
"""
from __future__ import annotations

import json
import queue
import threading
import time
from enum import Enum
from typing import Optional

import numpy as np
import zmq
import logging
logger = logging.getLogger(__name__)

from robot.state_subscriber import ArmStateSubscriber
from robot.robot_base_subscriber import RosRobotBaseSubscriber
from config.constants import HEAD_MOTOR_IN_RIGHT_ARM


class RobotType(Enum):
    """机器人类型枚举

    取值直接决定两件事：
      * 是否启动底盘/腰部订阅（只有 HUMANOID 有底盘）
      * 上层如何解释第 4~7 号槽位（桌面双臂无腰部/头部自由量度，会被写死成常）
    """
    DESKTOP_DUAL_ARM = "desktop_dual_arm"  # 固定双臂桌面版
    HUMANOID = "humanoid"                  # 人形整机


class ControlSenderThread(threading.Thread):
    """后台控制命令发送线程，负责通过 ZMQ PUB 下发控制指令。

    这是典型的「生产者-消费者」结构：
      生产者 = 控制主循环（10Hz 左右），调用 put_control 入队后立即返回
      消费者 = 本线程，从队列取消息、按 send_interval 限速后 send

    为什么要多一个线程：ZMQ 的 send 在 HWM 满或对端未就绪时可能阻塞。
    如果直接在控制主循环里 send，一次阻塞就会打乱整个控制节拍（控制周期抖动）。
    用队列把「产生指令」和「发送指令」解耦，主循环的时间确定性不受网络影响。
    """

    def __init__(
        self,
        pub_socket: zmq.Socket,
        secondary_socket: Optional[zmq.Socket] = None,
        max_queue_size: int = 10,
        send_interval: float = 0.005,
    ) -> None:
        """
        Args:
            pub_socket: ZMQ PUB socket（主通道）
            secondary_socket: ZMQ DEALER socket（可选副通道，用于同时下发两路）
            max_queue_size: 队列最大长度
            send_interval: 发送间隔（秒），控制发送频率，默认 5ms (200Hz = 200 条/秒)

        说明：daemon=True 表示主线程退出时本线程被强制终止，
        不需要显式 join（但 Robot.close 里仍会调 stop 做优雅收尾）。
        """
        super().__init__(daemon=True)
        self._pub_socket = pub_socket
        # 队列元素是 dict（待序列化的消息）；None 作为「结束哨兵」
        self._queue: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=max_queue_size)
        self._running = True
        self._send_interval = send_interval
        self._last_send_time = 0.0
        self.secondary_socket = secondary_socket

    def put_control(self, body_ctl_msg: dict) -> None:
        """将控制命令放入队列（非阻塞，如果队列满则丢弃旧数据）。

        策略是「丢弃最旧（drop-oldest）」而不是「丢弃最新」：
        队列里堆积说明发送跟不上，此时最新指令才代表当前该有的姿态，
        旧指令已经过期，丢掉它比丢掉新的更合理（保证时效性优于完整性）。
        """
        try:
            self._queue.put_nowait(body_ctl_msg)
            logger.info(f"[Robot] Put control len {self._queue.qsize()}")
        except queue.Full:
            try:
                logger.warning("Queue is full, discarding old data")
                self._queue.get_nowait()
                self._queue.put_nowait(body_ctl_msg)
            except queue.Empty:
                pass

    def run(self) -> None:
        while self._running:
            try:
                # timeout=1.0：阻塞最多 1 秒，既省 CPU 又能定期回到循环条件检查 _running
                body_ctl_msg = self._queue.get(timeout=1.0)
                if body_ctl_msg is None:
                    # 结束哨兵：stop() 会置 _running=False 后再投递 None，
                    # 因此 continue 回到 while 判断时循环即退出
                    logger.info("[Robot] Control sender thread stopped")
                    continue

                # 频率控制：确保两次发送之间有足够间隔
                # 用 time.time() 做累计节流；若两次调用间隔已超过 send_interval 则不睡眠。
                # 注意：生产端约 10Hz（100ms），而这里限的是 200Hz（5ms），
                # 实际几乎不会触发限速，只在上层突发高频调用时才起作用。
                elapsed = time.time() - self._last_send_time
                if elapsed < self._send_interval:
                    time.sleep(self._send_interval - elapsed)
                req_body = json.dumps(body_ctl_msg).encode("utf-8")
                try:
                    self._pub_socket.send(req_body)
                except zmq.Again:
                    # 触发条件：SNDTIMEO 到期（HWM 满或对端不可达）。
                    # 这里选择丢帧继续，不做重试重发：控制指令是周期性覆盖的，
                    # 补发一条过期指令没有价值，反而会加剧拥堵。
                    logger.warning("[Robot] Send timeout, message dropped")
                # send secondary socket（副通道发同一份字节串，保证两路内容一致）
                if self.secondary_socket is not None:
                    try:
                        self.secondary_socket.send(req_body)
                    except zmq.Again:
                        logger.warning("[Robot] Secondary send timeout, message dropped")
                self._last_send_time = time.time()
                # logger.info(f"[Robot] Sent control message: {req_body}")
            except queue.Empty:
                # 1 秒内没有新指令：属正常空闲，回到循环顶部重新检查 _running
                continue
            except Exception as e:  # pragma: no cover - 防御性日志
                # 兜底：任何未预期异常都不让线程退出，睡 10ms 后继续。
                # 代价是若异常是持续性的，会变成 100Hz 的错误日志刷屏。
                logger.error(f"[Robot] Control sender thread error: {e}")
                time.sleep(0.01)

    def stop(self) -> None:
        """停止发送线程。

        顺序很重要：先置 _running=False 让循环条件失效，再投递 None 唤醒
        可能正阻塞在 get(timeout=1.0) 的线程，最后 join 等它退出。
        """
        logger.warning("[Robot] Stopping control sender thread")
        self._running = False
        self._queue.put(None)
        self.join(timeout=1.0)

    def reset(self) -> None:
        """清空控制命令队列。

        用途：切换控制来源（如从回放切回遥操作）时，把上一来源残留的指令清掉，
        避免新来源的第一帧被旧指令「抢跑」。
        """
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


class Robot:
    """真实机器人封装，负责状态订阅与控制指令下发。"""

    def __init__(
        self,
        kinematics=None,
        *,
        robot_type: RobotType = RobotType.HUMANOID,
        is_joint: bool = False,
        control_endpoint: str = "ipc:///tmp/teleop_8848",
        secondary_control_endpoint: Optional[str] = None,
        state_transport: str = "ipc",
        robot_ip: str = "127.0.0.1",
        right_port: int = 5555,
        left_port: int = 5565,
        control_id: str = "teleop",
        control_mode: int = zmq.PUB,
    ) -> None:
        """
        Args:
            kinematics: 运动学求解器（用于从关节计算笛卡尔位姿，可为 None）
            robot_type: 机器人类型 (DESKTOP_DUAL_ARM: 固定双臂桌面版, HUMANOID: 人形整机)
            is_joint: 是否以关节角状态表示
            control_endpoint: ZMQ 控制通道地址。PUB 模式下 bind，DEALER 模式下 connect
            secondary_control_endpoint: 可选副通道地址（仅 DEALER 生效）
            state_transport: 状态订阅传输方式，"tcp" 或 "ipc"
            right_port: 右臂状态端口（robot_ip 上的端口）
            left_port: 左臂状态端口
            control_id: DEALER socket 的 IDENTITY 名称，对端用它区分发送方
            control_mode: 控制套接字类型，zmq.PUB（默认）或 zmq.DEALER
        """
        self.robot_type = robot_type
        self.kinematics = kinematics
        self.is_joint = is_joint

        logger.info(f"Initializing Robot with type: {robot_type.value}")

        # 控制发布, 控制消息要保证可靠到达，有序设置，使用 ROUTER + DEALER 模式
        # zmq.Context.instance() 返回进程级单例上下文，供所有 socket 共享；
        # 上下文是线程安全的，socket 不是（每个 socket 只能在一个线程里用）。
        ctx = zmq.Context.instance()
        pub_socket = ctx.socket(control_mode)
        secondary_socket = None
        if control_mode == zmq.DEALER:
            # IDENTITY：给本端起个名字，ROUTER 端靠它寻址回包
            pub_socket.setsockopt(zmq.IDENTITY, control_id.encode("utf-8"))
            # 设置发送高水位和超时，防止 send 阻塞导致队列堆积
            # SNDHWM：发送队列最多缓存多少条未发出的消息，满了之后按 SNDTIMEO 超时丢弃
            pub_socket.setsockopt(zmq.SNDHWM, 10)
            # ⚠ SNDTIMEO 单位是毫秒，这里设的是 20ms（下方注释写的 100ms 与代码不一致，以代码为准）
            pub_socket.setsockopt(zmq.SNDTIMEO, 20)  # 发送超时 100ms
            # LINGER=0：close 时立即丢弃未发出的消息，不等待对端；
            # 避免进程退出时卡在「等最后一帧发出去」上
            pub_socket.setsockopt(zmq.LINGER, 0)
            # DEALER 是主动方，connect 到对端已 bind 的地址
            pub_socket.connect(control_endpoint)
            # init secondary socket
            if secondary_control_endpoint is not None:
                secondary_socket = ctx.socket(zmq.DEALER)
                secondary_socket.setsockopt(zmq.IDENTITY, control_id.encode("utf-8"))
                secondary_socket.setsockopt(zmq.SNDHWM, 10)
                secondary_socket.setsockopt(zmq.SNDTIMEO, 100)
                secondary_socket.setsockopt(zmq.LINGER, 0)
                secondary_socket.connect(secondary_control_endpoint)

        elif control_mode == zmq.PUB:
            # PUB 是广播方，必须 bind；subscribe 端 connect 过来。
            # 注意 PUB 无订阅者时消息直接丢弃，不会排队等连接建立。
            pub_socket.bind(control_endpoint)
        self._pub_socket = pub_socket
        self._secondary_socket = secondary_socket
        self._control_thread = ControlSenderThread(pub_socket, secondary_socket=secondary_socket)
        self._control_thread.start()

        # 状态订阅（内部为每臂各起一个 SUB 线程，CONFLATE=1 只保留最新帧）
        self._state_sub = ArmStateSubscriber(
            host = robot_ip,
            transport=state_transport,
            right_port=right_port,
            left_port=left_port,
        )
        self._state_sub.start()

        # 人形整机: 订阅底盘和腰部数据
        # 桌面双臂机型没有底盘，不启动（保持 None，get_base_state 会返回 None）
        self._base_sub: RosRobotBaseSubscriber | None = None
        if self.robot_type == RobotType.HUMANOID:
            self._base_sub = RosRobotBaseSubscriber(print_data=False)
            self._base_sub.start()
            logger.info("Started RosRobotBaseSubscriber for HUMANOID robot")

    # -------- 状态相关 --------
    def get_raw_state(self):
        """返回底层 ArmStateSubscriber 的原始双臂状态字典。

        Returns:
            (right, left) 二元组，每个元素是 dict 或 None，通常包含：
              "cartesians": 7 维 [x,y,z, qw,qx,qy,qz]（末端位姿）
              "positions":  关节/电机读数，[0:6] 为六轴关节角，[6] 为夹爪，
                            [7:9] 为头部的两个电机
        """
        return self._state_sub.get_latest()

    def get_base_state(self) -> list | None:
        """获取底盘和腰部状态 (仅人形整机可用)

        Returns:
            list: [base_x, base_y, base_z, base_yaw, waist_height] 或 None

        注意：base_z 在底层订阅器里是写死的 0.0（里程计只提供平面位姿），
        且 base_yaw 实际由四元数解算（订阅器内部函数名为 quat_to_yaw）。
        """
        if self._base_sub is None:
            return None
        return self._base_sub.get_all_data()

    def get_odom_data(self):
        """获取底盘里程计原始数据 (仅人形整机可用)

        Returns:
            ROS2 的 nav_msgs/Odometry 对象（含 pose 与 twist），或 None
        """
        if self._base_sub is None:
            return None
        return self._base_sub.get_odom_data()

    def get_torso_data(self):
        """获取腰部位姿原始数据 (仅人形整机可用)

        Returns:
            ROS2 的 geometry_msgs/PoseStamped 对象，或 None
        """
        if self._base_sub is None:
            return None
        return self._base_sub.get_torso_data()

    def get_state(self) -> np.ndarray:
        """返回拼接后的机器人状态向量。

        - 当 is_joint=True 时，返回关节角形式（长度 22）
        - 否则返回笛卡尔位姿形式（长度 24）

        24 维布局见模块 docstring。要点：右手在 [8:15]、左手在 [16:23]，
        夹爪分别在 [15] 与 [23]（来自 positions[6]，已被多个下游脚本独立印证）。
        """
        state_dual_arm = self.get_raw_state()
        # 启动初期尚未收到驱动板数据时返回全零向量而不是 None。
        # 好处是调用方不用判空；代价是无法区分「没数据」和「数据确实全零」。
        if state_dual_arm is None:
            return np.zeros(24 if not self.is_joint else 22, dtype=np.float32)

        if self.is_joint:
            # 关节角模式（22 维）。注意这套布局与本文件的 24 维布局并不一致：
            # 未填底盘 [0:5]、未填右夹爪，且 [6:8] 取的是 positions[6:8]
            # （即夹爪 + 第一个头部电机）。属于实验路径，接入前需确认。
            state = np.zeros(22, dtype=np.float32)
            state[8:14] = state_dual_arm[0]["positions"][:6]   # 右臂六关节
            state[15:21] = state_dual_arm[1]["positions"][:6]  # 左臂六关节
            state[6:8] = state_dual_arm[1]["positions"][6:8]   # 左臂通道的夹爪 + 头部电机
            return state

        state = np.zeros(24, dtype=np.float32)
        # 末端位姿：7 维 = 位置 3 + 四元数 4（wxyz 序）
        if state_dual_arm[0] is not None:
            state[8:15] = state_dual_arm[0]["cartesians"]
        if state_dual_arm[1] is not None:
            state[16:23] = state_dual_arm[1]["cartesians"]
        # head on which arm
        # 头部两个电机挂在哪块驱动板上是可配置的（HEAD_MOTOR_IN_RIGHT_ARM）：
        # True → 从右臂驱动板读 positions[7:9]；False → 本分支不做赋值，
        # 于是 state[6:8] 保持 0（左臂分支的赋值目前被注释掉）。
        if HEAD_MOTOR_IN_RIGHT_ARM:
            state[6:8] = state_dual_arm[0]["positions"][7:9]
        else:
            pass
            # state[6:8] = state_dual_arm[1]["positions"][7:9]
        # 夹爪开度：驱动板上报的是第 7 个电机（索引 6）
        state[15] = state_dual_arm[0]["positions"][6]
        state[23] = state_dual_arm[1]["positions"][6]

        base_state = self.get_base_state()
        if base_state is not None:
            base_arr = np.asarray(base_state, dtype=np.float32)
            # 前两维取负：底盘的里程计坐标系与遥操作侧约定的水平面轴向相反，
            # 这里做一次符号翻转来对齐（属于约定适配，不是物理量本身变了）。
            base_arr[:2] = -base_arr[:2]
            # 只填 [0:5]；其中 [2] 是订阅器写死的 0.0，[4] 是腰高绝对值。
            # 注意 [5]（腰部侧倾）当前不填充，保持 0。
            state[0:5] = base_arr[0:5]
        return state

    # -------- 控制相关 --------
    def send_body_control(self, control: np.ndarray) -> None:
        """发送 body_ctl 控制命令。

        指令走队列异步发出，本方法立即返回（不阻塞控制主循环）。
        data 为 24 维控制向量，序列化成 JSON 里的列表。
        """
        body_ctl_msg = {
            "command": "body_ctl",
            "data": control.tolist(),
            "timestamp": time.time(),
        }
        self._control_thread.put_control(body_ctl_msg)

    def send_together(self, control: np.ndarray) -> None:
        """发送 together 控制命令。

        语义是「整体一起运动」：让底盘、腰部、双臂同时从当前状态出发，
        避免各关节按各自节奏启动造成的姿态错位。
        """
        together_msg = {
            "command": "together",
            "data": control.tolist(),
            "timestamp": time.time(),
        }
        self._control_thread.put_control(together_msg)

    def send_start(self) -> None:
        """发送开始命令（单向下发，不等待确认）。

        带 RCVTIMEO 的 REQ/REP 版本见 send_start_confirmation。
        """
        msg = {"command": "start", "timestamp": time.time()}
        self._control_thread.put_control(msg)

    def send_back_zero(self) -> None:
        """发送回零命令（让机器人回到零位姿态）。"""
        msg = {"command": "back_zero", "timestamp": time.time()}
        self._control_thread.put_control(msg)

    def send_control_dict(self, message: dict) -> None:
        """将任意控制 JSON 放入与 send_body_control 相同的发送队列（DEALER 身份一致）。

        用于发送协议扩展命令，而不必新增方法。因为复用同一个 socket，
        对端看到的 IDENTITY 与普通控制指令一致，不需要额外路由配置。
        """
        self._control_thread.put_control(message)

    def send_start_confirmation(
        self,
        action_req_addr: str,
        timeout_ms: int = 5000,
    ) -> None:
        """通过 REQ/REP 与上位机确认开始指令。

        与 send_start 的区别：这里要等对端回执，是「请求-应答（REQ/REP）」模式，
        保证上位机真的收到并接受了 start，才继续后续流程。

        注意：REQ 套接字有严格的状态机约束——必须「发一条、收一条」交替，
        中途漏收会导致下一条 send 报 EFSM。这里每次调用都新建 socket 并关闭，
        避免了状态残留。代价是每次都要新建并终止一个 Context，开销较大，
        不适合高频调用（仅限启动握手阶段使用）。
        """
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REQ)
        sock.connect(action_req_addr)
        # RCVTIMEO：recv 最多等 timeout_ms 毫秒，超时抛 zmq.Again
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)

        try:
            start_msg = {"command": "start"}
            sock.send(json.dumps(start_msg).encode("utf-8"))

            response = sock.recv()
            result = json.loads(response.decode("utf-8"))
            if result.get("status") == "ok":
                logger.info("Server confirmed start")
            else:
                logger.warning(
                    f"Start confirmation failed: {result.get('message', 'unknown')}"
                )
        except zmq.Again:
            logger.error("Timeout receiving start response")
        except json.JSONDecodeError as e:
            # 对端返回了非 JSON 内容（版本不匹配或发错端口）
            logger.error(f"Failed to parse start response: {e}")
        finally:
            # 无论成功失败都关闭 socket 并终止本函数私有的 context，
            # 否则会泄漏文件描述符与后台 I/O 线程
            sock.close()
            ctx.term()

    def reset(self) -> None:
        """重置机器人控制队列（清空尚未发出的指令）。"""
        self._control_thread.reset()

    def close(self) -> None:
        """释放资源。

        顺序：先停底盘订阅（ROS 线程）→ 再停控制发送线程 → 最后关 socket。
        先停线程再关 socket，避免线程还在用 socket 时被关闭导致异常。
        """
        # 停止底盘订阅 (人形整机)
        if self._base_sub is not None:
            self._base_sub.stop()
            self._base_sub = None

        try:
            if hasattr(self, "_control_thread") and self._control_thread is not None:
                self._control_thread.stop()
        finally:
            # 用 try/except 包住：这两个 socket 可能已在别处关闭，
            # 重复关闭抛的异常不应阻断后续清理
            try:
                self._pub_socket.close()
            except Exception:
                pass
            try:
                if self._secondary_socket is not None:
                    self._secondary_socket.close()
            except Exception:
                pass
        # 状态订阅在进程结束时会自动退出，这里无需强停
