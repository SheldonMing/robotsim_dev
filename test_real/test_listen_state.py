import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool, String
import threading
import time
from datetime import datetime

# 你要监控的所有话题
TOPICS = {
    "/phi/motion/teleop/whole_body": {"type": Float64, "name": "全身远程控制"},
    "/phi/motion/torso": {"type": Float64, "name": "躯干状态"},
    "/phi/motion/torso/status": {"type": String, "name": "躯干状态详情"},
    "/phi/motion/torso/target_height_cmd": {"type": Float64, "name": "躯干目标高度指令"},
}

class PhiMotionMonitor(Node):
    def __init__(self):
        super().__init__("phi_motion_monitor")
        self.data = {}
        self.callbacks = {}

        # 为每个话题创建订阅
        for topic, info in TOPICS.items():
            self.data[topic] = "未收到数据"
            self.create_subscription(
                info["type"],
                topic,
                self._make_callback(topic),
                10
            )

    def _make_callback(self, topic):
        def callback(msg):
            # 自动解析数据
            if hasattr(msg, "data"):
                self.data[topic] = str(msg.data)
            else:
                self.data[topic] = str(msg)
        return callback

    def get_data(self, topic):
        return self.data.get(topic, "未知")

def clear_screen():
    print("\033c", end="")  # 清屏

def monitor_loop(node):
    while rclpy.ok():
        clear_screen()
        now = datetime.now().strftime("%H:%M:%S")
        
        print("=" * 60)
        print(f"📡 PHI Motion 实时监控  |  当前时间：{now}")
        print("=" * 60)
        
        for topic, info in TOPICS.items():
            value = node.get_data(topic)
            name = info["name"]
            print(f"✅ {name}")
            print(f"   话题：{topic}")
            print(f"   数值：\033[1;32m{value}\033[0m")
            print("-" * 60)
        
        print("\n按 Ctrl+C 退出监控\n")
        time.sleep(0.2)

def main():
    rclpy.init()
    node = PhiMotionMonitor()
    
    # 启动 ROS 2 自旋线程
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    
    print("✅ 启动 PHI Motion 监控...")
    time.sleep(0.5)
    
    try:
        monitor_loop(node)
    except KeyboardInterrupt:
        print("\n🛑 退出监控")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()