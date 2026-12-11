from config.constants import *
from robot.state_subscriber import ArmStateSubscriber
import time

def test_arm_state_sub():
    state_subscriber = ArmStateSubscriber(host=ROBOT_ADDR, transport=ROBOT_STATE_TRANSPORT)
    state_subscriber.start()
    time.sleep(2)
    run_cnt = 10
    for i in range(run_cnt):
        r_arm, l_arm = state_subscriber.get_latest()
        print(f'right arm {r_arm}')
        print(f'left arm {l_arm}')
        time.sleep(1)
    state_subscriber.stop()
    
if __name__ == "__main__":
    test_arm_state_sub()
