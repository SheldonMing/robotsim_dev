from test_real.eval_v1 import RealEnvTester
import logging

logger = logging.getLogger(__name__)
import time

def test_real_eval_continus():
    tester = RealEnvTester()
    run_cnt = 100
    record_flag = True
    record_flag = False
    logger.info("Starting VLA model prediction...")
    try:
        for i in range(run_cnt):
            logger.info(f"Run {i+1} of {run_cnt}")
            tester.reset_status()
            time.sleep(5)
            if record_flag:
                tester.start_recording()
            else:
                tester.disable_recording()
            round_start = time.time()
            try:
                # 运行 duration 秒
                tester.run(duration=150)
                tester.clear_infer_state()
            finally:
                # 每轮都显式停止录制，确保帧落盘并清空状态
                if record_flag:
                    tester.stop_recording()
            round_elapsed = time.time() - round_start
            logger.info(f"stop vla mode {i+1}, round elapsed: {round_elapsed:.2f}s")
            time.sleep(2)
    finally:
        tester.stop()


if __name__ == "__main__":
    test_real_eval_continus()
