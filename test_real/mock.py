#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import zmq
import json
import time
import math
import argparse

def now():
    return time.time()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="tcp://*:4399", help="ZMQ bind address, e.g. tcp://*:4399")
    parser.add_argument("--hz", type=float, default=10.0, help="publish rate (Hz)")
    parser.add_argument("--scenario", choices=["loop", "scripted"], default="scripted",
                        help="loop: always send base; scripted: start->base->reset->base->end")
    parser.add_argument("--amp_xy", type=float, default=0.4, help="amplitude for base_X/base_Y motion")
    parser.add_argument("--amp_pitch", type=float, default=0.8, help="amplitude for pitch (rad)")
    parser.add_argument("--seed_x", type=float, default=0.0, help="offset for base_X")
    parser.add_argument("--seed_y", type=float, default=0.0, help="offset for base_Y")
    args = parser.parse_args()

    dt = 1.0 / args.hz

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.PUB)
    sock.bind(args.bind)

    topic = b"control"

    print(f"[MOCK] PUB bind: {args.bind} | hz={args.hz} | scenario={args.scenario}")
    print("[MOCK] msg format: [b'control', json_bytes]")

    t0 = now()
    last_script_step = -1
    step_t0 = t0

    def make_state(t):
        """
        生成一组“看起来像真实动作”的 base_X/base_Y/pitch
        - base_X/base_Y: Lissajous/圆形轨迹
        - pitch: 正弦变化，范围大概 [-amp_pitch, +amp_pitch]
        """
        w = 0.6  # motion speed
        base_X = args.seed_x + args.amp_xy * math.cos(w * (t - t0))
        base_Y = args.seed_y + args.amp_xy * math.sin(w * (t - t0) * 0.9)
        pitch  = args.amp_pitch * math.sin(w * (t - t0) * 1.3)
        # 保证 pitch 在 [-pi, pi]（和你原程序最后一步一致）
        pitch = (pitch + math.pi) % (2 * math.pi) - math.pi
        return base_X, base_Y, pitch

    while True:
        start = now()
        base_X, base_Y, pitch = make_state(start)

        if args.scenario == "loop":
            cmd = "base"
        else:
            # scripted: 按时间阶段自动发不同 command，便于你验证接收端逻辑
            # 0~2s: start
            # 2~6s: base
            # 6~7s: reset (发一次)
            # 7~11s: base
            # 11~13s: end
            # 13s后循环回到 start
            phase = (start - step_t0)

            if phase < 2.0:
                cmd = "start"
            elif phase < 6.0:
                cmd = "base"
            elif phase < 7.0:
                # reset 只发一次，避免刷屏
                if last_script_step != 2:
                    cmd = "reset"
                    last_script_step = 2
                else:
                    cmd = "base"
            elif phase < 11.0:
                cmd = "base"
            elif phase < 13.0:
                cmd = "end"
            else:
                # 进入下一轮
                step_t0 = start
                last_script_step = -1
                cmd = "start"

        msg = {
            "command": cmd,
            "base_X": base_X,
            "base_Y": base_Y,
            "pitch": pitch,
        }

        sock.send_multipart([topic, json.dumps(msg).encode("utf-8")])

        end = now()
        print(f"[TX] {cmd:5s} base_X={base_X:+.3f} base_Y={base_Y:+.3f} pitch={pitch:+.3f} | dt={(end-start)*1000:.2f}ms")

        # 保持频率
        elapsed = end - start
        if elapsed < dt:
            time.sleep(dt - elapsed)
        else:
            print("[WARN] loop took too long")

if __name__ == "__main__":
    main()
