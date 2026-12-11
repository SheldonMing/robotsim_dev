#!/bin/bash

echo "kill camera..."
tmux kill-session -t camera
echo "start camera..."
sleep 1
tmux new-session -d -s camera

tmux rename-window -t 1 'bringup'

tmux split-window -h
tmux split-window -v
tmux select-pane -t 1
tmux split-window -v
echo "start camera bringup..."
tmux send-keys -t 1 "bash /opt/project/orbbecsdk_ros2_ws/run.sh" C-m
tmux send-keys -t 2 "bash /opt/project/realsense_ros2_ws/left.sh" C-m
tmux send-keys -t 3 "bash /opt/project/realsense_ros2_ws/right.sh" C-m
tmux send-keys -t 4 "htop" C-m

# 如果是手动运行，取消下面这行注释以自动 attach
# tmux attach-session -t camera

# 退出 session
# tmux detach -s camera