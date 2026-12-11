#!/bin/bash
# VLA 模型信号控制器 启动/停止脚本 (tmux 管理)
# 用法:
#   ./start_signal_ctl.sh start   - 启动程序
#   ./start_signal_ctl.sh stop    - 停止程序
#   ./start_signal_ctl.sh restart - 重启程序
#   ./start_signal_ctl.sh status  - 查看状态
#   ./start_signal_ctl.sh log     - 查看日志 (attach tmux)

SESSION_NAME="vla_signal_ctl"
WORK_DIR="/opt/project/robosim"
# 根据实际环境修改 Python 路径
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="controller/model_signal_ctl.py"

start() {
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[WARN] Session '$SESSION_NAME' already running."
        echo "  Use: $0 log    to view logs"
        echo "  Use: $0 stop   to stop first"
        return 1
    fi

    echo "[INFO] Starting $SCRIPT in tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME" -c "$WORK_DIR" \
        "$PYTHON_BIN -u $SCRIPT; echo '--- Process exited (press Enter to close) ---'; read"

    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[OK] Started successfully."
        echo "  View logs: $0 log"
        echo "  Or:        tmux attach -t $SESSION_NAME"
    else
        echo "[ERROR] Failed to start."
        return 1
    fi
}

stop() {
    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[INFO] Session '$SESSION_NAME' is not running."
        return 0
    fi

    echo "[INFO] Sending SIGINT to session '$SESSION_NAME'..."
    # 先发 Ctrl+C 让程序优雅退出
    tmux send-keys -t "$SESSION_NAME" C-c
    
    # 等待进程退出，最多等 10 秒
    for i in $(seq 1 5); do
        sleep 1
        if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
            echo "[OK] Stopped."
            return 0
        fi
    done

    # 超时则强制 kill
    echo "[WARN] Graceful stop timed out, force killing..."
    tmux kill-session -t "$SESSION_NAME" 2>/dev/null
    echo "[OK] Force killed."
}

restart() {
    stop
    sleep 1
    start
}

status() {
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[STATUS] Session '$SESSION_NAME' is RUNNING."
        tmux list-panes -t "$SESSION_NAME" -F "  PID: #{pane_pid}  CMD: #{pane_current_command}"
    else
        echo "[STATUS] Session '$SESSION_NAME' is NOT running."
    fi
}

log() {
    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[INFO] Session '$SESSION_NAME' is not running. Nothing to show."
        return 1
    fi
    echo "[INFO] Attaching to tmux session '$SESSION_NAME'..."
    echo "  Detach: press Ctrl+B then D"
    tmux attach-session -t "$SESSION_NAME"
}

case "${1}" in
    start)   start   ;;
    stop)    stop    ;;
    restart) restart ;;
    status)  status  ;;
    log)     log     ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|log}"
        echo ""
        echo "Commands:"
        echo "  start   - Start the VLA signal controller in tmux"
        echo "  stop    - Gracefully stop (SIGINT, then force kill after 10s)"
        echo "  restart - Stop then start"
        echo "  status  - Check if running"
        echo "  log     - Attach to tmux session to view live logs"
        exit 1
        ;;
esac
