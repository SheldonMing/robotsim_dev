# 1. 复制 service 文件到 systemd 目录
sudo cp /opt/project/robosim/scripts/start_camera.service /etc/systemd/system/

# 2. 重新加载 systemd 配置
sudo systemctl daemon-reload

# 3. 启用开机自动启动
sudo systemctl enable start_camera.service

# 4. 立即启动服务（可选，测试用）
sudo systemctl start start_camera.service

# 5. 查看服务状态
sudo systemctl status start_camera.service