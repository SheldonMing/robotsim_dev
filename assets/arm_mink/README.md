# URDF Test 1211 测试配置说明

本文档说明为 `urdf_test_1211` 机器人添加的测试配置数据及其在 `arm_panda.py` 测试用例中的作用。

## 添加的数据结构

### 1. `arm.xml` 中的 `attachment_site` (第40行)

```xml
<site name="attachment_site" pos="0 0 0.08" size="0.02"/>
```

**含义：**
- **`site`**: MuJoCo 中的虚拟标记点，用于定义空间中的参考位置和方向
- **`name="attachment_site"`**: 站点名称，作为末端执行器的参考点
- **`pos="0 0 0.08"`**: 相对于 `link_6` 本体的位置偏移（单位：米）
  - `x=0, y=0, z=0.08` 表示在 link_6 的 z 轴正方向偏移 8 厘米
  - 这个位置对应 link_6 的几何体位置（第39行的 geom pos）
- **`size="0.02"`**: 可视化时站点标记的大小（2厘米），仅用于显示

**在测试中的作用：**
```python
# arm_panda.py 第47-52行
end_effector_task = mink.FrameTask(
    frame_name="attachment_site",  # 引用这个 site
    frame_type="site",
    position_cost=1.0,              # 位置跟踪权重
    orientation_cost=1.0,            # 姿态跟踪权重
    lm_damping=1.0,
)
```
- 作为逆运动学（IK）的目标参考点
- IK 求解器会计算关节角度，使 `attachment_site` 的位置和姿态匹配目标

### 2. `scene.xml` 中的 `target` mocap body (第31-33行)

```xml
<body name="target" pos="0.5 0 .5" quat="0 1 0 0" mocap="true">
  <geom name="target" type="box" size=".05 .05 .05" contype="0" conaffinity="0" rgba=".6 .3 .3 .2"/>
</body>
```

**含义：**
- **`mocap="true"`**: 标记为运动捕捉（motion capture）体，可以通过代码直接控制其位置和姿态
- **`pos="0.5 0 .5"`**: 初始世界坐标位置（x=0.5m, y=0m, z=0.5m）
- **`quat="0 1 0 0"`**: 初始四元数姿态（绕 y 轴旋转 180 度）
- **`geom`**: 可视化几何体
  - `type="box" size=".05 .05 .05"`: 5厘米的立方体
  - `rgba=".6 .3 .3 .2"`: 半透明的红棕色
  - `contype="0" conaffinity="0"`: 不参与碰撞检测

**在测试中的作用：**
```python
# arm_panda.py 第75行：初始化时，将 target 移动到 attachment_site 的位置
mink.move_mocap_to_frame(model, data, "target", "attachment_site", "site")
initial_target_position = data.mocap_pos[0].copy()

# arm_panda.py 第98行：每帧更新 target 位置，形成圆形轨迹
offset = np.array([
    amp * np.cos(2 * np.pi * freq * local_time),
    amp * np.sin(2 * np.pi * freq * local_time),
    0.0,
])
data.mocap_pos[0] = initial_target_position + offset

# arm_panda.py 第100-101行：将 target 的位姿作为 IK 目标
T_wt = mink.SE3.from_mocap_name(model, data, "target")
end_effector_task.set_target(T_wt)
```
- 作为 IK 跟踪的**目标点**
- 在可视化中显示为半透明的红色立方体
- 程序会移动这个目标，机器人末端执行器会跟随它

### 3. `scene.xml` 中的场景配置

#### 统计信息 (第4行)
```xml
<statistic center="0.3 0 0.4" extent="1"/>
```
- **`center`**: 场景中心点，用于自动调整视角
- **`extent`**: 场景范围大小

#### 物理参数 (第6-8行)
```xml
<option timestep="0.005" iterations="5" ls_iterations="8" integrator="implicitfast">
```
- **`timestep="0.005"`**: 仿真时间步长 5 毫秒（200 Hz）
- **`iterations`**: 约束求解迭代次数
- **`integrator="implicitfast"`**: 快速隐式积分器

#### 视觉设置 (第14-18行)
```xml
<visual>
  <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
  <global azimuth="120" elevation="-20"/>
</visual>
```
- 光照和视角设置，用于 MuJoCo 查看器

#### 地面和天空 (第21-25, 30行)
```xml
<geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
```
- 创建地面平面，带棋盘纹理
- 提供视觉参考和碰撞检测

## 测试用例工作流程

### 初始化阶段 (arm_panda.py 第41-76行)

1. **加载模型** (第42行)
   ```python
   model = mujoco.MjModel.from_xml_path(_XML.as_posix())
   ```
   - 加载 `scene.xml`，它会自动包含 `arm.xml`

2. **创建配置和任务** (第45-55行)
   ```python
   configuration = mink.Configuration(model)  # 机器人配置（关节角度等）
   end_effector_task = mink.FrameTask(...)    # 末端执行器跟踪任务
   posture_task = mink.PostureTask(...)       # 姿态保持任务
   ```

3. **初始化位置** (第63-75行)
   ```python
   mujoco.mj_resetData(model, data)           # 重置到初始状态
   configuration.update(data.qpos)           # 更新配置
   mink.move_mocap_to_frame(..., "target", "attachment_site", "site")
   ```
   - 将 `target` 移动到 `attachment_site` 的当前位置
   - 这样初始时目标就在末端执行器位置

### 运行循环 (arm_panda.py 第86-120行)

每帧执行以下步骤：

1. **更新目标位置** (第91-98行)
   ```python
   offset = np.array([
       amp * np.cos(2 * np.pi * freq * local_time),  # x 方向：圆形轨迹
       amp * np.sin(2 * np.pi * freq * local_time),  # y 方向：圆形轨迹
       0.0,                                          # z 方向：不变
   ])
   data.mocap_pos[0] = initial_target_position + offset
   ```
   - 创建**圆形轨迹**：半径 0.1m，频率 0.2 Hz
   - 目标在 xy 平面做圆周运动

2. **设置 IK 目标** (第100-101行)
   ```python
   T_wt = mink.SE3.from_mocap_name(model, data, "target")
   end_effector_task.set_target(T_wt)
   ```
   - 将 `target` 的位姿（SE3 变换）设置为 IK 目标
   - `SE3` 表示 3D 空间中的刚体变换（位置 + 旋转）

3. **求解逆运动学** (第103-111行)
   ```python
   converge_ik(configuration, tasks, dt, ...)
   ```
   - 调用 `mink.solve_ik()` 计算关节速度
   - 积分得到新的关节角度
   - 重复最多 20 次，直到位置和姿态误差小于阈值

4. **应用控制** (第114-117行)
   ```python
   data.ctrl[:num_actuators] = configuration.q[:num_actuators]
   mujoco.mj_step(model, data)
   ```
   - 将计算出的关节角度应用到控制器
   - 执行物理仿真一步

## 数据流图

```
target (mocap body)
    ↓ [更新位置：圆形轨迹]
SE3.from_mocap_name()
    ↓ [获取位姿]
end_effector_task.set_target()
    ↓ [设置 IK 目标]
mink.solve_ik()
    ↓ [计算关节速度]
configuration.integrate_inplace()
    ↓ [更新关节角度]
data.ctrl = configuration.q
    ↓ [应用到仿真]
mujoco.mj_step()
    ↓ [物理更新]
attachment_site (跟随 target)
```

## 关键参数说明

### IK 参数 (arm_panda.py 第14-18行)
- **`SOLVER = "daqp"`**: 使用 DAQP 求解器（二次规划）
- **`POS_THRESHOLD = 1e-4`**: 位置误差阈值 0.0001 米
- **`ORI_THRESHOLD = 1e-4`**: 姿态误差阈值（四元数差）
- **`MAX_ITERS = 20`**: 每帧最多迭代 20 次

### 轨迹参数 (arm_panda.py 第79-80行)
- **`amp = 0.10`**: 圆形轨迹半径 10 厘米
- **`freq = 0.2`**: 频率 0.2 Hz（5 秒一圈）

### 任务权重 (arm_panda.py 第50-51, 54行)
- **`position_cost=1.0`**: 位置跟踪权重
- **`orientation_cost=1.0`**: 姿态跟踪权重
- **`posture_task cost=1e-2`**: 姿态保持权重（较小，允许关节移动）

## 总结

添加的数据实现了：
1. **`attachment_site`**: 定义末端执行器参考点，IK 跟踪的目标
2. **`target` mocap body**: 可移动的目标点，生成跟踪轨迹
3. **`scene.xml`**: 完整的测试场景，包含环境、光照、物理参数

测试用例通过逆运动学求解，使机器人的 `attachment_site` 始终跟踪 `target` 的位置和姿态，实现末端执行器的精确控制。

