// ============================================================
// MoveIt2 (ROS2 Humble) MoveGroupInterface 最小实例
// 四个操作：位姿目标规划 / 关节目标规划 / 笛卡尔直线 / 加障碍物绕障
// 前置：先启动 panda demo（提供 move_group 节点与假控制器）
//   ros2 launch moveit_resources_panda_moveit_config demo.launch.py
// 再运行本程序：
//   ./move_group_demo
// ============================================================
#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <thread>

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    // automatically_declare_parameters_from_overrides(true)：
    // MoveGroupInterface 需要从参数服务器读 robot_description 等参数
    auto node = rclcpp::Node::make_shared(
        "move_group_demo",
        rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

    // move_group 是异步通信，必须有 executor 在后台 spin，
    // 否则 getCurrentState 等服务调用会一直等不到响应（新手最常见的坑）
    std::thread spin_thread([node]() {
        rclcpp::executors::SingleThreadedExecutor exec;
        exec.add_node(node);
        exec.spin();
    });

    // "panda_arm" 是 SRDF 里定义的规划组（planning group）名
    moveit::planning_interface::MoveGroupInterface move_group(node, "panda_arm");
    moveit::planning_interface::PlanningSceneInterface scene;
    move_group.setPlanningTime(5.0);        // 规划超时
    move_group.setNumPlanningAttempts(5);   // 采样式规划器有随机性，多试几次

    RCLCPP_INFO(node->get_logger(), "参考坐标系: %s, 末端连杆: %s",
                move_group.getPlanningFrame().c_str(),
                move_group.getEndEffectorLink().c_str());

    // ---------- 1. 位姿目标（pose target）----------
    // 只给末端位姿，IK 由 MoveIt 的运动学插件内部解（对比：你项目自己调 mink）
    auto target_pose = move_group.getCurrentPose().pose;
    target_pose.position.z -= 0.1;              // 末端下移 10cm
    move_group.setPoseTarget(target_pose);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    bool ok = (move_group.plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
    RCLCPP_INFO(node->get_logger(), "位姿目标规划: %s", ok ? "成功" : "失败");
    if (ok) move_group.execute(plan);           // 发给控制器（demo 里是假控制器）

    // ---------- 2. 关节目标（joint target）----------
    // 直接给关节角，跳过 IK；适合"回零位"这类明确位形
    auto joint_values = move_group.getCurrentJointValues();
    joint_values[0] += 0.3;                     // 第 1 关节转 0.3 rad
    move_group.setJointValueTarget(joint_values);
    ok = (move_group.plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
    RCLCPP_INFO(node->get_logger(), "关节目标规划: %s", ok ? "成功" : "失败");
    if (ok) move_group.execute(plan);

    // ---------- 3. 笛卡尔直线（Cartesian path）----------
    // 与 1 的区别：1 只保证起终点，中间路径由规划器自由发挥；
    // 这里要求末端沿航点走直线（插值步长 1cm），适合涂胶/擦拭类任务
    std::vector<geometry_msgs::msg::Pose> waypoints;
    auto start_pose = move_group.getCurrentPose().pose;
    auto wp = start_pose;
    wp.position.y += 0.15;  waypoints.push_back(wp);
    wp.position.z -= 0.10;  waypoints.push_back(wp);

    moveit_msgs::msg::RobotTrajectory trajectory;
    double fraction = move_group.computeCartesianPath(
        waypoints, 0.01 /*eef_step 末端插值步长(m)*/, 0.0 /*jump_threshold*/, trajectory);
    RCLCPP_INFO(node->get_logger(), "笛卡尔路径覆盖率: %.1f%%", fraction * 100);
    if (fraction > 0.9) move_group.execute(trajectory);  // 覆盖率不够就别执行残路

    // ---------- 4. 加障碍物，规划绕障 ----------
    moveit_msgs::msg::CollisionObject box;
    box.header.frame_id = move_group.getPlanningFrame();
    box.id = "obstacle_box";
    shape_msgs::msg::SolidPrimitive primitive;
    primitive.type = primitive.BOX;
    primitive.dimensions = {0.2, 0.2, 0.4};     // 长宽高
    geometry_msgs::msg::Pose box_pose;
    box_pose.orientation.w = 1.0;
    box_pose.position.x = 0.4;
    box_pose.position.y = 0.0;
    box_pose.position.z = 0.2;
    box.primitives.push_back(primitive);
    box.primitive_poses.push_back(box_pose);
    box.operation = box.ADD;
    scene.applyCollisionObject(box);            // 写入规划场景
    rclcpp::sleep_for(std::chrono::milliseconds(500));  // 等场景同步

    target_pose.position.y += 0.3;              // 目标在障碍物另一侧
    move_group.setPoseTarget(target_pose);
    ok = (move_group.plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
    RCLCPP_INFO(node->get_logger(), "绕障规划: %s（RViz 里可看到轨迹绕过盒子）",
                ok ? "成功" : "失败");
    if (ok) move_group.execute(plan);

    rclcpp::shutdown();
    spin_thread.join();
    return 0;
}