# 错误恢复模型测试
/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/zhenjiyanzheng_model_huifu_delta0_control /home/nvidia/zouxiaochuan/zhenjiyanzheng_data_huifu_delta0_control

# 翻转泡沫 1
/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/zhenjiyanzheng_model_fanzhuan_delta0_control /home/nvidia/zouxiaochuan/zhenjiyanzheng_data_fanzhuan_delta0_control

# 翻转泡沫 4 /home/nvidia/zouxiaochuan/ckpts/mixed_sofa_all_48_delta_action_model/pretrained_model
/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/ckpts/mixed_sofa_all_48_delta_action3_model_3w /home/nvidia/Documents/ZED/sim/real_robot_data/mixed_sofa_all_48_delta_action3

/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/ckpts/mixed_sofa_all_66_delta_action_v2_model_2w /home/nvidia/zouxiaochuan/datasets/mixed_sofa_all_66_delta_action_v2


/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/ckpts/light_soft_right_add_fail_29_delta_action_model /home/nvidia/zouxiaochuan/datasets/light_soft_right_add_fail_29_delta_action


/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/ckpts/light_soft_right_extra_62_delta_action_model /home/nvidia/zouxiaochuan/datasets/light_soft_right_extra_62_delta_action

# test dataset change
/home/nvidia/miniconda3/envs/lerobot/bin/python tests/test_serve2.py /home/nvidia/zouxiaochuan/ckpts/mixed_sofa_right_58_v2_delta_action_model_3w /home/nvidia/zouxiaochuan/datasets/mixed_sofa_right_58_v2_delta_action

HF_ENDPOINT=https://hf-mirror.com /home/user/miniconda3/envs/ai/bin/python tests/test_serve2.py /home/user/zouxiaochuan/17-36-32_zj2_cs32_d0c_2w

HF_ENDPOINT=https://hf-mirror.com /home/user/miniconda3/envs/ai/bin/python tests/test_serve2.py /home/user/zouxiaochuan/zhenji2_model_zhua191_d0c


HF_ENDPOINT=https://hf-mirror.com /home/user/miniconda3/envs/ai_old/bin/python /opt/project/robosim/tests/test_serve_old.py  /opt/project/ai/ckpts/paomo_0406_simple_test /opt/project/robosim/real_robot_paomo_data/data_20260406_235735


HF_ENDPOINT=https://hf-mirror.com /home/user/miniconda3/envs/ai_old/bin/python tests/test_serve2.py  /opt/project/ai/ckpts/paomo_0406_simple_test /opt/project/robosim/real_robot_paomo_data/data_20260406_235735



#需要等预测服务起来之后，启动转发服务
/home/nvidia/miniconda3/envs/teleop/bin/python /home/nvidia/Documents/ZED/sim/test_real/mock_model_server.py 