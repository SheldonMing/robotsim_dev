import pyzed.sl as sl

init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD720  # 先用低分辨率
init_params.camera_fps = 30
init_params.sdk_verbose = True

zed = sl.Camera()
err = zed.open(init_params)
if err != sl.ERROR_CODE.SUCCESS:
    print("ZED open failed:", err)
else:
    print("ZED detected successfully, serial:", zed.get_camera_information().serial_number)
    zed.close()
