import pymeshlab
import traceback
import os
from pathlib import Path
from loguru import logger

def compress_stl_to_limit(input_path, output_path, target_faces=80000):
    try:
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(input_path)
        
        ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=target_faces,
                        preservenormal=True, preserveboundary=False, boundaryweight=100)
        
        ms.save_current_mesh(output_path)
        print(f"文件已成功压缩: {output_path}")
        return True
    except Exception as e:
        print(f'压缩发生错误：{e}\n')
         
        logger.error(traceback.format_exc())
        return False

def compress_all_stl_in_folder(folder_path=None, target_faces=80000, output_suffix="_compressed"):
    """
    遍历文件夹内所有STL文件并进行压缩
    
    Args:
        folder_path: 文件夹路径，默认为当前脚本所在目录
        target_faces: 目标面数
        output_suffix: 输出文件后缀，设为None则覆盖原文件
    """
    if folder_path is None:
        folder_path = Path(__file__).parent
    else:
        folder_path = Path(folder_path)
    
    # 查找所有STL文件（不区分大小写）
    stl_files = list(folder_path.glob("*.stl")) + list(folder_path.glob("*.STL"))
    # 去重（Windows不区分大小写可能会重复）
    stl_files = list(set(stl_files))
    
    if not stl_files:
        print("当前文件夹内没有找到STL文件")
        return
    
    print(f"找到 {len(stl_files)} 个STL文件，开始压缩...")
    
    success_count = 0
    fail_count = 0
    
    for stl_file in stl_files:
        print(f"\n正在处理: {stl_file.name}")
        
        if output_suffix:
            # 生成带后缀的输出文件名
            output_path = stl_file.parent / f"{stl_file.stem}{output_suffix}{stl_file.suffix}"
        else:
            # 覆盖原文件
            output_path = stl_file
        
        if compress_stl_to_limit(str(stl_file), str(output_path), target_faces):
            success_count += 1
        else:
            fail_count += 1
    
    print(f"\n压缩完成！成功: {success_count}, 失败: {fail_count}")

if __name__ == "__main__":
    # 遍历当前文件夹内的STL文件并压缩
    # 可以修改参数：
    # - target_faces: 目标面数（默认80000）
    # - output_suffix: 输出后缀（默认"_compressed"，设为None覆盖原文件）
    compress_all_stl_in_folder(target_faces=80000, output_suffix="_compressed")