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

def compress_all_stl_in_folder(folder_path=None, target_faces=80000, backup_suffix="_old"):
    """
    遍历文件夹内所有STL文件并进行压缩
    
    处理流程：
    1. 将原STL文件重命名为带后缀的备份文件（如 link_1.stl -> link_1_old.stl）
    2. 压缩原文件并保存为原文件名（link_1.stl）
    
    Args:
        folder_path: 文件夹路径，默认为当前脚本所在目录
        target_faces: 目标面数
        backup_suffix: 备份文件后缀，默认为"_old"
    """
    if folder_path is None:
        folder_path = Path(__file__).parent
    else:
        folder_path = Path(folder_path)
    
    # 查找所有STL文件（不区分大小写），排除已备份的文件
    all_stl_files = list(folder_path.glob("*.stl")) + list(folder_path.glob("*.STL"))
    # 排除已备份的文件（避免重复处理）
    stl_files = [f for f in all_stl_files if not f.stem.endswith(backup_suffix)]
    # 去重（Windows不区分大小写可能会重复）
    stl_files = list(set(stl_files))
    
    if not stl_files:
        print("当前文件夹内没有找到STL文件")
        return
    
    print(f"找到 {len(stl_files)} 个STL文件，开始压缩...")
    print(f"备份后缀: {backup_suffix}")
    
    success_count = 0
    fail_count = 0
    
    for stl_file in stl_files:
        print(f"\n正在处理: {stl_file.name}")
        
        # 生成备份文件名
        backup_path = stl_file.parent / f"{stl_file.stem}{backup_suffix}{stl_file.suffix}"
        
        # 检查备份文件是否已存在
        if backup_path.exists():
            print(f"  警告: 备份文件 {backup_path.name} 已存在，跳过备份步骤")
        else:
            # 备份原文件（重命名）
            try:
                stl_file.rename(backup_path)
                print(f"  已备份: {stl_file.name} -> {backup_path.name}")
            except Exception as e:
                print(f"  备份失败: {e}")
                fail_count += 1
                continue
        
        # 压缩备份文件并保存为原文件名
        if compress_stl_to_limit(str(backup_path), str(stl_file), target_faces):
            print(f"  压缩完成: {stl_file.name}")
            success_count += 1
        else:
            print(f"  压缩失败，尝试恢复原文件...")
            # 如果压缩失败，尝试恢复原文件
            try:
                if backup_path.exists():
                    backup_path.rename(stl_file)
                    print(f"  已恢复: {backup_path.name} -> {stl_file.name}")
            except Exception as e:
                print(f"  恢复失败: {e}")
            fail_count += 1
    
    print(f"\n压缩完成！成功: {success_count}, 失败: {fail_count}")

if __name__ == "__main__":
    # 遍历当前文件夹内的STL文件并压缩
    # 处理流程：
    # 1. 原文件重命名为 *_old.stl（备份）
    # 2. 压缩备份文件并保存为原文件名
    # 
    # 可以修改参数：
    # - target_faces: 目标面数（默认2000）
    # - backup_suffix: 备份文件后缀（默认"_old"）
    compress_all_stl_in_folder(target_faces=2000, backup_suffix="_old")