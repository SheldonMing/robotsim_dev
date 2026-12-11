import yaml
import xml.etree.ElementTree as ET
from xml.dom import minidom
import pymeshlab
import os
import glob
import tempfile
import shutil

def get_face_count(mesh_path):
    """获取STL文件的面数"""
    try:
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(mesh_path)
        if ms.number_meshes() > 0:
            return ms.current_mesh().face_number()
        return 0
    except Exception as e:
        print(f'获取面数时发生错误 {mesh_path}: {e}')
        return 0

def compress_stl_to_limit(input_path, output_path, target_faces=300):
    """
    压缩STL文件到指定的面数
    
    参数:
        input_path: 输入STL文件路径
        output_path: 输出STL文件路径
        target_faces: 目标面数（默认300）
    """
    try:
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(input_path)
        
        # 获取当前面数
        current_faces = ms.current_mesh().face_number()
        
        if current_faces <= target_faces:
            print(f"  文件 {os.path.basename(input_path)} 面数 {current_faces} 已小于等于目标面数 {target_faces}，无需压缩")
            return False
        
        print(f"  压缩 {os.path.basename(input_path)}: {current_faces} 面 -> {target_faces} 面")
        
        ms.apply_filter('meshing_decimation_quadric_edge_collapse', 
                        targetfacenum=target_faces,
                        preservenormal=True, 
                        preserveboundary=False, 
                        boundaryweight=100)
        
        ms.save_current_mesh(output_path)
        
        # 验证压缩后的面数
        final_faces = ms.current_mesh().face_number()
        print(f"  压缩完成: {final_faces} 面")
        return True
    except Exception as e:
        print(f'压缩发生错误 {input_path}: {e}')
        return False

def compress_stl_files_in_folder(folder_path='.', min_faces_threshold=3000, target_faces=300):
    """
    遍历文件夹内的所有STL文件，压缩面数大于阈值的文件
    
    参数:
        folder_path: 要遍历的文件夹路径（默认当前文件夹）
        min_faces_threshold: 最小面数阈值，大于此值才压缩（默认3000）
        target_faces: 压缩后的目标面数（默认300）
    """
    # 获取所有STL文件
    stl_files = glob.glob(os.path.join(folder_path, '*.stl'))
    stl_files.extend(glob.glob(os.path.join(folder_path, '*.STL')))  # 支持大写扩展名
    
    if not stl_files:
        print(f"在文件夹 {folder_path} 中未找到STL文件")
        return
    
    print(f"找到 {len(stl_files)} 个STL文件")
    print("=" * 70)
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    for stl_file in stl_files:
        file_name = os.path.basename(stl_file)
        print(f"\n处理文件: {file_name}")
        
        # 获取当前面数
        face_count = get_face_count(stl_file)
        
        if face_count == 0:
            print(f"  无法读取面数，跳过")
            error_count += 1
            continue
        
        print(f"  当前面数: {face_count}")
        
        # 如果面数小于阈值，跳过
        if face_count < min_faces_threshold:
            print(f"  面数 {face_count} < 阈值 {min_faces_threshold}，跳过")
            skipped_count += 1
            continue
        
        # 创建临时文件（使用.stl扩展名，pymeshlab需要识别格式）
        base_name = os.path.splitext(stl_file)[0]
        temp_file = base_name + '_temp.stl'
        
        # 压缩到临时文件
        if compress_stl_to_limit(stl_file, temp_file, target_faces):
            try:
                # 备份原文件
                backup_file = stl_file + '.bak'
                if os.path.exists(backup_file):
                    os.remove(backup_file)
                shutil.copy2(stl_file, backup_file)
                
                # 替换原文件
                shutil.move(temp_file, stl_file)
                print(f"  ✓ 文件已替换（原文件已备份为 {os.path.basename(backup_file)}）")
                
                # 删除备份文件（可选，如果需要保留备份可以注释掉）
                # os.remove(backup_file)
                
                processed_count += 1
            except Exception as e:
                print(f"  ✗ 替换文件时出错: {e}")
                # 清理临时文件
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                error_count += 1
        else:
            # 如果压缩失败，清理临时文件
            print(f"  压缩失败，跳过此文件")
            if os.path.exists(temp_file):
                os.remove(temp_file)
            error_count += 1
    
    # 输出统计信息
    print("\n" + "=" * 70)
    print("处理完成统计:")
    print(f"  总文件数: {len(stl_files)}")
    print(f"  已压缩: {processed_count}")
    print(f"  已跳过: {skipped_count} (面数 < {min_faces_threshold})")
    print(f"  错误: {error_count}")
    print("=" * 70)

def parse_inertia(inertia_list):
    """
    解析惯性矩阵
    输入格式: [ixx, ixy, ixz, iyy, iyz, izz]
    返回字典
    """
    if len(inertia_list) != 6:
        raise ValueError(f"惯性矩阵必须包含6个元素，当前有{len(inertia_list)}个")
    
    return {
        'ixx': inertia_list[0],
        'ixy': inertia_list[1],
        'ixz': inertia_list[2],
        'iyy': inertia_list[3],
        'iyz': inertia_list[4],
        'izz': inertia_list[5]
    }

def parse_xyz(xyz_list):
    """解析xyz坐标，返回字符串格式"""
    if len(xyz_list) != 3:
        raise ValueError(f"xyz必须包含3个元素，当前有{len(xyz_list)}个")
    return f"{xyz_list[0]} {xyz_list[1]} {xyz_list[2]}"

def parse_rpy(rpy_list):
    """解析rpy角度，返回字符串格式"""
    if len(rpy_list) != 3:
        raise ValueError(f"rpy必须包含3个元素，当前有{len(rpy_list)}个")
    return f"{rpy_list[0]} {rpy_list[1]} {rpy_list[2]}"

def create_link_element(link_name, link_data):
    """创建URDF link元素"""
    link = ET.Element('link', name=link_name)
    
    # Visual元素
    visual = ET.SubElement(link, 'visual')
    visual_geometry = ET.SubElement(visual, 'geometry')
    visual_mesh = ET.SubElement(visual_geometry, 'mesh')
    visual_mesh.set('filename', link_data['mesh'])
    
    # Collision元素（使用相同的mesh）
    collision = ET.SubElement(link, 'collision')
    collision_geometry = ET.SubElement(collision, 'geometry')
    collision_mesh = ET.SubElement(collision_geometry, 'mesh')
    collision_mesh.set('filename', link_data['mesh'])
    
    # Inertial元素
    inertial = ET.SubElement(link, 'inertial')
    
    # Mass
    mass = ET.SubElement(inertial, 'mass')
    mass.set('value', str(link_data['mass']))
    
    # Origin (使用com作为origin)
    origin = ET.SubElement(inertial, 'origin')
    origin.set('xyz', parse_xyz(link_data['com']))
    origin.set('rpy', '0 0 0')  # 默认无旋转
    
    # Inertia
    inertia = ET.SubElement(inertial, 'inertia')
    inertia_dict = parse_inertia(link_data['inertia'])
    for key, value in inertia_dict.items():
        inertia.set(key, str(value))
    
    return link

def create_joint_element(joint_name, joint_data):
    """创建URDF joint元素"""
    joint = ET.Element('joint', name=joint_name)
    joint.set('type', joint_data['type'])
    
    # Parent
    parent = ET.SubElement(joint, 'parent')
    parent.set('link', joint_data['parent'])
    
    # Child
    child = ET.SubElement(joint, 'child')
    child.set('link', joint_data['child'])
    
    # Origin
    origin = ET.SubElement(joint, 'origin')
    origin_data = joint_data['origin']
    origin.set('xyz', parse_xyz(origin_data['xyz']))
    origin.set('rpy', parse_rpy(origin_data['rpy']))
    
    # Axis (对于revolute和prismatic关节)
    if joint_data['type'] in ['revolute', 'prismatic', 'continuous']:
        axis = ET.SubElement(joint, 'axis')
        axis.set('xyz', '0 0 1')  # 默认z轴
    
    # Limit (对于revolute和prismatic关节)
    if joint_data['type'] in ['revolute', 'prismatic']:
        limit = ET.SubElement(joint, 'limit')
        limit_data = joint_data['limit']
        if isinstance(limit_data, list) and len(limit_data) == 2:
            limit.set('lower', str(limit_data[0]))
            limit.set('upper', str(limit_data[1]))
            
            # 对于revolute类型，添加默认的effort和velocity
            if joint_data['type'] in ['revolute', 'prismatic']:
                limit.set('effort', '0')  # 默认effort值
                limit.set('velocity', '7.853981633974483')  # 默认velocity值
        else:
            raise ValueError(f"limit必须包含2个元素 [lower, upper]")
    
    return joint

def generate_urdf(input_file='text.xml', output_file='robot.urdf', robot_name='robot'):
    """
    从YAML格式的输入文件生成URDF文件
    
    参数:
        input_file: 输入的YAML文件路径
        output_file: 输出的URDF文件路径
        robot_name: 机器人名称
    """
    # 读取YAML文件
    with open(input_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    # 创建URDF根元素
    robot = ET.Element('robot', name=robot_name)
    
    # 添加links
    if 'links' in data:
        for link_name, link_data in data['links'].items():
            link = create_link_element(link_name, link_data)
            robot.append(link)
    
    # 添加joints
    if 'joints' in data:
        for joint_name, joint_data in data['joints'].items():
            joint = create_joint_element(joint_name, joint_data)
            robot.append(joint)
    
    # 转换为XML字符串并美化
    xml_string = ET.tostring(robot, encoding='unicode')
    dom = minidom.parseString(xml_string)
    pretty_xml = dom.toprettyxml(indent='  ')
    
    # 移除XML声明中的换行（可选）
    lines = pretty_xml.split('\n')
    if lines[0].startswith('<?xml'):
        lines[0] = lines[0] + '\n'
    
    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(pretty_xml)
    
    print(f"URDF文件已生成: {output_file}")
    return output_file

if __name__ == "__main__":
    # 首先压缩当前文件夹内的STL文件
    print("=" * 70)
    print("步骤1: 压缩STL文件")
    print("=" * 70)
    compress_stl_files_in_folder(folder_path='.', min_faces_threshold=800, target_faces=800)
    
    # 生成URDF文件
    print("\n" + "=" * 70)
    print("步骤2: 生成URDF文件")
    print("=" * 70)
    generate_urdf('2.xml', 'robot_wheel.urdf', 'robot_wheel')#文件输入位置
    
    # 打印生成的URDF内容（可选）
    print("\n生成的URDF内容预览:")
    print("=" * 70)
    with open('robot_wheel.urdf', 'r', encoding='utf-8') as f:
        print(f.read())

