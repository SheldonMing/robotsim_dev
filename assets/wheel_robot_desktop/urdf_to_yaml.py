"""
URDF 转 YAML 工具

将 URDF 文件逆向转换为 gene_urdf.py 使用的 YAML 格式

Usage:
    python urdf_to_yaml.py robot_wheel.urdf output.yaml
    python urdf_to_yaml.py robot_wheel.urdf  # 默认输出 robot_wheel.yaml
"""

import xml.etree.ElementTree as ET
import yaml
import argparse
import os


def parse_xyz_string(xyz_str: str) -> list:
    """解析 xyz 字符串为列表"""
    return [float(x) for x in xyz_str.strip().split()]


def parse_rpy_string(rpy_str: str) -> list:
    """解析 rpy 字符串为列表"""
    return [float(x) for x in rpy_str.strip().split()]


def parse_link(link_element: ET.Element) -> dict:
    """解析 URDF link 元素"""
    link_data = {}
    
    # 解析 mesh
    visual = link_element.find('visual')
    if visual is not None:
        geometry = visual.find('geometry')
        if geometry is not None:
            mesh = geometry.find('mesh')
            if mesh is not None:
                link_data['mesh'] = mesh.get('filename', '')
    
    # 解析 inertial
    inertial = link_element.find('inertial')
    if inertial is not None:
        # mass
        mass_elem = inertial.find('mass')
        link_data['mass'] = float(mass_elem.get('value', 0)) if mass_elem is not None else 0.0
        
        # com (从 origin 获取)
        origin = inertial.find('origin')
        if origin is not None:
            xyz_str = origin.get('xyz', '0 0 0')
            link_data['com'] = parse_xyz_string(xyz_str)
        else:
            link_data['com'] = [0.0, 0.0, 0.0]
        
        # inertia
        inertia = inertial.find('inertia')
        if inertia is not None:
            link_data['inertia'] = [
                float(inertia.get('ixx', 0)),
                float(inertia.get('ixy', 0)),
                float(inertia.get('ixz', 0)),
                float(inertia.get('iyy', 0)),
                float(inertia.get('iyz', 0)),
                float(inertia.get('izz', 0)),
            ]
        else:
            link_data['inertia'] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    else:
        # 默认值
        link_data['mass'] = 0.0
        link_data['com'] = [0.0, 0.0, 0.0]
        link_data['inertia'] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    return link_data


def parse_joint(joint_element: ET.Element) -> dict:
    """解析 URDF joint 元素"""
    joint_data = {
        'type': joint_element.get('type', 'fixed'),
    }
    
    # parent
    parent = joint_element.find('parent')
    joint_data['parent'] = parent.get('link', '') if parent is not None else ''
    
    # child
    child = joint_element.find('child')
    joint_data['child'] = child.get('link', '') if child is not None else ''
    
    # origin
    origin = joint_element.find('origin')
    if origin is not None:
        joint_data['origin'] = {
            'xyz': parse_xyz_string(origin.get('xyz', '0 0 0')),
            'rpy': parse_rpy_string(origin.get('rpy', '0 0 0')),
        }
    else:
        joint_data['origin'] = {
            'xyz': [0.0, 0.0, 0.0],
            'rpy': [0.0, 0.0, 0.0],
        }
    
    # limit (仅 revolute/prismatic)
    if joint_data['type'] in ['revolute', 'prismatic']:
        limit = joint_element.find('limit')
        if limit is not None:
            joint_data['limit'] = [
                float(limit.get('lower', 0)),
                float(limit.get('upper', 0)),
            ]
    
    # axis (可选，记录非默认轴)
    axis = joint_element.find('axis')
    if axis is not None:
        axis_xyz = axis.get('xyz', '0 0 1')
        if axis_xyz != '0 0 1':
            joint_data['axis'] = parse_xyz_string(axis_xyz)
    
    return joint_data


def urdf_to_yaml(urdf_file: str, output_file: str = None) -> str:
    """
    将 URDF 文件转换为 YAML 格式
    
    Args:
        urdf_file: 输入的 URDF 文件路径
        output_file: 输出的 YAML 文件路径（可选）
    
    Returns:
        输出文件路径
    """
    # 解析 URDF
    tree = ET.parse(urdf_file)
    root = tree.getroot()
    
    robot_name = root.get('name', 'robot')
    
    # 构建输出数据
    data = {
        'robot_name': robot_name,
        'links': {},
        'joints': {},
    }
    
    # 解析所有 link
    for link in root.findall('link'):
        name = link.get('name')
        if name:
            data['links'][name] = parse_link(link)
    
    # 解析所有 joint
    for joint in root.findall('joint'):
        name = joint.get('name')
        if name:
            data['joints'][name] = parse_joint(joint)
    
    # 确定输出文件名
    if output_file is None:
        base = os.path.splitext(urdf_file)[0]
        output_file = base + '.yaml'
    
    # 自定义 YAML 格式化
    class CustomDumper(yaml.SafeDumper):
        pass
    
    # 让列表在一行内显示（对于短列表）
    def represent_list(dumper, data):
        if len(data) <= 6 and all(isinstance(x, (int, float)) for x in data):
            return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
        return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=False)
    
    CustomDumper.add_representer(list, represent_list)
    
    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, Dumper=CustomDumper, allow_unicode=True, 
                  default_flow_style=False, sort_keys=False, indent=2)
    
    print(f"✓ YAML 文件已生成: {output_file}")
    print(f"  - Links: {len(data['links'])}")
    print(f"  - Joints: {len(data['joints'])}")
    
    return output_file


def main():
    parser = argparse.ArgumentParser(description='URDF 转 YAML 工具')
    parser.add_argument('urdf_file', help='输入的 URDF 文件')
    parser.add_argument('output_file', nargs='?', default=None, help='输出的 YAML 文件（可选）')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.urdf_file):
        print(f"✗ 文件不存在: {args.urdf_file}")
        return 1
    
    urdf_to_yaml(args.urdf_file, args.output_file)
    return 0


if __name__ == '__main__':
    exit(main())

