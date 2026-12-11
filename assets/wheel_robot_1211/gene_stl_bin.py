#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
批量将目录内所有 STL 文件转换为二进制 STL。

功能：
1. 自动检查每个 STL 是否为 ASCII（MuJoCo 经常无法处理 ASCII STL）
2. 自动将原 STL 重命名为 xxx_old.stl
3. 自动输出二进制 STL，文件名保持原来的 xxx.stl
4. 保留原文件，避免误删，可回滚

依赖：
    pip install trimesh
"""

import trimesh
from pathlib import Path
import shutil


def is_ascii_stl(path: Path) -> bool:
    """简单判断 STL 是否是 ASCII"""
    with open(path, "rb") as f:
        header = f.read(100)
    return b"solid" in header.lower()  # 不是绝对判断，但够用


def convert_to_binary_stl(src: Path, dst: Path):
    """使用 trimesh 转换 STL 为二进制格式"""
    try:
        mesh = trimesh.load(src, force='mesh')
        mesh.export(dst, file_type='stl')
        return True
    except Exception as e:
        print(f"[失败] {src.name} 转换失败：{e}")
        return False


def batch_convert_stl(folder: str):
    folder_path = Path(folder)
    if not folder_path.exists():
        print("❌ 文件夹不存在:", folder)
        return

    stl_files = list(folder_path.glob("*.stl")) + list(folder_path.glob("*.STL"))

    if not stl_files:
        print("⚠️ 没找到任何 STL 文件:", folder)
        return

    print(f"=== 开始转换，共 {len(stl_files)} 个 STL 文件 ===")

    for stl in stl_files:
        print(f"\n处理: {stl.name}")

        # 检查是否 ASCII
        if not is_ascii_stl(stl):
            print("  → 已经是二进制格式，跳过")
            continue

        # 生成旧文件名
        old_stl = stl.with_suffix(".old.stl")

        # 如果 old 文件已存在，先清理
        if old_stl.exists():
            old_stl.unlink()

        # 重命名旧文件
        stl.rename(old_stl)
        print(f"  → 已重命名为: {old_stl.name}")

        # 输出新文件（同名）
        ok = convert_to_binary_stl(old_stl, stl)

        if ok:
            print(f"  ✔ 转换完成（二进制 STL）: {stl.name}")
        else:
            print("  ❌ 转换失败，恢复旧文件")
            shutil.move(str(old_stl), str(stl))

    print("\n=== 全部处理完成 ===")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        # 默认使用当前脚本所在目录
        folder = str(Path(__file__).parent)
        print(f"未指定目录，使用脚本所在目录: {folder}")
    else:
        folder = sys.argv[1]

    batch_convert_stl(folder)
