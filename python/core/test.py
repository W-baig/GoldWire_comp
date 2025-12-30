import numpy as np
import cv2
import open3d as o3d
from converter import Converter, Tools


def test_with_real_data(tiff_path, mask_path):
    """使用真实数据测试"""
    # 读取数据
    tiff_image = cv2.imread(tiff_path, cv2.IMREAD_UNCHANGED)
    mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if tiff_image is None or mask_image is None:
        print("Error loading images")
        return
    
    print(f"Tiff shape: {tiff_image.shape}")
    print(f"Mask shape: {mask_image.shape}")
    print(f"Unique mask values: {np.unique(mask_image)}")
    
    # 处理数据
    converter = Converter()
    wire_points = converter.instance_mask_tiff_to_pcd(tiff_image, mask_image)
    
    print(f"Number of wires detected: {len(wire_points)}")
    
    # 可视化每个金线
    for i, wire in enumerate(wire_points):
        if not wire:
            continue
            
        print(f"Wire {i+1} has {len(wire)} points")
        
        # 创建点云
        pcd = o3d.geometry.PointCloud()
        points = np.array(wire)
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # 设置颜色
        colors = np.ones((len(points), 3)) * [i/len(wire_points), 1.0-i/len(wire_points), 0.3]
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # 保存点云
        o3d.io.write_point_cloud(f"real_wire_{i+1}.ply", pcd)
        
        # 可视化
        # o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":


    print("\nTesting with real data...")
    # 替换为你的实际文件路径
    test_with_real_data(
        tiff_path=r"/home/wanghao/GoldWire_Comp/data/pcl60.tiff",
        mask_path=r"/home/wanghao/GoldWire_Comp/data/baseView60-mask-final.bmp"
    ) 