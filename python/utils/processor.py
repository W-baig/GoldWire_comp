# line_pipeline.py
import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

# -----------------------
# Projector: 主轴计算 + 投影 + mask
# -----------------------
class Projector:
    """
    将线型点云投影到主轴-次轴平面并生成掩码。
    """
    def __init__(self, pts: torch.Tensor, img_size: int = 256, pad_world: float = 0.2):
        assert isinstance(pts, torch.Tensor), "pts must be a torch.Tensor"
        self.device = pts.device
        self.pts = pts
        self.img_size = int(img_size)
        self.pad_world = float(pad_world)

        # 计算主/次轴与质心
        self.main_axis, self.second_axis, self.centroid = self.compute_axes(pts)
        # 生成投影坐标
        self.uv = self.project(pts, self.main_axis, self.second_axis, self.centroid)

    def compute_axes(self, pts: torch.Tensor):
        centroid = pts.mean(dim=0, keepdim=True)
        cov = ((pts - centroid).T @ (pts - centroid))
        eigvals, eigvecs = torch.linalg.eigh(cov)
        main_axis = eigvecs[:, 2]
        second_axis = eigvecs[:, 1]
        return main_axis, second_axis, centroid

    def project(self, pts: torch.Tensor, main_axis, second_axis, centroid):
        R = torch.stack([main_axis, second_axis], dim=1)
        return (pts - centroid) @ R

    def make_mask(self, uv=None):
        if uv is None:
            uv = self.uv
        u, v = uv[:,0], uv[:,1]
        umin, umax = u.min(), u.max()
        vmin, vmax = v.min(), v.max()
        urange, vrange = umax - umin, vmax - vmin
        scale = (self.img_size-1)/max(urange, vrange, 1e-12)
        center = (self.img_size-1)/2
        us = ((u-(umin+urange/2))*scale + center).round().long().clamp(0, self.img_size-1)
        vs = ((v-(vmin+vrange/2))*scale + center).round().long().clamp(0, self.img_size-1)

        pad_pix = int(math.ceil(self.pad_world*scale))
        H=W=self.img_size
        offsets = torch.arange(-pad_pix, pad_pix+1, device=uv.device)
        ys = vs.unsqueeze(1) + offsets.unsqueeze(0)
        xs = us.unsqueeze(1).expand_as(ys)
        valid = (ys>=0) & (ys<H)
        ys, xs = ys[valid], xs[valid]
        flat = torch.zeros(H*W, device=uv.device, dtype=torch.uint8)
        idx = ys*W + xs
        flat.index_fill_(0, idx, 1)
        return flat.view(H,W)

    def save_mask_png(self, mask: torch.Tensor, path: str, cmap='gray', origin='lower'):
        arr = mask.cpu().numpy()
        plt.figure(figsize=(4,4))
        plt.imshow(arr, cmap=cmap, origin=origin)
        plt.axis('off'); plt.tight_layout(pad=0)
        plt.savefig(path, bbox_inches='tight', pad_inches=0)
        plt.close()

    def world_to_pixel(self, uv_coords):
        # 复用 make_mask 中的变换逻辑
        u, v = self.uv[:,0], self.uv[:,1] # 使用原始点云的uv范围来定义变换
        umin, umax = u.min(), u.max()
        vmin, vmax = v.min(), v.max()
        urange, vrange = umax - umin, vmax - vmin
        scale = (self.img_size-1)/max(urange, vrange, 1e-12)
        center = (self.img_size-1)/2

        u_target, v_target = uv_coords[:,0], uv_coords[:,1]
        us = ((u_target - (umin + urange/2))*scale + center).round().long().clamp(0, self.img_size-1)
        vs = ((v_target - (vmin + vrange/2))*scale + center).round().long().clamp(0, self.img_size-1)
        return us, vs


# -----------------------
# PostProcess: mask + bbox 过滤
# -----------------------
class PostProcess:
    """
    基于投影掩码与主轴范围过滤点云
    """
    def __init__(self, projector: Projector, main_margin: float = 0.0):
        self.proj = projector
        self.main_margin = main_margin

    def mask_filter(self, uv_full, uv_part, pcd, mask_img):
        u_p, v_p = uv_part[:,0], uv_part[:,1]
        umin_p, umax_p = u_p.min(), u_p.max()
        vmin_p, vmax_p = v_p.min(), v_p.max()
        urange, vrange = umax_p - umin_p, vmax_p - vmin_p
        scale = (self.proj.img_size-1)/max(urange, vrange, 1e-12)
        center = (self.proj.img_size-1)/2

        u_f, v_f = uv_full[:,0], uv_full[:,1]
        us = ((u_f - (umin_p + urange/2))*scale + center).round().long().clamp(0, self.proj.img_size-1)
        vs = ((v_f - (vmin_p + vrange/2))*scale + center).round().long().clamp(0, self.proj.img_size-1)

        sel = mask_img[vs, us].bool()
        keep_pts = pcd[~sel]
        drop_pts = pcd[sel]
        return keep_pts, drop_pts

    def bbox_filter(self, uv_full, umin, umax, pcd):
        u_f = uv_full[:,0]
        sel = (u_f>=umin) & (u_f<=umax)
        keep_pts = pcd[sel]
        drop_pts = pcd[~sel]
        return keep_pts, drop_pts

    def filter(self, partial: torch.Tensor, pcd: torch.Tensor):
        main_axis, second_axis, centroid = self.proj.main_axis, self.proj.second_axis, self.proj.centroid
        uv_part = self.proj.project(partial, main_axis, second_axis, centroid)
        uv_full = self.proj.project(pcd, main_axis, second_axis, centroid)

        u_part = uv_part[:,0]
        umin, umax = u_part.min()-self.main_margin, u_part.max()+self.main_margin

        mask_img = self.proj.make_mask(uv_part)
        keep_pts, drop_pts_mask = self.mask_filter(uv_full, uv_part, pcd, mask_img)
        uv_keep = self.proj.project(keep_pts, main_axis, second_axis, centroid)
        final_keep, drop_pts_bbox = self.bbox_filter(uv_keep, umin, umax, keep_pts)

        drop_cat = torch.cat([drop_pts_mask, drop_pts_bbox], dim=0) if drop_pts_mask.numel()>0 else drop_pts_bbox
        return mask_img, final_keep, drop_cat


# -----------------------
# FractureDetector: gap
# -----------------------
class FractureDetector:
    """
    断裂检测模块。
    仅使用Gap检测: 将点云沿主轴划分为128个区间, 检查每个区间是否有点。
    """
    def __init__(self, min_points_for_detection=30, verbose=True):
        self.num_segments = 128
        self.min_points_for_detection = min_points_for_detection
        self.verbose = verbose

    def _log(self, *args):
        if self.verbose:
            print(*args)

    def _get_segment_indices(self, u: torch.Tensor):
        """将 u 坐标映射到 128 个分段索引"""
        umin, umax = u.min(), u.max()
        # 防止 umin 和 umax 相等
        u_normalized = (u - umin) / (umax - umin + 1e-9)
        # 将索引限制在 [0, 127]
        segment_indices = (u_normalized * (self.num_segments - 1)).long().clamp(0, self.num_segments - 1)
        return segment_indices

    def check_fracture(self, uv: torch.Tensor):
        N = len(uv)
        # 初始化 visited 数组
        visited = np.zeros(self.num_segments, dtype=bool)

        if N < self.min_points_for_detection:
            return True, 'too_few_points', visited

        u = uv[:, 0]
        segment_indices = self._get_segment_indices(u)

        # --- Gap 检测 ---
        self._log("[GAP] Checking for empty segments...")
        # 标记有点的区间为 True
        unique_segments = torch.unique(segment_indices)
        visited[unique_segments.cpu().numpy()] = True

        if not np.all(visited):
            self._log(f"→ Fracture detected by gap. Empty segments found.")
            # 返回 gap 检测后的 visited 数组用于可视化
            return True, 'gap', visited
        else:
            self._log("[GAP] All segments have points. Considered continuous.")
            return False, 'continuous', visited

    def visualize(self, uv: np.ndarray, visited: np.ndarray, path: str):
        """
        可视化128个分段的访问状态，并与点云的二维投影进行对比。
        上面是投影图，下面是visited条形图。
        """
        assert len(visited) == self.num_segments, "Visited array must have length 128"
        
        # 创建一个包含两个子图的画布
        # height_ratios让点云图更高，条形图更扁
        fig, (ax1, ax2) = plt.subplots(
            2, 1, 
            figsize=(10, 5), 
            gridspec_kw={'height_ratios': [3, 1]}
        )
        
        # --- 上图: 绘制点云的二维投影 ---
        u, v = uv[:, 0], uv[:, 1]
        ax1.scatter(u, v, s=1, c='black')
        ax1.set_title("Projected Point Cloud (UV)")
        ax1.set_aspect('equal', adjustable='box') # 保持点云长宽比
        ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False) # 隐藏x轴刻度
        ax1.set_ylabel("v-coordinate")

        # --- 下图: 绘制 visited 状态条 ---
        display_map = np.repeat(visited[np.newaxis, :], 10, axis=0)
        
        # 使用 extent 参数将条形图的x轴与点云图的u轴对齐
        umin, umax = u.min(), u.max()
        ax2.imshow(
            display_map, 
            cmap='RdYlGn', 
            aspect='auto', 
            interpolation='none',
            extent=[umin, umax, 0, 1] # 关键：将图像的x轴范围映射到[umin, umax]
        )
        ax2.set_title("Segment Connectivity (Green=OK, Red=Fail)")
        ax2.set_yticks([]) # 隐藏y轴刻度
        ax2.set_xlabel("Position along Main Axis (u-coordinate)")

        # 调整布局并保存
        plt.tight_layout(pad=1.0)
        plt.savefig(path, bbox_inches='tight')
        plt.close()


# -----------------------
# Utilities: ply保存
# -----------------------
def save_combined_ply(partial_np, filtered_np, save_path):
    partial_color = np.tile(np.array([[1.0,0.0,0.0]]), (partial_np.shape[0],1))
    filtered_color = np.tile(np.array([[0.0,1.0,0.0]]), (filtered_np.shape[0],1))
    points = np.vstack([partial_np, filtered_np])
    colors = np.vstack([partial_color, filtered_color])
    pcd_combined = o3d.geometry.PointCloud()
    pcd_combined.points = o3d.utility.Vector3dVector(points)
    pcd_combined.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(save_path, pcd_combined)


# -----------------------
# Main
# -----------------------
if __name__=="__main__":
    # 配置
    partial_path = "/home/wanghao/Projects/SnowflakeNet-wire/data/wire_denoise/test_noise/partial/0_0_-182.998_-191.618_wire_32.xyz"
    pcd_path = "/home/wanghao/Projects/SnowflakeNet-wire/exp/output/pcd/x_0_y_0_px_-257.997986_py_-191.617996_labeled_000004.xyz"
    out_dir = "/home/wanghao/demo"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda")

    # 读取
    partial_np = np.loadtxt(partial_path)
    pcd_np = np.loadtxt(pcd_path)
    partial = torch.tensor(partial_np, dtype=torch.float32, device=device)
    pcd = torch.tensor(pcd_np, dtype=torch.float32, device=device)

    # 1) Projector
    projector = Projector(partial, img_size=256, pad_world=0.2)
    mask = projector.make_mask()
    projector.save_mask_png(mask, os.path.join(out_dir,"projection_mask.png"))
    print("Saved projection mask ->", os.path.join(out_dir,"projection_mask.png"))

    # 2) FractureDetector
    detector = FractureDetector(min_points_for_detection=30)
    fractured, reason, visited = detector.check_fracture(projector.uv)
    print(f"Fracture check -> fractured: {fractured}, reason: {reason}")
    uv_np = projector.uv.cpu().numpy()
    detector.visualize(uv_np, visited, os.path.join(out_dir,"visited_visualization.png"))
    print("Saved visited visualization ->", os.path.join(out_dir,"visited_visualization.png"))

    # 3) PostProcess
    if fractured:
        post = PostProcess(projector, main_margin=0.0)
        mask_img, filtered_pts, drop_pts = post.filter(partial, pcd)
        projector.save_mask_png(mask_img, os.path.join(out_dir,"mask_after.png"))
        print("Saved mask_after ->", os.path.join(out_dir,"mask_after.png"))

        filtered_np = filtered_pts.cpu().numpy()
        save_combined_ply(partial_np, filtered_np, os.path.join(out_dir,"combined.ply"))
        print("Saved combined ply ->", os.path.join(out_dir,"combined.ply"))
    else:
        print("No fracture detected. Skipping postprocessing.")
