import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

class PostProcess(nn.Module):
    def __init__(self, img_size: int = 256, pad_world: float = 0.05, main_margin: float = 0.0):
        super().__init__()
        self.img_size = img_size
        self.pad_world = pad_world
        self.main_margin = main_margin



    def compute_axes(self, partial: torch.Tensor):
        centroid = partial.mean(dim=0, keepdim=True)
        cov = ((partial - centroid).T @ (partial - centroid))
        eigvals, eigvecs = torch.linalg.eigh(cov)
        main_axis = eigvecs[:, 2]
        second_axis = eigvecs[:, 1]
        return main_axis, second_axis, centroid

    def project(self, pts: torch.Tensor, main_axis: torch.Tensor,
                second_axis: torch.Tensor, centroid: torch.Tensor):
        R = torch.stack([main_axis, second_axis], dim=1)  # (3,2)
        uv = (pts - centroid) @ R                         # (N,2)
        return uv

    def make_mask_img(self, uv: torch.Tensor, device: torch.device):
        u, v = uv[:,0], uv[:,1]
        umin, umax = u.min(), u.max()
        vmin, vmax = v.min(), v.max()
        urange, vrange = umax-umin, vmax-vmin
        scale = (self.img_size-1) / max(urange, vrange, 1e-12)
        centers = (self.img_size-1)/2
        us = ((u - (umin+urange/2)) * scale + centers).round().long().clamp(0, self.img_size-1)
        vs = ((v - (vmin+vrange/2)) * scale + centers).round().long().clamp(0, self.img_size-1)
        pad_pix = int(math.ceil(self.pad_world * scale))
        H=W=self.img_size
        offsets = torch.arange(-pad_pix, pad_pix+1, device=device)
        ys = vs.unsqueeze(1) + offsets.unsqueeze(0)
        xs = us.unsqueeze(1).expand_as(ys)
        valid = (ys>=0)&(ys<H)
        ys, xs = ys[valid], xs[valid]
        flat = torch.zeros(H*W, device=device, dtype=torch.uint8)
        idx = ys*W + xs
        flat.index_fill_(0, idx, 1)
        return flat.view(H,W)

    def mask_filter(self, uv_full, uv_part, pcd, mask_img):
        u_p, v_p = uv_part[:,0], uv_part[:,1]
        umin_p, umax_p = u_p.min(), u_p.max()
        vmin_p, vmax_p = v_p.min(), v_p.max()
        urange, vrange = umax_p-umin_p, vmax_p-vmin_p
        scale = (self.img_size-1) / max(urange, vrange, 1e-12)
        centers = (self.img_size-1)/2
        u_f, v_f = uv_full[:,0], uv_full[:,1]
        us = ((u_f - (umin_p+urange/2)) * scale + centers).round().long().clamp(0, self.img_size-1)
        vs = ((v_f - (vmin_p+vrange/2)) * scale + centers).round().long().clamp(0, self.img_size-1)
        sel = mask_img[vs, us].bool()
        keep_pts = pcd[~sel]
        drop_pts = pcd[sel]
        return keep_pts, drop_pts

    def bbox_filter(self, uv_full, umin, umax, pcd):
        u_f = uv_full[:,0]
        sel = (u_f >= umin) & (u_f <= umax)
        keep_pts = pcd[sel]
        drop_pts = pcd[~sel]
        return keep_pts, drop_pts

    def forward(self, partial: torch.Tensor, pcd: torch.Tensor, use_continuous: bool = True):
        device = partial.device
        main_axis, second_axis, centroid = self.compute_axes(partial)
        uv_part = self.project(partial, main_axis, second_axis, centroid)
        uv_full = self.project(pcd, main_axis, second_axis, centroid)

        u_part = uv_part[:,0]
        umin, umax = u_part.min() - self.main_margin, u_part.max() + self.main_margin

        mask_img = self.make_mask_img(uv_part, device)
        keep_pts, drop_pts_mask = self.mask_filter(uv_full, uv_part, pcd, mask_img)
        uv_keep = self.project(keep_pts, main_axis, second_axis, centroid)
        final_keep, drop_pts_bbox = self.bbox_filter(uv_keep, umin, umax, keep_pts)

        drop_pts = torch.cat([drop_pts_mask, drop_pts_bbox], dim=0)

        return mask_img, final_keep, drop_pts

    def save_mask(self, mask, path: str, **kwargs):
        arr = mask.cpu().numpy() if torch.is_tensor(mask) else mask
        plt.figure(figsize=(4,4))
        plt.imshow(arr, **kwargs)
        plt.axis('off'); plt.tight_layout(pad=0)
        plt.savefig(path, bbox_inches='tight', pad_inches=0)
        plt.close()


if __name__ == "__main__":
    partial_path = "/home/wanghao/Projects/SnowflakeNet-wire/exp/output/partial/0_0_-182.998_-191.618_wire_0.xyz"
    pcd_path =     "/home/wanghao/Projects/SnowflakeNet-wire/exp/output/pcd/0_0_-182.998_-191.618_wire_0.xyz"

    partial = torch.tensor(np.loadtxt(partial_path), dtype=torch.float32).cuda()
    pcd = torch.tensor(np.loadtxt(pcd_path), dtype=torch.float32).cuda()

    post_processor = PostProcess().cuda()
    mask, filtered, _ = post_processor(partial, pcd)
    
    post_processor.save_mask(mask, "/home/wanghao/demo/mask.png", cmap='gray', origin='lower')
    print("Mask Saved")
    print("Filtered Point Cloud Shape:", filtered.shape)

    filtered = filtered.cpu().numpy()
    partial = partial.cpu().numpy()
    partial_color = np.tile(np.array([[255, 0, 0]]), (partial.shape[0], 1))    # 红色
    filtered_color = np.tile(np.array([[0, 255, 0]]), (filtered.shape[0], 1))  # 绿色

    points = np.vstack([partial, filtered])
    colors = np.vstack([partial_color, filtered_color]) / 255.0  # open3d 要求 [0,1]

    pcd_combined = o3d.geometry.PointCloud()
    pcd_combined.points = o3d.utility.Vector3dVector(points)
    pcd_combined.colors = o3d.utility.Vector3dVector(colors)

    # 保存到原位置
    save_path = "/home/wanghao/demo/combined.ply"
    o3d.io.write_point_cloud(save_path, pcd_combined)
    print(f"Combined point cloud saved to: {save_path}")
