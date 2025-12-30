import open3d as o3d
import cv2
import numpy as np
# import cupy as cp
from pathlib import Path
import random

# 金线切割类 , 把完整的金线点云切成一条一条的
class GoldWireCutter():
    color_map = {
        "black": [0.0, 0.0, 0.0],
        "white": [255.0, 255.0, 255.0],
        "red": [255.0, 0.0, 0.0],
        "green": [0.0, 255.0, 0.0],
        "blue": [0.0, 0.0, 255.0],
        "others": [255.0, 0.0, 0.0] # 暂时为红
    }
    def __init__(self , pcd:o3d.geometry.PointCloud ):
        self.origin_pcd = pcd
        self.points = np.asarray(pcd.points)
        self.color_all_points()
        self.distance = self.calculate_distance()
        self.start_point = self.get_random_point_index()

    # color all the points
    def color_all_points(self , color_str: str = "black"):
        self.origin_pcd.colors = o3d.utility.Vector3dVector(np.tile(self.get_color(color_str) , (len(self.points) , 1)))


    # print points
    def print_points(self):
        print(self.points)

    # calculate all the points' distance to coordinate origin
    def calculate_distance(self):
        distance = np.linalg.norm(self.points , axis = 1)
        # print(distance)
        return distance

    # select center point , return index
    def get_center_point_index(self):
        index = np.argmin(self.distance)
        print(index)
        return index

    # random pick a point
    def get_random_point_index(self):
        index = random.randint(0 , len(self.points))
        return index

    # color a single point black
    def color_point(self , index ,color_str: str = "red"):
        if 0 <= index < len(self.origin_pcd.colors):
            self.origin_pcd.colors[index] = self.get_color(color_str)
        else:
            print(f"Index {index} is out of range for colors array with length {len(self.origin_pcd.colors)}")

    # get color from color map
    def get_color(self , color_str:str):
        if color_str in self.color_map:
            return self.color_map[color_str]
        else:
            print("color not found , set to red")
            return self.color_map["others"]


    # convert a point scale to 4
    def convert_point_scale(self , index , scale = 4):
        self.points[index] = self.points[index] * scale

    # show pcd
    def show_pcd(self):
        Tools.show_pcd(self.origin_pcd)




# 点云去噪类
class Denoiser():
    def __init__(self):
        pass
    # 方向判断
    def direction_filter(self , pcd , nb_points = 16 , radius = 0.05):
        # 点和点之间只有往x增加pixel_scale或往y增加，所以是有方向性的
        # 线段有长和宽，每一个宽面的z值应该是差不多的，如果z值差距很大
        # 首先需要设计一个方向判断，判断往这个方向走是宽还是高 ， 可以考虑x和y向走，看
        # 如果往一个方向，如x，走到第二个点，他的z值和第三个点z值差不多，然后继续走，第四个点的z值和第三个点的z值差不多，那么这个方向就是一个平线
        # 如果这个点和第二个点z值差距很大，那么这个点就是一个噪点，往反方向走，如-x，查找此方向的点，如果与前面接近点的z值差距很大，那么这个点也是噪点
        pass
    # 统计值滤波
    def statistical_outlier_removal(self , pcd, nb_neighbors=8, std_ratio=1.0):
        '''
        统计值滤波
        :param pcd:
        :param nb_neighbors: 表示每个点周围的点数
        :param std_ratio: 表示标准差的倍数，越大越严格
        :return:
        '''

        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        inlier_cloud = pcd.select_by_index(ind)
        return inlier_cloud

    # 半径滤波
    def radius_outlier_removal(self , pcd , nb_points = 16 , radius = 0.05):
        '''
        半径滤波
        :param pcd: 点云
        :param nb_points: 邻居点数
        :param radius: 半径
        :return: 滤波后的点云
        '''
        pcd = pcd.radius_outlier_removal(nb_points , radius)
        return pcd

    # 以前写的DBSCAN , eps越大，剩下的点越多
    def cluster(self, pcd, eps=0.015, min_points=8 , times = 3): # eps=0.04001, min_points=8 # 对2-4-8数据很好eps=0.02 # 2-4-6 0.008 # 2-4-8 0.009
        if times == 0:
            # 抛出异常
            raise ValueError("times == 0")
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
            labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))

        # If no clusters are found, return an empty point cloud and centroid
        if len(labels) == 0 or np.all(labels == -1):
            # return np.array([]), np.array([0, 0, 0])
            return self.cluster(pcd, eps=eps + 0.001, min_points=min_points , times = times-1)

        pcd_points = np.asarray(pcd.points)

        # Calculate the size of each cluster
        max_label = labels.max()
        cluster_sizes = np.array([np.sum(labels == i) for i in range(max_label + 1)])

        # If no clusters are found, return an empty point cloud and centroid
        if len(cluster_sizes) == 0:
            # return np.array([]), np.array([0, 0, 0])
            return self.cluster(pcd, eps=eps + 0.001, min_points=min_points , times = times -1)

        # Find the index of the largest cluster
        max_cluster_idx = np.argmax(cluster_sizes)

        # Find all points in the largest cluster
        max_cluster_points = pcd_points[labels == max_cluster_idx]

        # Calculate the centroid of the largest cluster
        centroid = np.mean(max_cluster_points, axis=0)

        # form pcd
        result_pcd = o3d.geometry.PointCloud()
        result_pcd.points = o3d.utility.Vector3dVector(max_cluster_points)

        return result_pcd

        # DBSCAN取最大簇
    def dbscan(self, pcd, eps=0.04001, min_points=8): # 0.0039 # 0.04001对2-4-8数据很好
        '''
        DBSCAN取最大簇
        :param pcd: 点云
        :param eps: 邻域半径
        :param min_points: 最小点数
        :return: 滤波后的点云
        '''
        # 修改不同的eps数量级，查看不同情况下簇的数量
        # for i in range(10000):
        #     eps = eps + 0.00001 # 逐渐减小eps
        #     labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        #     # 查看有多少簇
        #     if 1 < len(set(labels)) <5:
        #         print("簇的数量:", len(set(labels)) , "eps:", eps)
        #
        # return

        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=True))
        # 查看有多少簇
        print("簇的数量:", len(set(labels)))

        #
        max_label = labels.max()

        # 选择最大簇
        max_cluster = pcd.select_by_index(np.where(labels == max_label)[0])

        # 计算并返回最大簇的形态特征
        morphology = self.calculate_morphology(max_cluster)
        print("形态特征:", morphology)

        return max_cluster

    def calculate_morphology(self, pcd):
        '''
        计算点云的基本形态特征
        :param pcd: 点云
        :return: 包含形态特征的字典
        '''
        # 1. 计算点云包围盒
        oriented_bbox = pcd.get_oriented_bounding_box()
        extents = oriented_bbox.extent  # 获取长、宽、高

        # 2. 计算长宽比
        aspect_ratio = extents[0] / extents[1] if extents[1] != 0 else np.inf

        # 3. 计算凸包体积和表面积
        convex_hull, _ = pcd.compute_convex_hull()
        hull_surface_area = convex_hull.get_surface_area()

        # 4. 检查凸包是否为闭合网格
        hull_volume = np.nan
        if convex_hull.is_watertight():
            hull_volume = convex_hull.get_volume()
        else:
            print("Warning: The mesh is not watertight, and the volume cannot be computed.")

        # 5. 计算点云密度（每单位体积的点数）
        point_density = len(pcd.points) / hull_volume if hull_volume != 0 and not np.isnan(hull_volume) else np.inf

        # 6. 返回形态特征字典
        morphology_features = {
            "BoundingBox Extents": extents,
            "Aspect Ratio": aspect_ratio,
            "Convex Hull Volume": hull_volume,
            "Convex Hull Surface Area": hull_surface_area,
            "Point Density": point_density
        }

        return morphology_features

class Tools():
    @staticmethod
    def show_ply(ply_path):
        pcd = Tools.load_ply(ply_path)
        Tools.show_pcd(pcd)

    @staticmethod
    def load_ply(ply_path):
        pcd = o3d.io.read_point_cloud(ply_path)
        return pcd

    @staticmethod
    def save_ply(pcd , save_path = "new.ply"):
        o3d.io.write_point_cloud(save_path, pcd)

    @staticmethod
    def show_pcd(pcd):
        o3d.visualization.draw_geometries([pcd])

    @staticmethod
    def read_tiff(tiff_path):
        depth_image = cv2.imread(tiff_path, cv2.IMREAD_UNCHANGED)
        if depth_image is None:
            raise ValueError(f"Unable to load depth image from {tiff_path}")
        return depth_image

    @staticmethod
    def get_image_shape(image):
        if image is None:
            raise ValueError("empty image")
        return image.shape

    @staticmethod
    def get_image_shape_from_path(image_path)->tuple:
        '''

        :param image_path:
        :return: 返回图像的shape，(高，宽)
        '''
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Unable to load image from {image_path}")
        return image.shape

    @staticmethod
    # 由tiff路径生成同目录下同名folder
    def get_folder_name_from_tiff(tiff_path):
        root_dir = tiff_path.split(".")[0]
        Path(root_dir).mkdir(parents=True, exist_ok=True)
        return root_dir

    @staticmethod
    # 由tiff路径获得文件名
    def get_file_name_from_tiff(tiff_path):
        file_name = tiff_path.split("\\")[-1].split(".")[0]
        return file_name

    @staticmethod
    # 由folder路径和文件名，index生成保存点云的路径
    def get_ply_path(folder_path , file_name , index):
        ply_path = folder_path + "\\" + file_name + "_" + str(index) + ".ply"
        return ply_path

    @staticmethod
    # 从txt文件中读取yolo-segmentation标注格式的polygon
    def parse_yolo_polygon_from_txt(txt_path) -> (list, list):
        '''
        解析yolo-segmentation标注格式的txt，返回类别列表和多边形列表
        一次解析txt文件中的所有多边形，返回的是一个列表
        :param txt_path: 对应的txt file应为
        category1 x1 y1 x2 y2 ... xn yn
        category_n x1 y1 x2 y2 ... xn yn
        # 注意不能有空行 ， 且x和y坐标为归一化坐标
        :return:
        categories: 类别列表 , 例如[0,1,...]
        polygons: 多边形列表 , 例如[[[x1,y1],[x2,y2]], [[x1,y1],[x2,y2],[x3,y3]], ...]
        '''
        categories = []
        polygons = []
        try:
            with open(txt_path, 'r', encoding='utf-8') as file:
                for line in file:
                    if not line.strip():  # 检查是否为空行
                        continue
                    parts = line.strip().split()
                    category = int(parts[0])
                    points = np.array(parts[1:], dtype=float).reshape(-1, 2)
                    categories.append(category)
                    polygons.append(points.tolist())  # 将每个多边形的点添加到二维数组中
        except UnicodeDecodeError as e:
            print(f"Error reading {txt_path}: {e}")
        return categories, polygons

    @staticmethod
    def polygon2mask(polygon , mask_shape):
        '''
        将归一化坐标的多边形转换为mask,每次只处理一个多边形 ， 返回的是一条金线的mask图像
        :param polygon: 归一化坐标的多边形 , 已经是单条了 ， 例如[[[x1,y1],[x2,y2],[x3,y3] , ...]]
        :param mask_shape: 目标图像的shape ， 例如(1024,1024)
        :return: bitmap mask ， 0为背景，255为前景 ， 返回一个mask_shape的np.array
        '''
        mask_shape = (mask_shape[0] , mask_shape[1]) # 保证形状顺序正确
        mask = np.zeros(mask_shape , dtype=np.uint8)
        print(mask.shape)
        # cv2.imshow("mask" , mask)
        # cv2.waitKey(0)
        polygon = np.array(polygon) * np.array((mask_shape[1], mask_shape[0])) # 转换的时候，需要乘以图像的宽高，但是前面的image_shape是为了符合np的shape（高，宽）,所以需要调换一下
        polygon = polygon.astype(np.int32)
        # print(polygon)
        cv2.fillPoly(mask, [polygon], 255)  # 注意，本来只需要写1，但是为了显示效果，这里写成255，后续处理mask时以255为判别
        return mask

    @staticmethod
    # 根据bitmap和depth_image画出此部分图像
    def draw_mask_on_depth_image(mask , depth_image):
        '''
        根据mask和depth_image画出此部分图像
        :param mask: 二值化的mask，0为背景，255为前景
        :param depth_image: 深度图像
        :return: 画出mask的深度图像
        '''
        mask = mask / 255 # 此处mask本为0和255，需要转换为0和1
        depth_image = depth_image[:,:,2] # 只取第三个通道
        depth_image = depth_image * mask
        # normalize
        depth_image = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
        return depth_image

    @staticmethod
    # 在深度图像上画出多边形边界
    def draw_polygon_on_image(polygon, image:np.array):
        '''
        在深度图像上画出多边形
        :param polygon: 多边形边界
        :param image: 深度图像
        :return: 画出多边形的深度图像
        '''
        image_shape = Tools.get_image_shape(image)
        absolute_polygon = np.array(polygon) * np.array((image_shape[1], image_shape[0]))
        absolute_polygon = absolute_polygon.astype(np.int32)
        result_image = cv2.polylines(image, [np.array(absolute_polygon).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        return result_image

    @classmethod
    def load_folder(cls, folder_name, suffix):
        '''
        加载文件夹中的所有文件
        :param folder_name: 文件夹路径
        :param suffix: 文件后缀
        :return: 文件路径列表
        '''
        folder_path = Path(folder_name)
        file_paths = list(folder_path.glob(f"*{suffix}"))
        return file_paths


class Converter():
    def __init__(self):
        self.pixel_scale = 0.0038 # 像素
        self.bias_scale = 1 # 为了得到一个好看的点云，需要对x和y坐标进行缩放，这里设置为100
        pass



    # from mask and tiff to pcd
    def mask_tiff_to_pcd(self ,  depth_image:np.array , save_ply = False ,
                         mask = None ,ply_path = "new.ply" )->o3d.geometry.PointCloud:
        if depth_image is None:
            raise ValueError("empty depth image")

        points = []

        if len(depth_image.shape) == 3:
            points = self.mask_tiff_to_pcd_3chan(depth_image = depth_image , mask = mask)
        elif len(depth_image.shape) == 2:
            points = self.mask_tiff_to_pcd_1chan(depth_image = depth_image , mask = mask)

        pcd = o3d.geometry.PointCloud()
        try:
            pcd.points = o3d.utility.Vector3dVector(np.array(points))
        except Exception as e:
            print(e)
            print(points)
            return pcd

        # if save_ply:
        #     o3d.io.write_point_cloud(ply_path, pcd)
        return pcd

    # show ply from path
    # def show_ply(self , ply_path):
    #     pcd = o3d.io.read_point_cloud(ply_path)
    #     o3d.visualization.draw_geometries([pcd])


    # # convert tiff_depth to pcd
    # def tiff_to_pcd(self , tiff_image ,save_ply = False)->o3d.geometry.PointCloud:
    #     # 判断tiff是单通道还是三通道
    #     depth_image = cv2.imread(tiff_image, cv2.IMREAD_UNCHANGED)
    #
    #     if depth_image is None:
    #         raise ValueError(f"Unable to load depth image from {tiff_image}")
    #
    #     points = []
    #
    #     if len(depth_image.shape) == 3:
    #         points = self.tiff_to_pcd_3chan(depth_image)
    #     elif len(depth_image.shape) == 2: # (1152,1536)的len为2，三通道为(1152,1536 , 3),因为单通道没有最后一个维度，所以只能len判断
    #         points = self.tiff_to_pcd_1chan(depth_image)
    #
    #     pcd = o3d.geometry.PointCloud()
    #     pcd.points = o3d.utility.Vector3dVector(np.array(points))
    #
    #     if save_ply:
    #         o3d.io.write_point_cloud("new.ply", pcd)
    #     return pcd


    # 三通道的mask和tiff，每个pixel有三个值，为这个点的x，y，z坐标 ,不需要pixel_scale,只需要把这三个点append到points里面 , 只有mask非0的点才会被append
    def mask_tiff_to_pcd_3chan(self, depth_image, mask=None)->np.array:
        '''

        :param mask: 二值化的mask，0为背景，255为前景 , 若为None，则转换所有点
        :param depth_image: 三通道的tiff，每个pixel有三个值，为这个点的x，y，z坐标
        :return:
        '''
        points = []
        # print(mask.shape)
        # print(depth_image.shape)
        for v in range(depth_image.shape[0]): # 高
            for u in range(depth_image.shape[1]): # 宽
                # print(mask[v,u])
                if (mask is not None) and (mask[v,u] == 0): # 如果未传入mask，则所有点都会被append
                    continue
                x = depth_image[v, u, 0]
                y = depth_image[v, u, 1]
                z = depth_image[v, u, 2]
                if z<-10:
                    continue
                points.append([x, y, z])

        return points

    # 单通道的mask和tiff，每个pixel只有一个值，为这个点的z坐标，需要把x和y乘以pixel_scale计算出来 , 只有mask非0的点才会被append
    def mask_tiff_to_pcd_1chan(self, depth_image, mask=None)->np.array:
        '''
        TODO:mask和depth_image的宽高在三通道是反的，单通道没有测试过,如果后续报错可以查看这方面的问题
        :param mask: 二值化的mask，0为背景，255为前景 , 若为None，则转换所有点
        :param depth_image: 单通道的tiff，每个pixel只有一个值，为这个点的z坐标
        :return:
        '''
        points = []
        for v in range(depth_image.shape[0]):
            for u in range(depth_image.shape[1]):
                if (mask is not None) and (mask[v,u] == 0): # 如果未传入mask，则所有点都会被append
                    continue
                z = depth_image[v, u]
                if z<-10:
                    continue
                x = (u - depth_image.shape[1] / 2) * self.pixel_scale / self.bias_scale
                y = (v - depth_image.shape[0] / 2) * self.pixel_scale / self.bias_scale
                points.append([x, y, z])
        return points

    def instance_mask_tiff_to_pcd(self, depth_image: np.ndarray, mask: np.ndarray) -> list:
        """
        将实例分割mask和深度图转换为点云列表
        Args:
            depth_image: 单通道或三通道深度图
            mask: 单通道实例分割mask，背景为0，每个实例有不同的编号
        Returns:
            list: 三层嵌套列表 [金线列表[点列表[x,y,z]]]
        """
        if depth_image is None or mask is None:
            raise ValueError("empty input")

        # 获取所有实例编号，并移除背景(0)
        instance_ids = np.unique(mask)
        instance_ids = instance_ids[instance_ids != 0]

        # 判断深度图是单通道还是三通道
        is_3_channel = len(depth_image.shape) == 3

        all_wires = []
        for instance_id in instance_ids:
            wire_points = []
            # 获取当前实例的所有像素坐标
            # np.where 返回一个元组，包含行索引数组和列索引数组
            v_coords, u_coords = np.where(mask == instance_id)

            # 遍历属于当前实例的每一个像素
            for v, u in zip(v_coords, u_coords):
                if is_3_channel:
                    # 三通道情况：直接读取 x, y, z
                    x = float(depth_image[v, u, 0])
                    y = float(depth_image[v, u, 1])
                    z = float(depth_image[v, u, 2])
                else:
                    # 单通道情况：z 是像素值，x, y 需要计算
                    z = float(depth_image[v, u])
                    # 注意：这里的计算逻辑与 mask_tiff_to_pcd_1chan 保持一致
                    x = (u - depth_image.shape[1] / 2) * self.pixel_scale / self.bias_scale
                    y = (v - depth_image.shape[0] / 2) * self.pixel_scale / self.bias_scale
                
                if z > -10:  # 保持原有的过滤条件
                    wire_points.append([x, y, z])
            
            if wire_points:  # 只添加非空的金线
                all_wires.append(wire_points)
        
        return all_wires

# 由tiff和txt生成点云ply，保存在同目录下的同名文件夹中
def tiff_txt_to_ply(tiff_path , txt_path):
    converter = Converter()
    root_dir = Tools.get_folder_name_from_tiff(tiff_path)
    file_name = Tools.get_file_name_from_tiff(tiff_path)
    _, polygons = Tools.parse_yolo_polygon_from_txt(txt_path)
    tiff_image = Tools.read_tiff(tiff_path)
    image_shape = Tools.get_image_shape_from_path(tiff_path)
    for index , polygon in enumerate(polygons):
        # show_image = Tools.draw_polygon_on_depth_image(polygon, tiff_image, image_shape)
        # cv2.imshow("show_image", show_image)
        # cv2.waitKey(0)
        mask = Tools.polygon2mask(polygon, image_shape)
        # show_image = Tools.draw_mask_on_depth_image(mask, tiff_image)
        # cv2.imshow("show_image", show_image)
        # cv2.waitKey(0)

        pcd = converter.mask_tiff_to_pcd(tiff_image, save_ply=False, mask=mask)
        # Tools.show_pcd(pcd)
        # return
        ply_path = Tools.get_ply_path(root_dir , file_name , index)
        Tools.save_ply(pcd , ply_path)
    return

# 读取ply，做去噪处理
def read_ply_denoise(ply_path , show = True):
    try:
        denoiser = Denoiser()
        pcd = Tools.load_ply(ply_path)
        if show:
            Tools.show_pcd(pcd)
        pcd = denoiser.statistical_outlier_removal(pcd)
        # Tools.show_pcd(pcd)
        pcd = denoiser.cluster(pcd)
        if show:
            Tools.show_pcd(pcd)
        save_path = ply_path.split(".")[0] + "_denoise.ply"
        Tools.save_ply(pcd , save_path)
    except Exception as e:
        print(f"meet{e} in file {ply_path}")
    return pcd

# 批量处理文件夹下的所有ply文件
def batch_read_ply_denoise(ply_folder_path):
    for ply_path in Path(ply_folder_path).rglob("*.ply"):
        if "denoise" in str(ply_path):
            continue
        ply_path = str(ply_path)
        pcd = read_ply_denoise(ply_path)
        Tools.show_pcd(pcd)
        break

# if __name__ == '__main__':
#     # test_image_path = r'G:\Gold_Wire\Gold_wire\GoldWire\data\liu\depthimage.tiff'
#     # test_image = Tools.read_tiff(test_image_path)
#     # print(test_image.shape) # 为(高，宽),单通道的tiff的shape
#     # exit()
#     # converter = Converter()
#     # for i in range(5,9):
#     #     tiff_path = rf'G:\Gold_Wire\Gold_wire\GoldWire\data\2_4\labels\train\4\super_{i}_0_pointCloud.tiff'
#     #     txt_path = rf'G:\Gold_Wire\Gold_wire\GoldWire\data\2_4\labels\train\4\super_{i}_0_depth.txt'
#     #     # ply_path = r'G:\Gold_Wire\Gold_wire\GoldWire\data\2_4\super_8_0_pointCloud\super_8_0_pointCloud_0.ply'
#     #     tiff_txt_to_ply(tiff_path , txt_path)
#     ply_path = r'G:\Gold_Wire\Gold_wire\GoldWire\data\2024-11-7-5-perspective\images\fusion\FusionPointCloud0.ply'
#     ply_folder_path = r'G:\Gold_Wire\Gold_wire\GoldWire\data\2_4\labels\train\4\super_7_0_pointCloud'
#     # pcd = Tools.load_ply(ply_path)
#     # denoiser = Denoiser()
#     # pcd = denoiser.statistical_outlier_removal(pcd)
#     # Tools.show_pcd(pcd)
#     # ply_folder_path = r'G:\Gold_Wire\Gold_wire\GoldWire\data\2_4\labels\train\4\super_6_0_pointCloud'
#     for ply_path in Path(ply_folder_path).rglob("*.ply"):
#         if "denoise" in str(ply_path):
#             continue
#         ply_path = str(ply_path)
#         # pcd = Tools.load_ply(ply_path)
#         # Tools.show_pcd(pcd)
#         pcd = read_ply_denoise(ply_path , show = False)
        # Tools.show_pcd(pcd)
        # break


    # pcd = read_ply_denoise(ply_path)

    # Tools.show_pcd(pcd)
    # 转换
    # tiff_txt_to_ply(tiff_path , txt_path)

    # 把保存的ply文件显示出来
    # root_dir = Tools.get_folder_name_from_tiff(tiff_path)
    # # 遍历文件夹下的所有ply文件
    # for ply_path in Path(root_dir).rglob("*.ply"):
    #     # 转为str
    #     ply_path = str(ply_path)
    #     Tools.show_ply(ply_path)

    # root_dir = tiff_path.split(".")[0]
    # # make same name folder
    # Path(root_dir).mkdir(parents=True, exist_ok=True)
    # # get file name
    # file_name = tiff_path.split("\\")[-1].split(".")[0]
    #
    # _, polygons = Tools.parse_yolo_polygon_from_txt(txt_path)
    # tiff_image = Tools.read_tiff(tiff_path)
    # # tiff_image = tiff_image[:, :, 2]  # 只取第三个通道
    # image_shape = (tiff_image.shape[0], tiff_image.shape[1])
    # for polygon in polygons:
    #     # print(len(polygon))
    #     # 直接画出轮廓
    #     # print(polygon)
    #     # absolute_polygon = np.array(polygon) * np.array((image_shape[1], image_shape[0]))
    #     # absolute_polygon = absolute_polygon.astype(np.int32)
    #     # test_image = cv2.polylines(tiff_image, [np.array(absolute_polygon).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
    #     # cv2.imshow("test_image", test_image)
    #     # cv2.waitKey(0)
    #     mask = Tools.polygon2mask(polygon, image_shape)
    #     # mask_depth_image = Tools.draw_mask_on_depth_image(mask, tiff_image)
    #     # cv2.imshow("mask_depth_image", mask_depth_image)
    #     # cv2.waitKey(0)
    #     # cv2.imshow("mask", mask)
    #     # cv2.waitKey(0)
    #     pcd = converter.mask_tiff_to_pcd(tiff_image, save_ply=False, mask=mask)
    #     Tools.show_pcd(pcd)


    # converter.show_ply("new.ply")
    # txt_path = r"G:\Gold_Wire\Gold_wire\GoldWire\data\super_31_0_depth.txt"
    # _ , polygon = Tools.parse_yolo_polygon_from_txt(txt_path)
    # image_path = r"G:\Gold_Wire\Gold_wire\GoldWire\data\super_31_0_depth.bmp"
    # image_shape = Tools.get_image_shape(image_path)
    # mask = Tools.polygon2mask(polygon , image_shape)
    # cv2.imshow("mask" , mask)
    # cv2.waitKey(0)

    # print(polygon.shape)