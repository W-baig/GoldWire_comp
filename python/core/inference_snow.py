import sys  
sys.path.append('..')

import os
import json
import numpy as np
import torch
import argparse
from tqdm import tqdm
from utils import helpers, yaml_reader, builder, transforms, processor


class WIRE_COMP():

    def get_args_from_command_line(self):
        parser = argparse.ArgumentParser(description="The argument parser of SnowflakeNet")
        parser.add_argument(
            "--config",
            type=str,
            default="../python/wire_emd.yaml",
            help="Configuration File",
        )
        args = parser.parse_args()
        return args


    crop_ratio = {"easy": 1 / 4, "median": 1 / 2, "hard": 3 / 4}

    def get_transforms(self, config):
        return transforms.Compose([{
                            'callback': 'Normalize',
                            'objects': ['partial_cloud']
                        },
                        {
                            'callback': 'UpSamplePoints',
                            'parameters': {
                            'n_points': config.dataset.n_points
                            },
                            'objects': ['partial_cloud']
                        },
                        # {
                        #     'callback': 'RandomClipPoints',
                        #     'parameters': { },
                        #     'objects': ['partial_cloud']
                        # },
                        {
                            'callback': 'ToTensor',
                            'objects': ['partial_cloud']
                        }])    
    
    def inference(self, 
        config,
        pts_list,
        model=None,
    ):

        if model is None:
            model = builder.make_model(config)
            if torch.cuda.is_available():
                model = torch.nn.DataParallel(model).cuda()

            if not os.path.exists(config.test.model_path):
                raise Exception(
                    "checkpoints does not exists: {}".format(config.test.model_path)
                )

            print("Recovering from %s ..." % (config.test.model_path), end="")
            checkpoint = torch.load(config.test.model_path)
            model.load_state_dict(checkpoint["model"])
            print("recovered!")

        model.eval()

        partial_set = []
        pcd_set = []
        generate_set = []

        n_samples = len(pts_list)

        transforms = self.get_transforms(config)

        for model_idx, wire in enumerate(pts_list):
            with torch.no_grad():

                if transforms is not None:
                    partial, centroid, furthest_distance = transforms(wire)                   

                centroid = torch.from_numpy(np.array(centroid)).float().cuda()
                furthest_distance = torch.from_numpy(np.array(furthest_distance)).float().cuda()

                partial = helpers.var_or_cuda(partial)
                
                # --- 断裂检测开始 ---
                projector = processor.Projector(partial, img_size=256, pad_world=0.2)
                detector = processor.FractureDetector(min_points_for_detection=30, verbose=False)
                fractured, reason, _ = detector.check_fracture(projector.uv)
                print(f"[Python] Sample {model_idx}: Fracture check -> fractured: {fractured}, reason: {reason}")
                # --- 断裂检测结束 ---

                partial = torch.unsqueeze(partial, dim=0)
                b, n, _ = partial.shape

                if not fractured:
                    # 不断裂 -> 跳过模型推理
                    print(f"[Python] Sample {model_idx}: Continuous, skipping model inference.")
                    pcd = partial.clone() # 补全结果就是输入
                    generate = torch.empty((0, 3), device=partial.device) # 生成的点云为空
                else:
                    # 断裂 -> 执行模型推理
                    print(f"[Python] Sample {model_idx}: Fractured, running model inference...")
                    pcds_pred = model(partial.contiguous())
                    pcd = pcds_pred[-1]

                # transform to original scale
                partial_unnormalized = partial * furthest_distance + centroid
                pcd_unnormalized = pcd * furthest_distance + centroid

                # 如果推理了，就用后处理器过滤出新生成的点
                if fractured:
                    post_proc = processor.PostProcess(projector)
                    _, generate, _ = post_proc.filter(partial=partial_unnormalized.squeeze(0), pcd=pcd_unnormalized.squeeze(0))

                # back to cpu
                partial_np = partial_unnormalized.squeeze().cpu().numpy()
                generate_np = generate.cpu().numpy()

                # 兼容旧的输出格式，将输入和生成点合并
                if generate_np.size > 0:
                    combined = np.vstack((partial_np, generate_np))
                else:
                    combined = partial_np

                if not partial_set: # 使用 len() 判断列表是否为空
                    partial_set = [partial_np]
                    generate_set = [generate_np]
                    combined_set = [combined]
                else:
                    partial_set.append(partial_np)
                    generate_set.append(generate_np)
                    combined_set.append(combined)

        print("completed")

        # 将列表中的所有numpy数组堆叠成一个大的数组
        output = [np.vstack(generate_set), np.vstack(combined_set), np.vstack(partial_set)]

        return output


    def predict(self, pts_list):
        wire_comp = WIRE_COMP()
        args = wire_comp.get_args_from_command_line()

        config = yaml_reader.read_yaml(args.config)

        torch.backends.cudnn.benchmark = True
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in config.test.gpu)

        print("initiating completion")
        
        return wire_comp.inference(config, pts_list)  