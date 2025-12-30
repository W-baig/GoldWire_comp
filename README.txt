#可执行文件/build
#测试数据存放/data
#头文件/include
#输出/output，在python/inference.py中实现输出
#python代码存放在/python
#C++代码存放在/src
#pybind11在第三方库/third_party
#模型参数存放/weight
#requirement.txt需要安装的包

---------------------------------------------------------------
2025.01.16 v1.1
改动输出形式
    原为保存至本地output文件夹，现已注释
    改为return并仅将最终结果res_list[0]存入PointCloud Class
    res_list = [final_res, partial_set, generate_set, pcd3_set]
---------------------------------------------------------------

---------------------------------------------------------------
2025.01.16 v1.2
    添加在cpp class中保存本地，保存名为其对应的tiff文件名
    修复inference代码，能够正确返回final_res点云
---------------------------------------------------------------

---------------------------------------------------------------
2025.02.21 v2.1
    更改推理模型，达到更好效果，更快速度，约42ms/line
    相当于将python文件夹重写，cpp接口不变，在命名上小幅改动
    参数配置文件改动
---------------------------------------------------------------

---------------------------------------------------------------
2025.06.05 v2.2
    增加后处理，确保只在缺失部分生成点云，推理速度不变
    模型现在能够应对数据噪声
    保留partial中所有点，补上缺失部分的点
---------------------------------------------------------------

---------------------------------------------------------------
2025.10.14 v2.3
    增加判断模块，点云在进入网络前，首先需判断确实存在缺失
---------------------------------------------------------------

## 配置文件
#设置在python/wire_emd.yaml
test:
  model_path: /home/wanghao/Projects/SnowflakeNet-main/exp/checkpoints/2025-02-20T13:32:55.964358/ckpt-best.pth //模型参数路径
  output_folder: /home/wanghao/Projects/SnowflakeNet-main/exp/output //输出路径



# 创建环境
conda create -n snow python=3.8
conda activate snow
pip3 install -r requirements.txt

#如果Windows需要VS2019
#编码需要调整，VS中warning有详细说明
#torch版本过高可能导致pointnet2_ops_lib和Chamfer3D编译失败,使用下面的版本
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117

#编译算子
cd python/pointnet2_ops_lib
python setup.py install

#生成可执行文件
cd build
清空build
//cmake .. -DCMAKE_PREFIX_PATH=/home/wanghao/local/opencv4
cmake ..
make
./CompRun

#output inf
partial      原输入
generate     模型输出结果


