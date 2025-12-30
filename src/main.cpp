// main.cpp
#include "wire_comp.h"
#include "conver.h"
#include "status.h"
#include "PointClass.h"
#include "PointCloud.h"

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <opencv2/opencv.hpp>

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

namespace py = pybind11;
namespace fs = std::filesystem;

j3dcore::PointCloud<j3dcore::PointXYZ> ConvertPyListToPointCloud(const py::list& py_points);
py::list ConvertPointCloudToPyList(const j3dcore::PointCloud<j3dcore::PointXYZ>& cloud);

int main(int argc, char** argv)
{
    py::scoped_interpreter guard{ true, argc, argv };
    std::cout << "Pybind11 interpreter initialized successfully!" << std::endl;

    // 路径定义
    // ---配置路径---
    const std::string data_root_str = "/home/wanghao/GoldWire_Comp_v2.3/data/images";
    const std::string output_root_str = "/home/wanghao/GoldWire_Comp_v2.3/output";
    const std::string img_subdir_name = "tiff";
    const std::string label_subdir_name = "labels_class3";
    const std::string cloud_types[] = { "Added", "Final", "Origin"};

    WireComp::Conver converter;
    WireComp::Evaluator evaluator;
    j3dcore::PointCloud_ saver;

    // 遍历所有类别文件夹
    for (const auto& class_entry : fs::directory_iterator(data_root_str)) {
        if (!class_entry.is_directory()) continue;
        if (class_entry.path().filename().string() != "class3") {
            continue;
        }

        const auto& class_dir = class_entry.path();
        const auto tiff_dir = class_dir / img_subdir_name;
        const auto labels_dir = class_dir / label_subdir_name;

        std::cout << "正在处理类别: " << class_dir.filename().string() << "\n";
        
        int wire_save_counter = 0; // 新增：为每个 class 重置的 wire 保存计数器

        for (const auto& tiff_entry : fs::directory_iterator(tiff_dir)) {
            if (!tiff_entry.is_regular_file()) continue;

            try {
                const auto& tiff_path = tiff_entry.path();
                const std::string tiff_basename = tiff_path.stem().string();
                const auto mask_dir = labels_dir / tiff_basename;

                cv::Mat tiff_image = cv::imread(tiff_path.string(), cv::IMREAD_UNCHANGED);
                if (tiff_image.empty()) {
                    std::cerr << "  ! 读取TIFF失败，跳过: " << tiff_path.filename().string() << "\n";
                    continue;
                }
                std::cout << "processing " << tiff_path << "\n";
                py::list wires; // 用于收集当前TIFF下的所有金线

                for (const auto& mask_entry : fs::directory_iterator(mask_dir)) {
                    if (!mask_entry.is_regular_file()) continue;

                    const auto& mask_path = mask_entry.path();
                    cv::Mat mask_image = cv::imread(mask_path.string(), cv::IMREAD_GRAYSCALE);
                    if (mask_image.empty()) continue;

                    py::list wire = converter.ProcessMat(tiff_image, mask_image);
                    for (auto single_wire : wire) {
                        wires.append(single_wire);
                        std::cout << "append " << mask_path << "\n";
                    }
                }

                if (py::len(wires) == 0) {
                    std::cout << "  > " << tiff_basename << " 未找到有效金线，跳过评估。\n";
                    continue;
                }

                std::cout << "  > 图像 " << tiff_basename << " 共找到 " << py::len(wires) << " 根金线，开始评估...\n";

                // // ---在评估前，遍历并保存 wires 列表中的每一根金线 ---
                // auto save_dir = fs::path("/home/wanghao/GoldWire_Comp_v2.3/data/wire_cloud") / class_dir.filename();
                // fs::create_directories(save_dir);

                // for (const auto& single_wire_handle : wires) {
                //     py::list single_wire_py = py::cast<py::list>(single_wire_handle);

                //     if (py::len(single_wire_py) > 0) {
                //         j3dcore::PointCloud<j3dcore::PointXYZ> wire_cloud = ConvertPyListToPointCloud(single_wire_py);
                        
                //         std::string save_filename = "wire_" + std::to_string(wire_save_counter) + ".xyz";
                //         auto save_path = save_dir / save_filename;

                //         saver.SaveXYZ(save_path.string(), wire_cloud);
                //         wire_save_counter++; // 计数器递增
                //     }
                // }
                // std::cout << "  > 已保存 " << py::len(wires) << " 根原始金线到 " << save_dir.string() << "\n";

                // 统一评估 
                py::list evaluation_results = evaluator.evaluate(wires);

                // 保存结果
                for (size_t i = 0; i < py::len(evaluation_results); ++i) {
                    py::list completed_wire_points = py::cast<py::list>(evaluation_results[i]);
                    j3dcore::PointCloud<j3dcore::PointXYZ> c_res = ConvertPyListToPointCloud(completed_wire_points);

                    auto output_dir = fs::path(output_root_str) / class_dir.filename() / tiff_basename;
                    fs::create_directories(output_dir);

                    // 安全检查，防止 evaluation_results 数量和 cloud_types 数量不匹配
                    if (i < (sizeof(cloud_types) / sizeof(cloud_types[0]))) {
                        std::string cloud_type = cloud_types[i];
                        auto out_path = output_dir / (tiff_basename + "_" + cloud_type + ".xyz");
                        saver.SaveXYZ(out_path.string(), c_res);
                        std::cout << "    > 已保存: " << out_path.filename().string() << "\n";
                    }
                }

            }
            catch (const std::exception& e) {
                std::cerr << "  ! 处理 " << tiff_entry.path().filename().string() << " 时发生错误: " << e.what() << "\n";
            }
        }
    }

    std::cout << "批处理完成。\n";
    return 0;
}
//    std::cout << "[DIAGNOSTIC] C++ is trying to load image from: " << tiff_path << " and " << mask_path << std::endl;
//    cv::Mat tiff_image = cv::imread(tiff_path, cv::IMREAD_UNCHANGED);
//    cv::Mat mask_image = cv::imread(mask_path, cv::IMREAD_GRAYSCALE);
//
//    if (tiff_image.empty() || mask_image.empty())
//    {
//        std::cerr << "Failed to load images" << std::endl;
//        return -1;
//    }
//    // 存储点云的列表
//    // 创建处理器实例
//    py::module_ sys = py::module_::import("sys");
//    WireComp::Conver converter;
//
//    // 处理图像
//    py::list wire_points = converter.ProcessMat(tiff_image, mask_image);
//    // 得到点云
//    try {
//        std::cout << "=== Diagnostic: wire_points ===" << std::endl;
//        py::print("type(wire_points):", py::repr(wire_points));
//        if (py::isinstance<py::array>(wire_points)) {
//            py::array arr = py::cast<py::array>(wire_points);
//            std::cout << "wire_points is numpy array with shape: ";
//            py::print(arr.attr("shape"));
//        }
//        else {
//            std::cout << "wire_points is not a sequence or numpy array; repr: ";
//            py::print(py::repr(wire_points));
//        }
//    }
//    catch (const std::exception& e) {
//        std::cerr << "Exception during wire_points diagnostics: " << e.what() << std::endl;
//    }
//    
//    // 补全网络实例
//    WireComp::Evaluator wire_comp_net;
//
//    // 得到结果点云
//    py::list res_list = wire_comp_net.evaluate(wire_points);
//
//
//    py::object py_res = res_list[0];
//    py::object py_partial = res_list[2];
//
//    py::print("res shape:", py_res.attr("shape"));
//
//    j3dcore::PointCloud<j3dcore::PointXYZ> c_res = ConvertPyListToPointCloud(py::cast<py::list>(py_res));
//    j3dcore::PointCloud<j3dcore::PointXYZ> c_partial = ConvertPyListToPointCloud(py::cast<py::list>(py_partial));
//
//    std::cout << "The size of generate is: " << c_res.Size() << std::endl;
//    std::cout << "The size of partial is: " << c_partial.Size() << std::endl;
//    
//
//    //// 保存点云
//    //获取文件名
//    size_t last_slash_pos = tiff_path.find_last_of("/\\");
//    std::string filename = tiff_path.substr(last_slash_pos + 1);
//    //去掉后缀
//    filename = filename.substr(0, filename.find_last_of('.'));
//
//    //保存
//    j3dcore::PointCloud_ pointCloudSaver;
//    int result = pointCloudSaver.SaveXYZ(save_path, c_res);
//    //验证
//    if (result == 0) {
//        std::cout << "点云数据已成功保存到文件: " << save_path << std::endl;
//    } else {
//        std::cout << "保存点云数据时出错" << std::endl;
//    }
//
//    return 0;
//}

j3dcore::PointCloud<j3dcore::PointXYZ> ConvertPyListToPointCloud(const py::list& py_points)
{
    j3dcore::PointCloud<j3dcore::PointXYZ> cloud;
    for (auto py_point : py_points)
    {
        py::list py_point_data = py::cast<py::list>(py_point);
        float x = py::cast<float>(py_point_data[0]);
        float y = py::cast<float>(py_point_data[1]);
        float z = py::cast<float>(py_point_data[2]);
        cloud.AddPoint(j3dcore::PointXYZ(x, y, z));
    }
    return cloud;
}

py::list ConvertPointCloudToPyList(const j3dcore::PointCloud<j3dcore::PointXYZ>& cloud)
{
    py::list py_points;
    for (size_t i = 0; i < cloud.Size(); ++i)
    {
        const j3dcore::PointXYZ& pt = cloud.points[i];
        py_points.append(py::make_tuple(pt.x, pt.y, pt.z));
    }
    return py_points;
}