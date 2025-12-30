#include "conver.h"
#include "status.h"
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <iostream>

namespace WireComp {

Conver::Conver() {
    try {
        py::module sys = py::module::import("sys");
        sys.attr("path").cast<py::list>().append("../python");

        tools = py::module::import("core.converter").attr("Tools")();
        converter = py::module::import("core.converter").attr("Converter")();
    } catch (const std::exception& e) {
        std::cerr << "Error initializing Conver: " << e.what() << std::endl;
        throw;
    }
}

Conver::~Conver() {}

py::array Conver::MatToArray(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("Empty image");
    }

    // 确保数据连续
    cv::Mat continuous = image.isContinuous() ? image : image.clone();
    
    // 根据图像类型选择正确的数据类型
    switch(continuous.type()) {
        case CV_32FC3:
            return py::array_t<float>({continuous.rows, continuous.cols, continuous.channels()},
                                    {continuous.step[0], continuous.step[1], sizeof(float)},
                                    reinterpret_cast<float*>(continuous.data));
        case CV_32FC1:
            return py::array_t<float>({continuous.rows, continuous.cols},
                                    {continuous.step[0], continuous.step[1]},
                                    reinterpret_cast<float*>(continuous.data));
        case CV_8UC3:
            return py::array_t<uint8_t>({continuous.rows, continuous.cols, continuous.channels()},
                                      {continuous.step[0], continuous.step[1], sizeof(uint8_t)},
                                      continuous.data);
        case CV_8UC1:
            return py::array_t<uint8_t>({continuous.rows, continuous.cols},
                                      {continuous.step[0], continuous.step[1]},
                                      continuous.data);
        default:
            throw std::runtime_error("Unsupported image type: " + std::to_string(continuous.type()));
    }
}

py::list Conver::ProcessMat(const cv::Mat& tiff_image, const cv::Mat& mask) {
    try {
        // 打印图像信息以便调试
        // std::cout << "Tiff type: " << tiff_image.type() << ", channels: " << tiff_image.channels() << std::endl;
        // std::cout << "Mask type: " << mask.type() << ", channels: " << mask.channels() << std::endl;

        // 转换输入为Python数组
        py::array py_tiff = MatToArray(tiff_image);
        py::array py_mask = MatToArray(mask);

        // 调用Python处理方法
        py::list result = converter.attr("instance_mask_tiff_to_pcd")(py_tiff, py_mask);
        return result;

    } catch (const std::exception& e) {
        std::cerr << "Error in ProcessMat: " << e.what() << std::endl;
        throw;
    }
}

}