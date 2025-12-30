#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <pybind11/pybind11.h>
#include "status.h"
#include <pybind11/numpy.h>
namespace py = pybind11;

namespace WireComp {

class Conver {
public:
    Conver();
    ~Conver();

    // 新的接口，接收cv::Mat类型的输入
    py::list ProcessMat(const cv::Mat& tiff_image, const cv::Mat& mask);

private:
    py::object tools;     // Python Tools类实例
    py::object converter; // Python Converter类实例
    
    // 辅助方法：将cv::Mat转换为py::array
    py::array MatToArray(const cv::Mat& image);
};

}