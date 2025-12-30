#include "wire_comp.h"
#include "status.h"
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <iostream>

namespace py = pybind11;
    
namespace WireComp {

Evaluator::Evaluator() { 
    try{
        py::module sys = py::module::import("sys");
        sys.attr("path").cast<py::list>().append("../python");  // 确保自定义模型文件可以被正确导入


        wire_comp_net = py::module::import("core.inference_snow").attr("WIRE_COMP")();
        
    } catch (const std::exception& e) {
        std::cerr << "Error initializing Evaluator: " << e.what() << std::endl;
        throw;
    }
}
 

Evaluator::~Evaluator() {}

py::list Evaluator::evaluate(const py::list& pts_list) {
    try{
        return wire_comp_net.attr("predict")(pts_list);  // 调用 Python 函数
    } catch (const py::error_already_set &e) {
        std::cerr << "Error in evaluate 1: " << e.what() << std::endl;
        throw;
    } catch (const std::exception &e) {
        std::cerr << "Error in evaluate 2: " << e.what() << std::endl;
        throw;
    }

}

}