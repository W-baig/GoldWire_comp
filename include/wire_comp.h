#pragma once

#include <string>
#include <vector>
#include <pybind11/pybind11.h>
#include "status.h"

namespace py = pybind11;

namespace WireComp {

class Evaluator {
public:

    Evaluator();
    ~Evaluator();

    py::list evaluate(const py::list& pts_list);

private:
    py::object wire_comp_net; // Python推理网络
    py::object cfg;          // Python配置文件
};

}