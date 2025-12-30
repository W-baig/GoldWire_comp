cmake_minimum_required(VERSION 3.12)
project(GoldWire_Comp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 添加OpenCV配置
find_package(OpenCV REQUIRED)

# 将pybind11放在项目的第三方目录下
add_subdirectory(third_party/pybind11)

include_directories(${Python3_INCLUDE_DIRS})

set(OpenCV_DIR "$ENV{HOME}/local/opencv4/lib/cmake/opencv4" CACHE PATH "Path to OpenCV")
find_package(OpenCV REQUIRED) # 添加OpenCV头文件

link_directories(${Python3_LIBRARY_DIRS})

include_directories(include)
file(GLOB SOURCES "src/*.cpp")

add_executable(CompRun ${SOURCES})
target_link_libraries(CompRun PRIVATE 
    pybind11::embed 
    ${Python3_LIBRARIES}
    ${OpenCV_LIBS}  # 添加OpenCV库
    stdc++fs
)
