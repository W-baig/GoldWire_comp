#pragma once
#include <vector>
#include <string>
#include <thrust/complex.h>
//#include"coreapplication3d.h"
//#include"errorhandler3d.h"
namespace j3dcore {

    //template<typename T>
    //struct JRSPoint
    //{
    //    T x, y, z;

    //    JRSPoint():x(0),y(0),z(0){}
    //    JRSPoint(T x,T y,T z):x(x_),y(y_),z(z_){}

    //};
    
    //定义分辨率
    struct Resolution {
        float x, y;

        //用构造函数初始化成员变量
        Resolution() :x(0), y(0) {}
        //用析构函数释放内存资源
        ~Resolution() {}

        Resolution(float x_, float y_) { x = x_; y = y_; }

        bool Empty() const {
            if (x == 0 && y == 0)
                return true;
            else
                return false;
        }
    };

    // 定义点云数据结构模板
    template<typename PointT>
    struct PointCloud {
        std::vector<PointT> points;
        Resolution relu;
        int col;//有序点云用
        int row;//有序点云用

        //用构造函数初始化成员变量
        PointCloud() :points({}), relu(), col(0), row(0) {}
        //用析构函数释放内存资源
        ~PointCloud(){}

        // 添加点到点云
        void AddPoint(const PointT& point) {
            points.push_back(point);
        }

        //添加点云到点云
        void AddCloud(const PointCloud<PointT>& cloud)
        {
            points.insert(points.end(), cloud.points.begin(), cloud.points.end());
        }

        // 获取点云大小
        size_t Size() const {
            return points.size();
        }

        //判断pc是否为空
        bool Empty() const {
            return points.empty();
        }

        // 清空点云
        void Clear() {
            points.clear();
            relu.x = 0;
            relu.y = 0;
            col = 0;
            row = 0;
        }

        //获取有序点云的行数
        int GetCol() const
        {
            return col;
        }

        //获取有序点云的列数
        int GetRow() const {
            return row;
        }

        //申明/改变点云大小
        void Resize(PointCloud<PointT>& cloud, int size)
        {
            cloud.points.resize(size);
        }

        void Resize(size_t size)
        {
            points.resize(size);
        }

        //深拷贝点云
        void Copy(const PointCloud<PointT>& cloud)
        {
            points.clear();
            points.insert(points.begin(), cloud.points.begin(), cloud.points.end());
            //points = cloud.points;
            relu = cloud.relu;
            col = cloud.col;
            row = cloud.row;
        }
    };

    struct Point2I {
        int x, y;

        //用构造函数初始化成员变量
        Point2I() :x(0), y(0) {}
        //用析构函数释放内存资源
        ~Point2I() {}

        Point2I(int x_, int y_) { x = x_; y = y_; }

        //两点间距离
        static float Distance(Point2I pt1, Point2I pt2)
        {
            return (float)sqrt((pt1.x - pt2.x) * (pt1.x - pt2.x) + (pt1.y - pt2.y) * (pt1.y - pt2.y));
        }

        //两点间距离
        float Distance(Point2I pt)
        {
            return (float)sqrt((x - pt.x) * (x - pt.x) + (y - pt.y) * (y - pt.y));
        }

        // 重载加法运算符
        Point2I operator+(const Point2I& other) const {
            return Point2I(x + other.x, y + other.y);
        }

        // 重载减法运算符
        Point2I operator-(const Point2I& other) const {
            return Point2I(x - other.x, y - other.y);
        }

        // 重载乘法运算符（与标量相乘）
        Point2I operator*(int scalar) const {
            return Point2I(x * scalar, y * scalar);
        }

        // 重载除法运算符（与标量相除）
        Point2I operator/(int scalar) const {
            if (scalar == 0) {
                //std::string errorMessage = "作两点除法计算时，除数为零";
                //PushErrorToStack(jrscore::Alog3DError::E_AOI_3D_DIVIDEDBYZERO, errorMessage);
                return *this; // 返回原始值，也可以采取其他处理方式
            }
            return Point2I(x / scalar, y / scalar);
        }

    };

    // 定义点属性结构体
    struct Point2F {
        float x, y;

        //用构造函数初始化成员变量
        Point2F() :x(0),y(0) {}
        //用析构函数释放内存资源
        ~Point2F() {}

        Point2F(float x_, float y_) { x = x_; y = y_; }

        //两点间距离
        static float Distance(Point2F pt1, Point2F pt2)
        {
            return (float)sqrt((pt1.x - pt2.x) * (pt1.x - pt2.x) + (pt1.y - pt2.y) * (pt1.y - pt2.y));
        }

        //两点间距离
        float Distance(const Point2F& pt) const
        {
            return (float)sqrt((x - pt.x) * (x - pt.x) + (y - pt.y) * (y - pt.y));
        }

        // 重载加法运算符
        Point2F operator+(const Point2F& other) const {
            return Point2F(x + other.x, y + other.y);
        }

        // 重载减法运算符
        Point2F operator-(const Point2F& other) const {
            return Point2F(x - other.x, y - other.y);
        }

        // 重载乘法运算符（与标量相乘）
        Point2F operator*(float scalar) const {
            return Point2F(x * scalar, y * scalar);
        }

        // 重载除法运算符（与标量相除）
        Point2F operator/(float scalar) const {
            if (scalar == 0) {
                //std::cerr << "Error: Division by zero!" << std::endl;
                //std::string errorMessage = "作两点除法计算时，除数为零";
                //PushErrorToStack(jrscore::Alog3DError::E_AOI_3D_DIVIDEDBYZERO, errorMessage);
                return *this; // 返回原始值，也可以采取其他处理方式
            }
            return Point2F(x / scalar, y / scalar);
        }

    };

    struct PointXYZ {
        float x, y, z;

        //用构造函数初始化成员变量
        PointXYZ() :x(0), y(0), z(0) {}
        //用析构函数释放内存资源
        ~PointXYZ() {}

        PointXYZ(float x_, float y_, float z_) { x = x_; y = y_; z = z_; }

        //两点间距离
        static float Distance(PointXYZ pt1, PointXYZ pt2)
        {
            return (float)sqrt((pt1.x - pt2.x) * (pt1.x - pt2.x) 
                + (pt1.y - pt2.y) * (pt1.y - pt2.y) 
                + (pt1.z - pt2.z) * (pt1.z - pt2.z));
        }

        //两点间距离
        float Distance(PointXYZ pt)
        {
            return (float)sqrt((x - pt.x) * (x - pt.x)
                + (y - pt.y) * (y - pt.y) 
                + (z - pt.z) * (z - pt.z));
        }
    };

    // 定义带颜色的点属性结构体
    struct PointXYZRGB {
        float x, y, z;
        uint8_t r, g, b;

        //用构造函数初始化成员变量
        PointXYZRGB() :x(0), y(0), z(0), r(0), g(0), b(0) {}
        //用析构函数释放内存资源
        ~PointXYZRGB() {}

        PointXYZRGB(float x_, float y_, float z_, uint8_t r_, uint8_t g_, uint8_t b_)
        {
            x = x_; y = y_; z = z_; r = r_; g = g_; b = b_;
        }
    };

    struct PointXYZNormal {
        float x, y, z;
        float normal[3];

        //用构造函数初始化成员变量
        PointXYZNormal() :x(0), y(0), z(0) {
            normal[0] = 0;
            normal[1] = 0;
            normal[2] = 0;
        }
        //用析构函数释放内存资源
        ~PointXYZNormal() {}

        PointXYZNormal(float x_, float y_, float z_, float* normal_)
        {
            x = x_; y = y_; z = z_; 
            normal[0] = normal_[0];
            normal[1] = normal_[1];
            normal[2] = normal_[2];
        }
    };

    struct PointXYZL {
        float x, y, z;
        int label;

        //用构造函数初始化成员变量
        PointXYZL() :x(0), y(0), z(0), label(0) {}
        //用析构函数释放内存资源
        ~PointXYZL() {}

        PointXYZL(float x_, float y_, float z_, int label_)
        {
            x = x_; y = y_; z = z_; label = label_;
        }
    };

    struct PointXYZIJ {
        float x, y, z;//三维点坐标
        int i, j;//二维图像坐标

        //用构造函数初始化成员变量
        PointXYZIJ() :x(0), y(0), z(0), i(0),j(0) {}
        //用析构函数释放内存资源
        ~PointXYZIJ() {}

        PointXYZIJ(float x_, float y_, float z_, int i_, int j_)
        {
            x = x_; y = y_; z = z_; i = i_; j = j_;
        }
    };

    struct PointXYZPCA
    {
        float x, y, z;//三维点坐标
        int i, j;//二维图像坐标
        float Planarity, Linearity, Verticality, Sphericity;//平面度，直线度，垂直度，球度

        //用构造函数初始化成员变量
        PointXYZPCA() :x(0), y(0), z(0), i(0), j(0), Planarity(0), Linearity(0), Verticality(0), Sphericity(0){}
        //用析构函数释放内存资源
        ~PointXYZPCA() {}

        PointXYZPCA(float x_, float y_, float z_, int i_, int j_, float Planarity_, float Linearity_, float Verticality_, float Sphericity_)
        {
            x = x_; y = y_; z = z_; 
            i = i_; j = j_; 
            Planarity = Planarity_; Linearity = Linearity_; 
            Verticality = Verticality_; Sphericity = Sphericity_;
        }
    };
    // 添加其他自定义点属性结构体..
}
