#pragma once
#include"PointClass.h"
//#include"errorhandler3d.h"
#include<vector>
#include<string>
#include<iostream>
#include<fstream>
#include<sstream>
#include<typeinfo>

namespace j3dcore {
    class PointCloud_ {
    public:
        PointCloud_(){}
        ~PointCloud_(){}

        template<typename PointT>
        int SaveXYZ(std::string filePath, const j3dcore::PointCloud<PointT>& pc);
    };

    //注意，使用PointT模板的函数不支持定义和声明分离，分开编译会报"无法解析的外部符号"错误
    template<typename PointT>
    inline int j3dcore::PointCloud_::SaveXYZ(std::string filePath, const j3dcore::PointCloud<PointT>& pc)
    {
        //std::string name = typeid(PointT).name();
        //name = name.substr(7);

        //std::cout << "Type of PointT is: " << name << std::endl;

        std::string interfaceName = "[PointCloud_::Save],";
        if (pc.points.empty() && pc.Size() == 0)
        {
            throw std::invalid_argument("点云数据为空!");  // 抛出异常
            //std::string errorMessage = "点云数据为空";
            //PushErrorToStack(jrscore::Alog3DError::E_AOI_3D_INPUT_HEIGHTDATA_EMPTY, interfaceName);
            //return jrscore::Alog3DError::E_AOI_3D_INPUT_HEIGHTDATA_EMPTY;
            return -1;
        }

        try {
            //if (name == "j3dcore::PointXYZ")
            //{
                std::ofstream points_out(filePath);
                points_out.precision(10);
                for (int i = 0; i < pc.Size(); i++)
                {
                    if (pc.points[i].z > -1)
                    {
                        points_out << pc.points[i].x
                            << " " << pc.points[i].y
                            << " " << pc.points[i].z
                            << std::endl;
                    }
                }
                points_out.close();
            //}
            //else if (name == "j3dcore::PointXYZIJ")
            //{
            //    std::ofstream points_out(filePath);
            //    points_out.precision(10);
            //    for (int i = 0; i < pc.Size(); i++)
            //    {
            //        points_out << pc.points[i].x
            //            << " " << pc.points[i].y
            //            << " " << pc.points[i].z
            //            << " " << pc.points[i].i
            //            << " " << pc.points[i].j
            //            << std::endl;
            //    }
            //    points_out.close();
            //}
            //else if (name == "Core::PointXYZL")
            //{
            //    std::ofstream points_out(filePath);
            //    points_out.precision(10);
            //    for (int i = 0; i < pc.size(); i++)
            //    {
            //        points_out << pc.points[i].x
            //            << " " << pc.points[i].y
            //            << " " << pc.points[i].z
            //            << " " << pc.points[i].label
            //            << std::endl;
            //    }
            //    points_out.close();
            //}
            //else
            //{
            //    //PushErrorToStack(jrscore::Alog3DError::E_AOI_3D_SAVE_TYPE_ERROR, interfaceName);
            //    //return jrscore::Alog3DError::E_AOI_3D_SAVE_TYPE_ERROR;
            //    return -1;
            //}
                
        }
        catch (const std::exception& ex)
        {
            throw std::invalid_argument(ex.what());
            return -1;
            //PushErrorToStack(jrscore::Alog3DError::E_AOI_3D_SAVE_TXT_FAILED, interfaceName + ":" + ex.what());
            //return jrscore::Alog3DError::E_AOI_3D_SAVE_TXT_FAILED;
        }
        return 0;
    }
}

