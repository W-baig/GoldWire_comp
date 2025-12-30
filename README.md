GoldWire_Comp_v2.3
├─ CMakeLists.txt
├─ README.txt
├─ build
├─ data
├─ output
├─ python
│  ├─ core
│  │  ├─ converter.py
│  │  ├─ inference_snow.py
│  │  └─ test.py
│  ├─ models
│  ├─ utils
│  │  ├─ builder.py
│  │  ├─ datasets
│  │  ├─ helpers.py
│  │  ├─ misc.py
│  │  ├─ post_process.py
│  │  ├─ processor.py
│  │  ├─ transforms.py
│  │  └─ yaml_reader.py
│  └─ wire_emd.yaml
├─ include
│  ├─ PointClass.h
│  ├─ PointCloud.h
│  ├─ conver.h
│  ├─ status.h
│  └─ wire_comp.h
├─ requirements.txt
├─ src
│  ├─ conver.cpp
│  ├─ main.cpp
│  └─ wire_comp.cpp
├─ third_party
│  └─ pybind11
└─ weight
   ├─ ckpt-best-noise.pth
   └─ ckpt-best-pure.pth