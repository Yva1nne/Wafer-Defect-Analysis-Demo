# 晶圆图像智能缺陷分析系统 - 演示版本

本项目是一个基于深度学习的智能分析原型系统，旨在对半导体晶圆的 SEM 图像进行多维度的缺陷分析，包括缺陷分类、语义分割、相似缺陷检索以及诊断报告生成。

该版本为项目核心功能的演示版本。

## 文件目录结构

```
.
├── cla/                	# 缺陷分类模块
│   ├── model.pth         	# (模型权重需单独下载)
│   ├── cla_test.py
|   └── arch_resnet226T.py 	# 模型架构代码
├── data/               	# 示例图片与检索图库
│   └── (数据集具有保密性，此演示版不包含)
├── retri/              	# 相似缺陷检索模块
│   ├── models/         	# (模型权重需单独下载)
|   	├── Inception.py 	# 模型架构代码
│   ├── test.py
├── seg/                	# 缺陷分割模块
│   ├── model.pth         	# (模型权重需单独下载)
│   ├── test.py
|   └── RARA_2262_TC.py 	# 模型架构代码
├── text/               	# 诊断报告生成模块
│   ├── text_model.pth.tar 	# (模型权重需单独下载)
│   ├── text_test.py
│   ├── wordmap.json		# 文本生成的字典文件
|   └── models.py 			# 模型架构代码
├── gui_show.py         	# GUI 启动脚本
├── info_icon.png         	# GUI 使用到的图标文件
├── loading.gif         	# GUI 使用到的加载动画文件
├── requirements.txt    	# 依赖库列表
└── README.md           	# 项目说明文件
```

## 环境配置

请使用 pip 安装所有必需的依赖库：

```
pip install -r requirements.txt
```

## 执行方式

直接运行 `gui_show.py` 文件启动图形用户界面：

```
python gui_show.py
```

## 重要说明

1. **关于数据集** 由于项目中使用的晶圆缺陷数据集涉及商业机密，具有严格的保密性质，因此不便对外公开。此演示版本**不包含**任何训练或测试数据集。检索功能也因缺少完整图库而受限。