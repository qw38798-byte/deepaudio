# 模型

该模块用于存放模型定义

helper存放了一些特定算子的帮助函数，比如Conv

utils存放和算子无关的帮助函数，比如Register

自定义模型的结构建议为:
module\
    xxx.py
    yyy.py
model.py

在早期开发时定义from_kwargs
有可用权重时定义from_version