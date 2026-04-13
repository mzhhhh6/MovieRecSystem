# -*- coding: utf-8 -*-
"""
毕设路径配置文件：所有代码统一导入此文件的路径变量，无需重复写路径
"""
import os

# 根路径（核心，所有子路径基于此）—— 加 r 前缀变成「原始字符串」，避免 \ 转义报错
ROOT_PATH = r"C:\Users\莫梓珩\Desktop\毕业设计\MovieRecSystem"

# 原始数据集路径（存放下载的 ml-latest-small.zip 解压后的文件）
# 正确用法：os.path.join(根路径, 子文件夹1, 子文件夹2...)
RAW_DATA_PATH = os.path.join(ROOT_PATH, "data", "ml-latest-small")

# 预处理后的数据路径
PROCESSED_DATA_PATH = os.path.join(ROOT_PATH, "data", "processed_data")

# 确保所有目录存在（不存在则自动创建）
for path in [ROOT_PATH, RAW_DATA_PATH, PROCESSED_DATA_PATH]:
    if not os.path.exists(path):
        os.makedirs(path)

# 打印路径验证（运行时可查看路径是否正确）
print(f"✅ 根路径：{ROOT_PATH}")
print(f"✅ 原始数据路径：{RAW_DATA_PATH}")
print(f"✅ 预处理数据路径：{PROCESSED_DATA_PATH}")