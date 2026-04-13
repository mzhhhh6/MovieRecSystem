# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from datetime import datetime
# 导入统一的路径配置
from path_config import RAW_DATA_PATH, PROCESSED_DATA_PATH

# ===================== 1. 加载数据集 =====================
# 从原始数据路径加载（需先将ml-latest-small解压到RAW_DATA_PATH）
ratings_df = pd.read_csv(f"{RAW_DATA_PATH}/ratings.csv")
movies_df = pd.read_csv(f"{RAW_DATA_PATH}/movies.csv")

# ===================== 2. 数据探索（了解数据结构） =====================
print("===== 评分数据基本信息 =====")
print(ratings_df.info())  # 查看列类型、缺失值
print("\n===== 评分数据前5行 =====")
print(ratings_df.head())

print("\n===== 电影数据基本信息 =====")
print(movies_df.info())
print("\n===== 电影数据前5行 =====")
print(movies_df.head())

# 统计核心指标（毕设分析用）
print("\n===== 核心统计指标 =====")
print(f"总用户数：{ratings_df['userId'].nunique()}")
print(f"总电影数：{ratings_df['movieId'].nunique()}")
print(f"评分范围：{ratings_df['rating'].min()} ~ {ratings_df['rating'].max()}")
print(f"平均评分：{ratings_df['rating'].mean():.2f}")

# ===================== 3. 数据清洗（处理异常值/缺失值） =====================
# 3.1 处理缺失值（检查并删除）
print("\n===== 缺失值统计 =====")
print("评分数据缺失值：\n", ratings_df.isnull().sum())
print("电影数据缺失值：\n", movies_df.isnull().sum())
# 若有缺失值，删除（本例中无缺失值，仅演示）
ratings_df = ratings_df.dropna()
movies_df = movies_df.dropna()

# 3.2 处理重复值
print("\n===== 重复值统计 =====")
print("评分数据重复行：", ratings_df.duplicated().sum())
print("电影数据重复行：", movies_df.duplicated().sum())
# 删除重复行
ratings_df = ratings_df.drop_duplicates()
movies_df = movies_df.drop_duplicates()

# 3.3 处理异常评分（仅保留0.5-5.0的合法评分）
ratings_df = ratings_df[(ratings_df['rating'] >= 0.5) & (ratings_df['rating'] <= 5.0)]

# ===================== 4. 数据转换（适配推荐算法） =====================
# 4.1 时间戳转换为可读时间（毕设可视化/用户行为分析用）
ratings_df['timestamp'] = ratings_df['timestamp'].apply(
    lambda x: datetime.fromtimestamp(x).strftime('%Y-%m-%d %H:%M:%S')
)

# 4.2 电影类型拆分（将"Action|Adventure"拆分为列表，方便后续兴趣建模）
movies_df['genres'] = movies_df['genres'].apply(lambda x: x.split('|'))

# 4.3 合并评分+电影数据（方便后续分析用户-电影-类型关联）
merged_df = pd.merge(ratings_df, movies_df, on='movieId', how='left')

# ===================== 5. 保存预处理后的数据（供后续算法使用） =====================
# 保存处理后的数据到PROCESSED_DATA_PATH
ratings_df.to_csv(f"{PROCESSED_DATA_PATH}/processed_ratings.csv", index=False, encoding='utf-8')
movies_df.to_csv(f"{PROCESSED_DATA_PATH}/processed_movies.csv", index=False, encoding='utf-8')
merged_df.to_csv(f"{PROCESSED_DATA_PATH}/merged_user_movie.csv", index=False, encoding='utf-8')

print("\n✅ 数据预处理完成！")
print(f"处理后评分数据行数：{len(ratings_df)}")
print(f"处理后电影数据行数：{len(movies_df)}")
print(f"预处理后文件保存至：{PROCESSED_DATA_PATH}")