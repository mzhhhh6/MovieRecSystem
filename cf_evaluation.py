# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# 导入统一路径配置
from path_config import PROCESSED_DATA_PATH

# ===================== 1. 数据加载与拆分 =====================
# 加载预处理后的评分数据（仅保留核心列）
ratings_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_ratings.csv")[['userId', 'movieId', 'rating']]

# 按用户分层拆分（保证每个用户都有测试数据）
# 方法：先按userId分组，再对每个用户的评分随机拆分
train_data = []
test_data = []
for user_id, group in ratings_df.groupby('userId'):
    # 80%训练，20%测试
    train, test = train_test_split(group, test_size=0.2, random_state=42)
    train_data.append(train)
    test_data.append(test)

train_df = pd.concat(train_data).reset_index(drop=True)
test_df = pd.concat(test_data).reset_index(drop=True)

print(f"✅ 数据拆分完成：")
print(f"训练集样本数：{len(train_df)}（{len(train_df)/len(ratings_df)*100:.1f}%）")
print(f"测试集样本数：{len(test_df)}（{len(test_df)/len(ratings_df)*100:.1f}%）")

# ===================== 2. 通用工具函数（MAE计算） =====================
def calculate_mae(y_true, y_pred):
    """
    计算MAE（平均绝对误差）
    :param y_true: 真实评分列表
    :param y_pred: 预测评分列表
    :return: MAE值
    """
    # 过滤掉无预测结果的样本
    valid_idx = ~np.isnan(y_pred)
    true = np.array(y_true)[valid_idx]
    pred = np.array(y_pred)[valid_idx]
    
    if len(true) == 0:
        return np.nan
    mae = np.mean(np.abs(true - pred))
    return round(mae, 4)

# ===================== 3. 基于用户的协同过滤（User-Based CF）- 带预测功能 =====================
class UserBasedCF:
    def __init__(self, train_df):
        self.train_df = train_df
        # 构建用户-电影评分矩阵（训练集）
        self.user_movie_matrix = train_df.pivot_table(
            index='userId', columns='movieId', values='rating', fill_value=0
        )
        self.user_ids = self.user_movie_matrix.index.tolist()
        self.movie_ids = self.user_movie_matrix.columns.tolist()
        # 计算用户相似度矩阵（余弦相似度）
        self.user_similarity = cosine_similarity(self.user_movie_matrix.values)
        self.user_similarity_df = pd.DataFrame(
            self.user_similarity, index=self.user_ids, columns=self.user_ids
        )
        # 预计算用户平均评分
        self.user_avg_rating = train_df.groupby('userId')['rating'].mean()

    def predict_rating(self, user_id, movie_id, top_k=20):
        """
        预测单个用户对单个电影的评分
        :param user_id: 目标用户ID
        :param movie_id: 目标电影ID
        :param top_k: 相似邻居数
        :return: 预测评分（无结果返回np.nan）
        """
        # 1. 检查用户/电影是否在训练集中
        if user_id not in self.user_ids or movie_id not in self.movie_ids:
            return np.nan
        
        # 2. 获取目标用户的相似邻居（排除自己）
        target_similarity = self.user_similarity_df.loc[user_id].drop(user_id)
        top_similar_users = target_similarity.sort_values(ascending=False).head(top_k)
        similar_user_ids = top_similar_users.index.tolist()
        similar_scores = top_similar_users.values
        
        # 3. 获取相似邻居对该电影的评分
        neighbor_ratings = []
        neighbor_similarities = []
        for idx, nid in enumerate(similar_user_ids):
            n_rating = self.user_movie_matrix.loc[nid, movie_id]
            if n_rating > 0:
                neighbor_ratings.append(n_rating)
                neighbor_similarities.append(similar_scores[idx])
        
        # 4. 无邻居评分则返回用户平均评分
        if len(neighbor_ratings) == 0:
            return self.user_avg_rating.get(user_id, 3.0)  # 默认3.0
        
        # 5. 加权计算预测评分
        neighbor_avg = [self.user_avg_rating.get(nid, 3.0) for nid in similar_user_ids if self.user_movie_matrix.loc[nid, movie_id] > 0]
        numerator = np.sum(similar_scores[:len(neighbor_ratings)] * (np.array(neighbor_ratings) - np.array(neighbor_avg)))
        denominator = np.sum(np.abs(similar_scores[:len(neighbor_ratings)]))
        
        if denominator == 0:
            pred_rating = self.user_avg_rating.get(user_id, 3.0)
        else:
            pred_rating = self.user_avg_rating.get(user_id, 3.0) + (numerator / denominator)
        
        # 限制评分范围在0.5-5.0之间
        pred_rating = max(0.5, min(5.0, pred_rating))
        return round(pred_rating, 2)

# ===================== 4. 基于物品的协同过滤（Item-Based CF）- 带预测功能 =====================
class ItemBasedCF:
    def __init__(self, train_df):
        self.train_df = train_df
        # 构建电影-用户评分矩阵（训练集，与User-Based相反）
        self.movie_user_matrix = train_df.pivot_table(
            index='movieId', columns='userId', values='rating', fill_value=0
        )
        self.movie_ids = self.movie_user_matrix.index.tolist()
        self.user_ids = self.movie_user_matrix.columns.tolist()
        # 计算物品相似度矩阵（余弦相似度）
        self.item_similarity = cosine_similarity(self.movie_user_matrix.values)
        self.item_similarity_df = pd.DataFrame(
            self.item_similarity, index=self.movie_ids, columns=self.movie_ids
        )
        # 预计算电影平均评分
        self.movie_avg_rating = train_df.groupby('movieId')['rating'].mean()

    def predict_rating(self, user_id, movie_id, top_k=20):
        """
        预测单个用户对单个电影的评分
        :param user_id: 目标用户ID
        :param movie_id: 目标电影ID
        :param top_k: 相似物品数
        :return: 预测评分（无结果返回np.nan）
        """
        # 1. 检查用户/电影是否在训练集中
        if user_id not in self.user_ids or movie_id not in self.movie_ids:
            return np.nan
        
        # 2. 获取目标电影的相似物品
        target_similarity = self.item_similarity_df.loc[movie_id].drop(movie_id)
        top_similar_items = target_similarity.sort_values(ascending=False).head(top_k)
        similar_movie_ids = top_similar_items.index.tolist()
        similar_scores = top_similar_items.values
        
        # 3. 获取用户对相似物品的评分
        user_ratings = []
        item_similarities = []
        for idx, mid in enumerate(similar_movie_ids):
            u_rating = self.movie_user_matrix.loc[mid, user_id]
            if u_rating > 0:
                user_ratings.append(u_rating)
                item_similarities.append(similar_scores[idx])
        
        # 4. 无用户评分则返回电影平均评分
        if len(user_ratings) == 0:
            return self.movie_avg_rating.get(movie_id, 3.0)
        
        # 5. 加权计算预测评分
        numerator = np.sum(np.array(item_similarities[:len(user_ratings)]) * np.array(user_ratings))
        denominator = np.sum(np.abs(item_similarities[:len(user_ratings)]))
        
        if denominator == 0:
            pred_rating = self.movie_avg_rating.get(movie_id, 3.0)
        else:
            pred_rating = numerator / denominator
        
        # 限制评分范围在0.5-5.0之间
        pred_rating = max(0.5, min(5.0, pred_rating))
        return round(pred_rating, 2)

# ===================== 5. 对比实验执行 =====================
if __name__ == "__main__":
    # -------------------- 5.1 初始化两个算法 --------------------
    print("\n🚀 初始化推荐算法...")
    user_cf = UserBasedCF(train_df)
    item_cf = ItemBasedCF(train_df)
    
    # -------------------- 5.2 预测测试集评分 --------------------
    print("\n📊 预测测试集评分...")
    # User-Based CF预测
    user_pred_ratings = []
    for _, row in test_df.iterrows():
        pred = user_cf.predict_rating(row['userId'], row['movieId'], top_k=20)
        user_pred_ratings.append(pred)
    
    # Item-Based CF预测
    item_pred_ratings = []
    for _, row in test_df.iterrows():
        pred = item_cf.predict_rating(row['userId'], row['movieId'], top_k=20)
        item_pred_ratings.append(pred)
    
    # -------------------- 5.3 计算MAE并对比 --------------------
    user_mae = calculate_mae(test_df['rating'].tolist(), user_pred_ratings)
    item_mae = calculate_mae(test_df['rating'].tolist(), item_pred_ratings)
    
    print("\n🎯 对比实验结果（MAE越小效果越好）：")
    print(f"基于用户的协同过滤（User-Based CF）MAE：{user_mae}")
    print(f"基于物品的协同过滤（Item-Based CF）MAE：{item_mae}")
    
    # 分析最优算法
    if user_mae < item_mae:
        print("\n✅ 结论：User-Based CF效果优于Item-Based CF")
    elif item_mae < user_mae:
        print("\n✅ 结论：Item-Based CF效果优于User-Based CF")
    else:
        print("\n✅ 结论：两种算法效果相当")
    
    # -------------------- 5.4 示例：单个用户推荐对比 --------------------
    target_user = 1
    print(f"\n📌 为用户{target_user}推荐Top5电影（Item-Based CF）：")
    # 筛选用户未评分的电影
    user_rated_movies = train_df[train_df['userId'] == target_user]['movieId'].tolist()
    all_movies = ratings_df['movieId'].unique().tolist()
    unrated_movies = [mid for mid in all_movies if mid not in user_rated_movies]
    
    # Item-Based CF推荐
    item_recommend = []
    for mid in unrated_movies:
        pred = item_cf.predict_rating(target_user, mid)
        if not np.isnan(pred):
            item_recommend.append((mid, pred))
    item_recommend = sorted(item_recommend, key=lambda x: x[1], reverse=True)[:5]
    
    # 关联电影标题（加载电影数据）
    movies_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_movies.csv")
    for idx, (mid, pred) in enumerate(item_recommend, 1):
        title = movies_df[movies_df['movieId'] == mid]['title'].iloc[0]
        print(f"{idx}. {title} | 预测评分：{pred}")