# -*- coding: utf-8 -*-
import redis
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# 导入统一路径配置
from path_config import PROCESSED_DATA_PATH, ROOT_PATH

# ===================== 1. 初始化 Redis 连接（兼容旧版库） =====================
def init_redis():
    """初始化 Redis 连接"""
    r = redis.Redis(
        host="127.0.0.1",
        port=6379,
        decode_responses=True,  # 自动将 bytes 转字符串
        db=0  # 使用默认数据库
    )
    # 测试连接
    try:
        r.ping()
        print("✅ Redis 连接成功！")
        return r
    except Exception as e:
        print(f"❌ Redis 连接失败：{e}")
        return None

# ===================== 2. 加载 Item-Based CF 模型（效果更优） =====================
class ItemBasedCF:
    def __init__(self, train_df):
        self.train_df = train_df
        # 构建电影-用户评分矩阵
        self.movie_user_matrix = train_df.pivot_table(
            index='movieId', columns='userId', values='rating', fill_value=0
        )
        self.movie_ids = self.movie_user_matrix.index.tolist()
        self.user_ids = self.movie_user_matrix.columns.tolist()
        # 计算物品相似度矩阵
        self.item_similarity = cosine_similarity(self.movie_user_matrix.values)
        self.item_similarity_df = pd.DataFrame(
            self.item_similarity, index=self.movie_ids, columns=self.movie_ids
        )
        # 电影平均评分
        self.movie_avg = train_df.groupby('movieId')['rating'].mean()

    def predict_rating(self, user_id, movie_id, top_k=20):
        """预测单个用户对单个电影的评分"""
        if user_id not in self.user_ids or movie_id not in self.movie_ids:
            return np.nan
        # 获取相似电影
        sim = self.item_similarity_df.loc[movie_id].drop(movie_id).sort_values(ascending=False).head(top_k)
        similar_movies = sim.index
        sim_scores = sim.values

        # 获取用户对相似电影的评分
        user_ratings = []
        item_sims = []
        for idx, mid in enumerate(similar_movies):
            rating = self.movie_user_matrix.loc[mid, user_id]
            if rating > 0:
                user_ratings.append(rating)
                item_sims.append(sim_scores[idx])
        
        if len(user_ratings) == 0:
            return self.movie_avg.get(movie_id, 3.0)
        
        # 加权计算预测评分
        numerator = np.sum(np.array(item_sims) * np.array(user_ratings))
        denominator = np.sum(np.abs(item_sims))
        pred = numerator / denominator if denominator != 0 else self.movie_avg.get(movie_id, 3.0)
        # 限制评分范围 0.5-5.0
        return max(0.5, min(5.0, round(pred, 2)))

    def get_recommend_list(self, user_id, top_k=20, top_n=10):
        """生成用户推荐列表（Top-N）"""
        # 1. 获取用户已评分的电影
        user_rated_movies = self.train_df[self.train_df['userId'] == user_id]['movieId'].tolist()
        # 2. 筛选未评分的电影
        all_movies = self.movie_ids
        unrated_movies = [mid for mid in all_movies if mid not in user_rated_movies]
        # 3. 预测所有未评分电影的评分
        pred_list = []
        for mid in unrated_movies:
            pred = self.predict_rating(user_id, mid, top_k)
            if not np.isnan(pred):
                pred_list.append((mid, pred))
        # 4. 按预测评分降序取 Top-N
        pred_list = sorted(pred_list, key=lambda x: x[1], reverse=True)[:top_n]
        # 5. 关联电影标题
        movies_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_movies.csv")
        recommend_result = []
        for mid, pred in pred_list:
            title = movies_df[movies_df['movieId'] == mid]['title'].iloc[0]
            genres = movies_df[movies_df['movieId'] == mid]['genres'].iloc[0]
            recommend_result.append({
                "movie_id": mid,
                "title": title,
                "genres": genres,
                "pred_rating": pred
            })
        return recommend_result

# ===================== 3. 推荐结果缓存/读取核心函数 =====================
def cache_recommend_result(redis_conn, user_id, recommend_list, expire_time=3600):
    """
    将推荐结果缓存到 Redis
    :param redis_conn: Redis 连接对象
    :param user_id: 目标用户ID
    :param recommend_list: 推荐结果列表（get_recommend_list 返回的结果）
    :param expire_time: 缓存过期时间（秒），默认1小时（模拟动态更新）
    """
    if not redis_conn or not recommend_list:
        return False
    
    # 缓存 key 设计："rec:user:{user_id}"（哈希结构，方便按字段读取）
    cache_key = f"rec:user:{user_id}"
    # 清空旧缓存（避免脏数据）
    redis_conn.delete(cache_key)
    
    # 逐个写入推荐结果（兼容旧版 Redis 库，不用 mapping）
    for idx, movie in enumerate(recommend_list):
        # 字段名："rank_{排名}"，值："电影ID|标题|类型|预测评分"
        field_name = f"rank_{idx+1}"
        field_value = f"{movie['movie_id']}|{movie['title']}|{movie['genres']}|{movie['pred_rating']}"
        redis_conn.hset(cache_key, field_name, field_value)
    
    # 设置缓存过期时间（可选，毕设可展示“动态更新”特性）
    redis_conn.expire(cache_key, expire_time)
    print(f"✅ 用户{user_id}的推荐结果已缓存到 Redis（过期时间{expire_time}秒）")
    return True

def get_cached_recommend_result(redis_conn, user_id):
    """
    从 Redis 读取缓存的推荐结果
    :param redis_conn: Redis 连接对象
    :param user_id: 目标用户ID
    :return: 格式化的推荐结果列表
    """
    if not redis_conn:
        return None
    
    cache_key = f"rec:user:{user_id}"
    # 检查缓存是否存在
    if not redis_conn.exists(cache_key):
        print(f"❌ 用户{user_id}的推荐结果缓存不存在！")
        return None
    
    # 读取缓存数据
    cached_data = redis_conn.hgetall(cache_key)
    # 格式化结果
    recommend_list = []
    for rank_field, value in sorted(cached_data.items(), key=lambda x: int(x[0].split('_')[1])):
        mid, title, genres, pred = value.split('|')
        recommend_list.append({
            "rank": int(rank_field.split('_')[1]),
            "movie_id": int(mid),
            "title": title,
            "genres": genres,
            "pred_rating": float(pred)
        })
    print(f"✅ 从 Redis 读取用户{user_id}的推荐结果成功！")
    return recommend_list

# ===================== 4. 测试主函数 =====================
if __name__ == "__main__":
    # 步骤1：初始化 Redis 连接
    redis_conn = init_redis()
    if not redis_conn:
        exit()
    
    # 步骤2：加载训练数据，初始化推荐模型
    ratings_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_ratings.csv")[['userId', 'movieId', 'rating']]
    # 拆分训练集（复用之前的逻辑）
    train_data = []
    for uid, group in ratings_df.groupby('userId'):
        train = group.sample(frac=0.8, random_state=42)
        train_data.append(train)
    train_df = pd.concat(train_data).reset_index(drop=True)
    # 初始化 Item-Based CF 模型
    item_cf = ItemBasedCF(train_df)
    
    # 步骤3：指定目标用户，生成推荐列表
    target_user = 1  # 测试用户1
    recommend_list = item_cf.get_recommend_list(target_user, top_k=20, top_n=10)
    
    # 步骤4：缓存推荐结果到 Redis
    cache_recommend_result(redis_conn, target_user, recommend_list, expire_time=3600)
    
    # 步骤5：从 Redis 读取缓存的推荐结果
    cached_rec_list = get_cached_recommend_result(redis_conn, target_user)
    
    # 步骤6：打印结果（毕设展示用）
    print(f"\n🎯 用户{target_user}的缓存推荐结果（Top10）：")
    for movie in cached_rec_list:
        print(f"排名{movie['rank']} | {movie['title']} | 类型：{movie['genres']} | 预测评分：{movie['pred_rating']}")