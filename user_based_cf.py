# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')
# 导入统一的路径配置
from path_config import PROCESSED_DATA_PATH

# ===================== 1. 加载预处理后的数据 =====================
ratings_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_ratings.csv")
movies_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_movies.csv")

# 只保留核心列（userId, movieId, rating），简化计算
ratings_core = ratings_df[['userId', 'movieId', 'rating']].copy()

# ===================== 2. 构建用户-电影评分矩阵 =====================
# 透视表：行=userId，列=movieId，值=rating，未评分填充0
user_movie_matrix = ratings_core.pivot_table(
    index='userId', 
    columns='movieId', 
    values='rating', 
    fill_value=0
)

# 提取用户ID列表和电影ID列表
user_ids = user_movie_matrix.index.tolist()
movie_ids = user_movie_matrix.columns.tolist()

print(f"✅ 评分矩阵维度：{user_movie_matrix.shape}（用户数×电影数）")
print(f"用户范围：{min(user_ids)} ~ {max(user_ids)}")
print(f"电影范围：{min(movie_ids)} ~ {max(movie_ids)}")

# ===================== 3. 计算用户相似度矩阵（余弦相似度） =====================
# 转换为numpy数组，方便计算
matrix_np = user_movie_matrix.values
# 计算用户间余弦相似度（结果为：用户数×用户数的矩阵）
user_similarity = cosine_similarity(matrix_np)
# 转换为DataFrame，方便索引（行/列=userId）
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_ids,
    columns=user_ids
)

print(f"\n✅ 相似度矩阵维度：{user_similarity_df.shape}")
# 示例：查看用户1与前5个用户的相似度
print(f"\n用户1与前5个用户的相似度：\n{user_similarity_df.loc[1].head()}")

# ===================== 4. 核心推荐函数 =====================
def user_based_cf_recommend(
    target_user_id,    # 目标用户ID
    top_k_neighbors=20, # 相似邻居数
    top_n_recommend=10  # 推荐电影数
):
    """
    基于用户的协同过滤推荐函数
    """
    # 步骤1：检查目标用户是否存在
    if target_user_id not in user_ids:
        return f"❌ 用户ID {target_user_id} 不存在！"
    
    # 步骤2：获取目标用户的相似度（排除自己）
    target_similarity = user_similarity_df.loc[target_user_id].drop(target_user_id)
    # 筛选Top-K相似用户（相似度降序）
    top_similar_users = target_similarity.sort_values(ascending=False).head(top_k_neighbors)
    similar_user_ids = top_similar_users.index.tolist()
    similar_user_scores = top_similar_users.values
    
    # 步骤3：获取目标用户已评分的电影（排除这些电影，只推荐未看过的）
    target_rated_movies = user_movie_matrix.loc[target_user_id]
    target_unrated_movies = target_rated_movies[target_rated_movies == 0].index.tolist()
    
    # 步骤4：预测目标用户对未评分电影的评分
    pred_ratings = {}
    # 目标用户的平均评分
    target_avg_rating = ratings_core[ratings_core['userId'] == target_user_id]['rating'].mean()
    
    for movie_id in target_unrated_movies:
        # 相似邻居对该电影的评分（仅取有评分的邻居）
        neighbor_ratings = []
        neighbor_similarities = []
        
        for idx, neighbor_id in enumerate(similar_user_ids):
            neighbor_rating = user_movie_matrix.loc[neighbor_id, movie_id]
            if neighbor_rating > 0:  # 邻居对该电影有评分
                neighbor_ratings.append(neighbor_rating)
                neighbor_similarities.append(similar_user_scores[idx])
        
        # 若没有邻居评分该电影，跳过
        if len(neighbor_ratings) == 0:
            continue
        
        # 邻居的平均评分
        neighbor_avg_ratings = [ratings_core[ratings_core['userId'] == nid]['rating'].mean() 
                                for nid in similar_user_ids if user_movie_matrix.loc[nid, movie_id] > 0]
        
        # 计算加权预测评分（核心公式）
        numerator = np.sum(
            similar_user_scores[:len(neighbor_ratings)] * (np.array(neighbor_ratings) - np.array(neighbor_avg_ratings))
        )
        denominator = np.sum(np.abs(similar_user_scores[:len(neighbor_ratings)]))
        
        if denominator == 0:
            pred_rating = target_avg_rating
        else:
            pred_rating = target_avg_rating + (numerator / denominator)
        
        pred_ratings[movie_id] = round(pred_rating, 2)
    
    # 步骤5：筛选Top-N推荐电影（预测评分降序）
    top_recommend_movies = sorted(pred_ratings.items(), key=lambda x: x[1], reverse=True)[:top_n_recommend]
    
    # 步骤6：关联电影信息（标题、类型）
    recommend_result = []
    for movie_id, pred_score in top_recommend_movies:
        movie_info = movies_df[movies_df['movieId'] == movie_id].iloc[0]
        recommend_result.append({
            "电影ID": movie_id,
            "电影标题": movie_info['title'],
            "电影类型": movie_info['genres'],
            "预测评分": pred_score
        })
    
    return recommend_result

# ===================== 5. 测试推荐函数 =====================
if __name__ == "__main__":
    # 测试：给用户1推荐Top10电影
    target_user = 1
    recommend_list = user_based_cf_recommend(target_user_id=target_user, top_k_neighbors=20, top_n_recommend=10)
    
    print(f"\n🎯 为用户 {target_user} 推荐的Top10电影：")
    if isinstance(recommend_list, str):
        print(recommend_list)
    else:
        for idx, movie in enumerate(recommend_list, 1):
            print(f"{idx}. {movie['电影标题']} | 类型：{movie['电影类型']} | 预测评分：{movie['预测评分']}")