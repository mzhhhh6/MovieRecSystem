# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# 导入你的路径配置
from path_config import PROCESSED_DATA_PATH, ROOT_PATH

# ===================== 解决 Matplotlib 中文乱码 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']  #  Windows 黑体
plt.rcParams['axes.unicode_minus'] = False    # 负号正常显示

# ===================== 1. 加载数据 & 拆分训练/测试集 =====================
ratings_df = pd.read_csv(f"{PROCESSED_DATA_PATH}/processed_ratings.csv")[['userId','movieId','rating']]

train_data = []
test_data = []
for user_id, group in ratings_df.groupby('userId'):
    train, test = train_test_split(group, test_size=0.2, random_state=42)
    train_data.append(train)
    test_data.append(test)

train_df = pd.concat(train_data).reset_index(drop=True)
test_df = pd.concat(test_data).reset_index(drop=True)

print(f"训练集：{len(train_df)} 条")
print(f"测试集：{len(test_df)} 条")

# ===================== 2. MAE 计算函数 =====================
def calculate_mae(y_true, y_pred):
    valid_idx = ~np.isnan(y_pred)
    true = np.array(y_true)[valid_idx]
    pred = np.array(y_pred)[valid_idx]
    if len(true) == 0:
        return np.nan
    return round(np.mean(np.abs(true - pred)), 4)

# ===================== 3. User-Based CF =====================
class UserBasedCF:
    def __init__(self, train_df):
        self.train_df = train_df
        self.user_movie_matrix = train_df.pivot_table(index='userId',columns='movieId',values='rating',fill_value=0)
        self.user_ids = self.user_movie_matrix.index.tolist()
        self.movie_ids = self.user_movie_matrix.columns.tolist()
        self.user_similarity = cosine_similarity(self.user_movie_matrix.values)
        self.user_similarity_df = pd.DataFrame(self.user_similarity, index=self.user_ids, columns=self.user_ids)
        self.user_avg = train_df.groupby('userId')['rating'].mean()

    def predict(self, uid, mid, top_k):
        if uid not in self.user_ids or mid not in self.movie_ids:
            return np.nan
        sim = self.user_similarity_df.loc[uid].drop(uid).sort_values(ascending=False).head(top_k)
        neighbors = sim.index
        scores = sim.values

        ratings = []
        sims = []
        for i, nid in enumerate(neighbors):
            r = self.user_movie_matrix.loc[nid, mid]
            if r > 0:
                ratings.append(r)
                sims.append(scores[i])
        if not ratings:
            return self.user_avg.get(uid, 3.0)

        navg = [self.user_avg.get(nid,3.0) for nid in neighbors if self.user_movie_matrix.loc[nid,mid]>0]
        numerator = sum(s * (r - a) for s,r,a in zip(sims,ratings,navg))
        denominator = sum(abs(s) for s in sims)
        pred = self.user_avg.get(uid,3.0) + (numerator/denominator if denominator else 0)
        return max(0.5, min(5.0, round(pred,2)))

# ===================== 4. Item-Based CF =====================
class ItemBasedCF:
    def __init__(self, train_df):
        self.train_df = train_df
        self.movie_user_matrix = train_df.pivot_table(index='movieId',columns='userId',values='rating',fill_value=0)
        self.movie_ids = self.movie_user_matrix.index.tolist()
        self.user_ids = self.movie_user_matrix.columns.tolist()
        self.item_similarity = cosine_similarity(self.movie_user_matrix.values)
        self.item_similarity_df = pd.DataFrame(self.item_similarity, index=self.movie_ids, columns=self.movie_ids)
        self.movie_avg = train_df.groupby('movieId')['rating'].mean()

    def predict(self, uid, mid, top_k):
        if uid not in self.user_ids or mid not in self.movie_ids:
            return np.nan
        sim = self.item_similarity_df.loc[mid].drop(mid).sort_values(ascending=False).head(top_k)
        items = sim.index
        scores = sim.values

        ratings = []
        sims = []
        for i, iid in enumerate(items):
            r = self.movie_user_matrix.loc[iid, uid]
            if r > 0:
                ratings.append(r)
                sims.append(scores[i])
        if not ratings:
            return self.movie_avg.get(mid,3.0)

        numerator = sum(s * r for s,r in zip(sims,ratings))
        denominator = sum(abs(s) for s in sims)
        pred = numerator / denominator if denominator else self.movie_avg.get(mid,3.0)
        return max(0.5, min(5.0, round(pred,2)))

# ===================== 5. 参数遍历：测试不同 top_k =====================
k_list = [5, 10, 15, 20, 25, 30]  # 要测试的邻居数量
user_mae_list = []
item_mae_list = []

# 初始化模型
user_cf = UserBasedCF(train_df)
item_cf = ItemBasedCF(train_df)

print("\n===== 开始参数调优实验 =====")
for k in k_list:
    print(f"\n正在测试 top_k = {k} ...")

    # User-Based 预测
    up = [user_cf.predict(row.userId, row.movieId, k) for _,row in test_df.iterrows()]
    umae = calculate_mae(test_df['rating'], up)
    user_mae_list.append(umae)

    # Item-Based 预测
    ip = [item_cf.predict(row.userId, row.movieId, k) for _,row in test_df.iterrows()]
    imae = calculate_mae(test_df['rating'], ip)
    item_mae_list.append(imae)

    print(f"User-Based MAE = {umae}")
    print(f"Item-Based MAE = {imae}")

# ===================== 6. 绘制对比图 =====================
plt.figure(figsize=(10,5))
plt.plot(k_list, user_mae_list, marker='o', label='User-Based CF', color='#1f77b4', linewidth=2)
plt.plot(k_list, item_mae_list, marker='s', label='Item-Based CF', color='#ff7f0e', linewidth=2)

plt.title('不同邻居数量 top_k 对 MAE 的影响', fontsize=14)
plt.xlabel('邻居数量 top_k', fontsize=12)
plt.ylabel('MAE（越小越好）', fontsize=12)
plt.legend(fontsize=12)
plt.grid(alpha=0.3)

# 保存图片到你的毕设根目录
save_path = f"{ROOT_PATH}/cf_mae_compare.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ 图表已保存：{save_path}")

# ===================== 7. 输出实验表格（直接复制进毕设） =====================
print("\n===== 实验结果汇总 =====")
print(f"{'top_k':<8} {'User-Based MAE':<15} {'Item-Based MAE':<15}")
print("-"*45)
for k, u, i in zip(k_list, user_mae_list, item_mae_list):
    print(f"{k:<8} {u:<15} {i:<15}")