# -*- coding: utf-8 -*-
"""
航空公司客户价值分析
目标：
1. 对客户进行分群分类
2. 分析不同类别客户的特征与价值
3. 制定差异化营销策略
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from datetime import datetime
import sqlite3
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 数据加载与探索 ====================
print("=" * 60)
print("1. 数据加载与初步探索")
print("=" * 60)

df = pd.read_csv('air_data.csv', encoding='utf-8')
print(f"数据维度: {df.shape}")
print(f"\n数据列名:")
print(df.columns.tolist())
print(f"\n前5行数据:")
print(df.head())

# 数据类型与缺失值
print(f"\n数据类型:")
print(df.dtypes)
print(f"\n缺失值统计:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# ==================== 1.5 SQL分析部分 ====================
print("\n" + "=" * 60)
print("1.5 SQL数据分析探索")
print("=" * 60)

# 把数据导入 SQLite 内存数据库，用 SQL 做初步探索
conn = sqlite3.connect(':memory:')
df.to_sql('air_data', conn, index=False, if_exists='replace')

print("\n--- SQL查询1: 按年龄分组，看不同年龄段的平均飞行次数和里程 ---")
query1 = """
SELECT 
    CASE 
        WHEN AGE < 20 THEN '20岁以下'
        WHEN AGE BETWEEN 20 AND 30 THEN '20-30岁'
        WHEN AGE BETWEEN 31 AND 40 THEN '31-40岁'
        WHEN AGE BETWEEN 41 AND 50 THEN '41-50岁'
        WHEN AGE BETWEEN 51 AND 60 THEN '51-60岁'
        ELSE '60岁以上'
    END AS 年龄段,
    COUNT(*) AS 人数,
    ROUND(AVG(FLIGHT_COUNT), 1) AS 平均飞行次数,
    ROUND(AVG(SEG_KM_SUM), 0) AS 平均里程,
    ROUND(AVG(avg_discount), 2) AS 平均折扣
FROM air_data
WHERE AGE IS NOT NULL AND AGE > 0
GROUP BY 年龄段
ORDER BY AVG(AGE)
"""
df_sql1 = pd.read_sql_query(query1, conn)
print(df_sql1.to_string(index=False))

print("\n--- SQL查询2: 会员等级分布（按积分）---")
query2 = """
SELECT 
    CASE 
        WHEN Points_Sum < 10000 THEN '普通会员'
        WHEN Points_Sum BETWEEN 10000 AND 50000 THEN '银卡会员'
        WHEN Points_Sum BETWEEN 50001 AND 100000 THEN '金卡会员'
        ELSE '白金卡会员'
    END AS 会员等级,
    COUNT(*) AS 人数,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM air_data), 1) AS 占比,
    ROUND(AVG(SEG_KM_SUM), 0) AS 平均里程,
    ROUND(AVG(FLIGHT_COUNT), 1) AS 平均飞行次数
FROM air_data
WHERE Points_Sum > 0
GROUP BY 会员等级
ORDER BY AVG(Points_Sum) DESC
"""
df_sql2 = pd.read_sql_query(query2, conn)
print(df_sql2.to_string(index=False))

print("\n--- SQL查询3: 高价值客户的消费特征（飞行次数>20，里程>30000）---")
query3 = """
SELECT 
    COUNT(*) AS 高价值客户数,
    ROUND(AVG(FLIGHT_COUNT), 1) AS 平均飞行次数,
    ROUND(AVG(SEG_KM_SUM), 0) AS 平均里程,
    ROUND(AVG(avg_discount), 2) AS 平均折扣,
    ROUND(AVG(BP_SUM), 0) AS 平均消费积分
FROM air_data
WHERE FLIGHT_COUNT > 20 AND SEG_KM_SUM > 30000 AND SUM_YR_1 > 0 AND SUM_YR_2 > 0
"""
df_sql3 = pd.read_sql_query(query3, conn)
print(df_sql3.to_string(index=False))

print("\n--- SQL查询4: 各地区客户价值对比 ---")
query4 = """
SELECT 
    WORK_PROVINCE AS 省份,
    COUNT(*) AS 客户数,
    ROUND(AVG(FLIGHT_COUNT), 1) AS 平均飞行次数,
    ROUND(AVG(SEG_KM_SUM), 0) AS 平均里程
FROM air_data
WHERE WORK_PROVINCE IS NOT NULL AND WORK_PROVINCE != ''
GROUP BY WORK_PROVINCE
HAVING COUNT(*) > 100
ORDER BY 平均里程 DESC
LIMIT 10
"""
df_sql4 = pd.read_sql_query(query4, conn)
print(df_sql4.to_string(index=False))

print("\n--- SQL查询5: 流失风险客户（超过6个月没坐飞机，但历史消费不错）---")
query5 = """
SELECT 
    COUNT(*) AS 流失风险人数,
    ROUND(AVG(FLIGHT_COUNT), 1) AS 历史平均飞行次数,
    ROUND(AVG(SEG_KM_SUM), 0) AS 历史平均里程
FROM air_data
WHERE LAST_FLIGHT_DATE < '2014-03-31' 
  AND FLIGHT_COUNT > 5 
  AND SEG_KM_SUM > 10000
  AND SUM_YR_1 > 0 AND SUM_YR_2 > 0
"""
df_sql5 = pd.read_sql_query(query5, conn)
print(df_sql5.to_string(index=False))

# 关闭连接
conn.close()

# ==================== 2. 数据清洗 ====================
print("\n" + "=" * 60)
print("2. 数据清洗")
print("=" * 60)

# 检查空值比例
null_ratio = df.isnull().sum() / len(df)
print(f"各列缺失比例 > 20%:")
print(null_ratio[null_ratio > 0.2])

# 查看基本统计信息
print(f"\n基本统计描述:")
print(df.describe().T)

# 关键发现：票价为0、总飞行公里数为0的记录应该剔除
print(f"\nSUM_YR_1==0 的记录数: {(df['SUM_YR_1'] == 0).sum()}")
print(f"SUM_YR_2==0 的记录数: {(df['SUM_YR_2'] == 0).sum()}")

# 数据清洗步骤
# (1) 剔除票价为空（为0）的记录
df_clean = df[(df['SUM_YR_1'] > 0) & (df['SUM_YR_2'] > 0)].copy()
print(f"\n剔除票价为0后数据量: {df_clean.shape}")

# (2) 剔除票价为空的记录
df_clean = df_clean[df_clean['SUM_YR_1'].notnull() & df_clean['SUM_YR_2'].notnull()]
print(f"剔除票价为空后数据量: {df_clean.shape}")

# (3) 丢弃不需要的列（根据业务意义）
drop_cols = ['MEMBER_NO', 'GENDER', 'WORK_CITY', 'WORK_PROVINCE', 'WORK_COUNTRY']
df_clean = df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns], errors='ignore')
print(f"剔除无用列后数据量: {df_clean.shape}")

# (4) 处理日期格式
date_cols = ['FFP_DATE', 'FIRST_FLIGHT_DATE', 'LOAD_TIME', 'LAST_FLIGHT_DATE']
for col in date_cols:
    if col in df_clean.columns:
        df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')

# ==================== 3. 特征工程 - LRFMC模型 ====================
print("\n" + "=" * 60)
print("3. 特征工程 - 构建LRFMC模型")
print("=" * 60)

# LRFMC模型各维度说明：
# L (Length): 会员入会时长 = LOAD_TIME - FFP_DATE
# R (Recency): 最近一次乘机距今 = LOAD_TIME - LAST_FLIGHT_DATE
# F (Frequency): 乘机频率 = FLIGHT_COUNT
# M (Mileage): 总飞行里程 = SEG_KM_SUM
# C (Cost): 平均折扣率 = avg_discount

# 计算L和R（以月为单位）
df_clean['L'] = ((df_clean['LOAD_TIME'] - df_clean['FFP_DATE']).dt.days / 30).round(2)
df_clean['R'] = ((df_clean['LOAD_TIME'] - df_clean['LAST_FLIGHT_DATE']).dt.days / 30).round(2)
df_clean['F'] = df_clean['FLIGHT_COUNT']
df_clean['M'] = df_clean['SEG_KM_SUM']
df_clean['C'] = df_clean['avg_discount']

# 构建LRFMC特征矩阵
lrfmc_cols = ['L', 'R', 'F', 'M', 'C']
df_lrfmc = df_clean[lrfmc_cols].copy()

# 处理NaN值：删除含有NaN的行
nan_before = len(df_lrfmc)
df_lrfmc = df_lrfmc.dropna()
df_clean = df_clean.loc[df_lrfmc.index]  # 同步删除df_clean中的对应行
print(f"\n删除NaN值: {nan_before} -> {len(df_lrfmc)} (删除{nan_before - len(df_lrfmc)}行)")

# 查看LRFMC统计信息
print(f"\nLRFMC特征描述统计:")
print(df_lrfmc.describe())

# 处理可能的异常值（截尾法，用1%和99%分位数替换）
for col in lrfmc_cols:
    lower = df_lrfmc[col].quantile(0.01)
    upper = df_lrfmc[col].quantile(0.99)
    df_lrfmc[col] = df_lrfmc[col].clip(lower, upper)

print(f"\nLRFMC特征描述统计（截尾后）:")
print(df_lrfmc.describe())

# ==================== 4. 数据标准化 ====================
print("\n" + "=" * 60)
print("4. 数据标准化")
print("=" * 60)

scaler = StandardScaler()
df_lrfmc_scaled = scaler.fit_transform(df_lrfmc)
df_lrfmc_scaled = pd.DataFrame(df_lrfmc_scaled, columns=lrfmc_cols)

print(f"标准化后均值: {df_lrfmc_scaled.mean().round(6).tolist()}")
print(f"标准化后标准差: {df_lrfmc_scaled.std().round(6).tolist()}")

# ==================== 5. KMeans聚类分析 ====================
print("\n" + "=" * 60)
print("5. KMeans聚类分析 - 确定最佳K值")
print("=" * 60)

# 使用肘部法则和轮廓系数确定最佳K值
from sklearn.metrics import silhouette_score

inertia = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_lrfmc_scaled)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(df_lrfmc_scaled, kmeans.labels_))
    print(f"K={k}, Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette_scores[-1]:.4f}")

# 绘制肘部法则图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(K_range, inertia, 'bo-', markersize=8)
axes[0].set_xlabel('聚类个数 K', fontsize=12)
axes[0].set_ylabel('簇内误差平方和 (Inertia)', fontsize=12)
axes[0].set_title('肘部法则 — 确定最佳聚类数', fontsize=14)
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range, silhouette_scores, 'ro-', markersize=8)
axes[1].set_xlabel('聚类个数 K', fontsize=12)
axes[1].set_ylabel('轮廓系数', fontsize=12)
axes[1].set_title('轮廓系数 — 确定最佳聚类数', fontsize=14)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('optimal_k.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n肘部法则图已保存: optimal_k.png")

# 选择最佳K值（根据肘部法则和轮廓系数综合判断）
best_k = 5
print(f"\n选择最佳K值: {best_k}")

# ==================== 6. 最终聚类 ====================
print("\n" + "=" * 60)
print("6. 最终KMeans聚类 (K=5)")
print("=" * 60)

kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df_clean['cluster'] = kmeans_final.fit_predict(df_lrfmc_scaled)

# 聚类中心（还原到原始尺度）
cluster_centers_scaled = kmeans_final.cluster_centers_
cluster_centers = scaler.inverse_transform(cluster_centers_scaled)
cluster_centers_df = pd.DataFrame(cluster_centers, columns=lrfmc_cols)
cluster_centers_df.index.name = 'Cluster'
print(f"\n各聚类中心（LRFMC特征）:")
print(cluster_centers_df.round(2))

# 各类别样本量
cluster_counts = df_clean['cluster'].value_counts().sort_index()
print(f"\n各聚类样本数量:")
for i in range(best_k):
    print(f"  类别{i}: {cluster_counts[i]} 个客户, 占比 {cluster_counts[i]/len(df_clean)*100:.1f}%")

# ==================== 7. 客户价值分析 ====================
print("\n" + "=" * 60)
print("7. 客户价值分析 - 雷达图与特征对比")
print("=" * 60)

# 计算各类别在LRFMC各维度的均值
cluster_profiles = df_clean.groupby('cluster')[lrfmc_cols].mean()
print(f"\n各类别LRFMC均值:")
print(cluster_profiles.round(2))

# 绘制雷达图
def plot_radar(data, title, filename):
    """绘制雷达图"""
    categories = list(data.columns)
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

    for i, (idx, row) in enumerate(data.iterrows()):
        values = row.values.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=f'类别{idx}', color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_title(title, fontsize=16, pad=30, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.set_ylim(0, data.max().max() * 1.1)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

# 对各类别均值做标准化用于雷达图可视化
from sklearn.preprocessing import MinMaxScaler
mms = MinMaxScaler()
cluster_profiles_scaled = pd.DataFrame(
    mms.fit_transform(cluster_profiles),
    columns=cluster_profiles.columns,
    index=cluster_profiles.index
)

plot_radar(cluster_profiles_scaled, '客户分群雷达图 (LRFMC模型)', 'radar_chart.png')
print("雷达图已保存: radar_chart.png")

# ==================== 9. 客户分群命名与价值排序 ====================
print("\n" + "=" * 60)
print("9. 客户分群命名与价值分析")
print("=" * 60)

# 对L/R做方向修正：L越大越好，R越小越好。为了统一比较，用(1-标准化后的R)
# 以下为每个聚类的LRFMC特征解读
# L: 入会时长（越大越忠诚）
# R: 最近乘机间隔（越小越活跃）
# F: 乘机频率（越大越频繁）
# M: 总飞行里程（越大越高价值）
# C: 平均折扣率（越大越高价值）

print("\n各类别LRFMC特征分析:")

# 计算综合得分用于排序
cluster_centers_df_rank = cluster_centers_df.copy()
# 对R取负（因为R越小越好）
cluster_centers_df_rank['R_neg'] = -cluster_centers_df_rank['R']
# 对每个维度标准化
rank_scaler = MinMaxScaler()
rank_cols = ['L', 'R_neg', 'F', 'M', 'C']
cluster_rank_scaled = pd.DataFrame(
    rank_scaler.fit_transform(cluster_centers_df_rank[rank_cols]),
    index=cluster_centers_df_rank.index,
    columns=['L_score', 'R_score', 'F_score', 'M_score', 'C_score']
)
# 综合得分
cluster_rank_scaled['综合得分'] = cluster_rank_scaled.mean(axis=1)
cluster_rank_scaled = cluster_rank_scaled.sort_values('综合得分', ascending=False)
print(f"\n各类别综合价值得分（从高到低）:")
print(cluster_rank_scaled.round(4))

# 根据LRFMC特征给每个聚类命名
# 对每个维度做min-max标准化后综合评分，再根据业务含义命名
from sklearn.preprocessing import MinMaxScaler as MMS

# 对原始聚类中心做标准化（注意R是反向指标）
centers_for_rank = cluster_centers_df.copy()
centers_for_rank['R_rev'] = -centers_for_rank['R']  # R反转：越小越好 → 越大越好
rank_features = ['L', 'R_rev', 'F', 'M', 'C']

mms_rank = MMS()
centers_scaled = pd.DataFrame(
    mms_rank.fit_transform(centers_for_rank[rank_features]),
    index=centers_for_rank.index,
    columns=['L_norm', 'R_norm', 'F_norm', 'M_norm', 'C_norm']
)
# 综合得分（L忠诚度 + R活跃度 + F频率 + M里程 + C折扣）
centers_scaled['综合得分'] = centers_scaled.mean(axis=1)
centers_scaled = centers_scaled.sort_values('综合得分', ascending=False)

print(f"\n各类别综合得分排名:")
for idx, row in centers_scaled.iterrows():
    print(f"  类别{idx}: 综合得分={row['综合得分']:.4f}, L={row['L_norm']:.3f}, R={row['R_norm']:.3f}, F={row['F_norm']:.3f}, M={row['M_norm']:.3f}, C={row['C_norm']:.3f}")

# 根据实际聚类中心特征进行业务命名
# 需要结合每个聚类的L、R、F、M、C的具体数值来判断
cluster_names = {}

for cluster_id in range(best_k):
    row = cluster_centers_df.loc[cluster_id]
    norm = centers_scaled.loc[cluster_id]
    
    L_val, R_val = row['L'], row['R']
    F_val, M_val = row['F'], row['M']
    C_val = row['C']
    
    # 基于实际业务特征的命名逻辑
    # 高价值：F很高(≥30)、M很高(≥40000)、R很低(<2)、C偏高
    if F_val >= 30 and M_val >= 40000 and R_val < 2:
        name = "高价值客户"
    # 重要保持：L很高(≥70) 入会很久，有一定价值但活跃度一般
    elif L_val >= 70 and F_val >= 10:
        name = "重要保持客户"
    # 重要发展：有一定消费能力(F≥10, M≥15000) 但入会时间中等
    elif F_val >= 10 and M_val >= 15000 and R_val < 5:
        name = "重要发展客户"
    # 一般客户：有基本消费但特征不明显
    elif F_val >= 5 and M_val >= 8000:
        name = "一般客户"
    # 低价值：各项指标都低
    else:
        name = "低价值客户"

    cluster_names[cluster_id] = name

print(f"\n各类别命名:")
for cid in range(best_k):
    count = cluster_counts.get(cid, 0)
    pct = count / len(df_clean) * 100
    print(f"  类别{cid}: {cluster_names[cid]} ({count}人, {pct:.1f}%)")

# ==================== 9.5 特征分布可视化（替代PCA） ====================
print("\n" + "=" * 60)
print("9.5 特征分布可视化 — 各类别核心维度对比")
print("=" * 60)

# 画柱状图：每个类别在 L、R、F、M 四个维度的平均值对比
# 比 PCA 直观得多，一眼看出各类别在业务指标上的差异
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

plot_info = [
    ('L', '入会时长（月）', 0, 0),
    ('R', '最近乘机间隔（月）', 0, 1),
    ('F', '飞行次数', 1, 0),
    ('M', '总飞行里程（km）', 1, 1),
]

cluster_labels_sorted = sorted(cluster_names.keys())
bar_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

for feat, title, row_i, col_j in plot_info:
    ax = axes[row_i][col_j]
    means = [df_clean[df_clean['cluster'] == c][feat].mean() for c in cluster_labels_sorted]
    names = [f"类别{c}\n{cluster_names[c]}" for c in cluster_labels_sorted]
    bars = ax.bar(names, means, color=bar_colors, edgecolor='white', linewidth=1.2)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylabel(feat, fontsize=11)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(means)*0.02,
                f'{val:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.suptitle('各类别 LRFM 四维度对比', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('pca_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("特征对比柱状图已保存: pca_visualization.png")

# ==================== 10. 各客户群特征详细分析 ====================
print("\n" + "=" * 60)
print("10. 各客户群详细特征分析")
print("=" * 60)

# 额外分析维度
extra_cols = ['AGE', 'FLIGHT_COUNT', 'BP_SUM', 'SEG_KM_SUM',
              'avg_discount', 'EXCHANGE_COUNT', 'Points_Sum']
extra_avail = [c for c in extra_cols if c in df_clean.columns]

print(f"\n各类别补充特征均值:")
print(df_clean.groupby('cluster')[extra_avail].mean().round(2))

# ==================== 11. 可视化：各类别特征箱线图 ====================
print("\n" + "=" * 60)
print("11. 生成箱线图对比分析")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

plot_features = ['L', 'R', 'F', 'M', 'C', 'avg_discount']
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
for i, feat in enumerate(plot_features):
    if feat in df_clean.columns:
        ax = axes[i]
        data_to_plot = [df_clean[df_clean['cluster'] == j][feat].values for j in range(best_k)]
        bp = ax.boxplot(data_to_plot, patch_artist=True, widths=0.6)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(feat, fontsize=12, fontweight='bold')
        ax.set_xticklabels([f'{j}\n{cluster_names[j]}' for j in range(best_k)], fontsize=8)

plt.suptitle('各客户类别特征分布对比', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('boxplot_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("箱线图已保存: boxplot_comparison.png")

# ==================== 12. 各类别占比饼图 ====================
fig, ax = plt.subplots(figsize=(10, 8))
labels = [f'类别{i}\n{cluster_names[i]}' for i in range(best_k)]
sizes = [cluster_counts.get(i, 0) for i in range(best_k)]
explode = [0.05] * best_k

wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels,
                                   colors=colors, autopct='%1.1f%%',
                                   shadow=True, startangle=90,
                                   textprops={'fontsize': 11})
for at in autotexts:
    at.set_fontweight('bold')

ax.set_title('客户类别分布', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('pie_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("饼图已保存: pie_distribution.png")

# ==================== 13. 营销策略建议 ====================
print("\n" + "=" * 60)
print("13. 营销策略建议")
print("=" * 60)

strategies = {
    "高价值客户": {
        "特征": "入会时间长(L↑)、乘机频繁(F↑)、里程高(M↑)、折扣率高(C↑)、近期活跃(R↓)",
        "策略": [
            "VIP专属服务通道，提供头等舱升舱优先权",
            "一对一的客户经理服务，定期关怀回访",
            "高端会员专属活动、高尔夫/品酒会等增值服务",
            "积分加速计划，里程兑换优惠",
            "新产品/新航线优先体验权"
        ],
        "目标": "维持忠诚度，提升客单价，延长高价值周期"
    },
    "重要发展客户": {
        "特征": "有一定消费基础，但乘机频率或里程有提升空间",
        "策略": [
            "针对性推送热门航线和特价机票",
            "阶梯式里程奖励，鼓励多乘机",
            "推荐航空联名信用卡，提升消费粘性",
            "生日/节日专属优惠券",
            "推荐升舱体验活动，刺激高消费"
        ],
        "目标": "提升乘机频率和消费金额，向高价值转化"
    },
    "重要保持客户": {
        "特征": "历史价值较高但近期活跃度下降",
        "策略": [
            "发送回归优惠券，激励重新乘机",
            "到期积分提醒，促进积分兑换",
            "推送个性化航线推荐（基于历史偏好）",
            "电话/短信关怀，了解流失原因",
            "限时双倍里程活动唤醒"
        ],
        "目标": "激活沉睡客户，防止流失"
    },
    "一般客户": {
        "特征": "各维度均处于中等偏下水平",
        "策略": [
            "基础会员权益，标准化服务",
            "新人优惠/首乘折扣吸引首次消费",
            "定期推送促销信息",
            "推荐旅游套餐/假期特惠",
            "引导下载APP，推送个性化推荐"
        ],
        "目标": "提升活跃度，筛选潜力客户重点培养"
    },
    "低价值客户": {
        "特征": "入会时间短(L↓)、乘机少(F↓)、里程低(M↓)、折扣率低(C↓)、长期未乘机(R↑)",
        "策略": [
            "低成本维护，减少营销投入",
            "批量推送通用促销信息",
            "观察是否有转化潜力，若无则不做重点投入",
            "设置自动化触达规则（如长时间不活跃自动发券）",
            "引导参与满意度调研，了解需求"
        ],
        "目标": "控制营销成本，识别可转化客户"
    }
}

for cid in range(best_k):
    name = cluster_names[cid]
    info = strategies.get(name, {})
    count = cluster_counts.get(cid, 0)
    pct = count / len(df_clean) * 100
    print(f"\n{'─' * 50}")
    print(f"【类别{cid}】{name} ({count}人, 占比{pct:.1f}%)")
    print(f"特征: {info.get('特征', 'N/A')}")
    print(f"营销策略:")
    for j, s in enumerate(info.get('策略', []), 1):
        print(f"  {j}. {s}")
    print(f"核心目标: {info.get('目标', 'N/A')}")

# ==================== 14. 保存结果 ====================
print("\n" + "=" * 60)
print("14. 保存分析结果")
print("=" * 60)

# 给原始数据打上标签
df_clean['客户类别'] = df_clean['cluster'].map(cluster_names)
df_clean['客户类别编号'] = df_clean['cluster']

# 保存结果
output_file = 'customer_segmentation_result.csv'
df_clean.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"分析结果已保存: {output_file}")

# 保存各类别汇总
summary = cluster_centers_df.copy()
summary['客户类别'] = summary.index.map(cluster_names)
summary['客户数量'] = summary.index.map(lambda x: cluster_counts.get(x, 0))
summary['占比'] = summary.index.map(lambda x: f"{cluster_counts.get(x, 0)/len(df_clean)*100:.1f}%")
summary.to_csv('cluster_summary.csv', index=False, encoding='utf-8-sig')
print(f"聚类汇总已保存: cluster_summary.csv")

print("\n" + "=" * 60)
print("分析完成！生成的文件：")
print("  1. optimal_k.png          - 肘部法则图")
print("  2. radar_chart.png         - 客户分群雷达图")
print("  3. pca_visualization.png   - PCA降维可视化")
print("  4. boxplot_comparison.png  - 特征箱线图对比")
print("  5. pie_distribution.png    - 客户类别饼图")
print("  6. customer_segmentation_result.csv - 完整分析结果")
print("  7. cluster_summary.csv     - 聚类汇总表")
print("=" * 60)
