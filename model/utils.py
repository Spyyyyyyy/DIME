import numpy as np
import scanpy as sc
from muon import prot as pt
from muon import atac as ac

import SpatialGlue
from sklearn.metrics import adjusted_rand_score
from SpatialGlue.preprocess import pca, fix_seed
import scipy.sparse as sp
import random
import torch
import os
import scipy
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from scipy.stats import entropy
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection

def convert_adj_to_edge_index(adj):
    """
    将一个邻接矩阵转换为 GNN 库中常用的 edge_index 和 edge_weight 格式。

    这个函数可以处理多种输入类型，包括：
    - SciPy 稀疏矩阵 (例如, csr_matrix, coo_matrix)
    - PyTorch 稀疏或密集张量
    - NumPy 密集数组

    Args:
        adj (sp.spmatrix | torch.Tensor | np.ndarray):
            输入的邻接矩阵。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 一个包含两个张量的元组:
            - edge_index (torch.Tensor): 形状为 [2, num_edges] 的张量，
              第一行是边的起始节点，第二行是终止节点。
            - edge_weight (torch.Tensor): 形状为 [num_edges] 的张量，
              包含每条边的权重。
    """
    # --- 1. 处理 SciPy 稀疏矩阵 ---
    if sp.issparse(adj):
        # 转换为 COO (Coordinate) 格式，这是最直接的表示方式
        coo = adj.tocoo()
        
        # 从 COO 格式中提取行、列和数据
        row = torch.from_numpy(coo.row)
        col = torch.from_numpy(coo.col)
        edge_weight = torch.from_numpy(coo.data).float()
        
        # 将行和列堆叠成 [2, num_edges] 的形状
        edge_index = torch.stack([row, col], dim=0).long()
        
        return edge_index, edge_weight

    # --- 2. 处理 PyTorch 张量 ---
    elif isinstance(adj, torch.Tensor):
        if adj.is_sparse:
            # PyTorch 稀疏张量已经接近目标格式
            coo = adj.coalesce()
            edge_index = coo.indices().long()
            edge_weight = coo.values().float()
            return edge_index, edge_weight
        else: # 密集张量
            # 找到非零元素的索引
            indices = adj.nonzero().t()
            # 获取这些索引处的权重
            weights = adj[indices[0], indices[1]]
            return indices.long(), weights.float()

    # --- 3. 处理 NumPy 数组 ---
    elif isinstance(adj, np.ndarray):
        # 找到非零元素的索引
        rows, cols = adj.nonzero()
        edge_index = torch.from_numpy(np.vstack((rows, cols))).long()
        edge_weight = torch.from_numpy(adj[rows, cols]).float()
        return edge_index, edge_weight

    else:
        raise TypeError(f"不支持的邻接矩阵类型: {type(adj)}")

def plot_anchor_pair_alignment(
    adata_A,
    adata_B,
    anchor_src_indices,
    anchor_tar_indices,
    save_path,
    title='Anchor Point Pair Alignment'
):
    """
    可视化锚点对的一一对应匹配情况。
    在源锚点和其匹配的目标锚点之间绘制连线。
    """
    # --- 诊断步骤 1: 检查传入的锚点对数量 ---
    num_pairs_in = len(anchor_src_indices)
    print(f"--- 正在为 {num_pairs_in} 对锚点生成配对可视化图 ---")
    if num_pairs_in == 0:
        logging.warning("没有锚点对传入，无法绘图。")
        return

    coords_A = adata_A.obsm['spatial']
    coords_B = adata_B.obsm['spatial']

    src_anchor_coords = coords_A[anchor_src_indices]
    tar_anchor_coords = coords_B[anchor_tar_indices]

    # --- 诊断步骤 2: 计算线段长度并统计短线段数量 ---
    distances = np.linalg.norm(src_anchor_coords - tar_anchor_coords, axis=1)
    # 假设坐标单位下，长度小于1的线段就非常短
    short_lines_threshold = 1.0 
    num_short_lines = np.sum(distances < short_lines_threshold)
    print(f"  [诊断信息] 在 {num_pairs_in} 条线中，有 {num_short_lines} 条的长度小于 {short_lines_threshold} (可能看不清).")
    print(f"  [诊断信息] 平均线段长度为: {np.mean(distances):.2f}")


    # --- 开始绘图 ---
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(coords_A[:, 0], coords_A[:, 1], c='gray', s=10, alpha=0.1, label='Source Slice (All)')
    ax.scatter(coords_B[:, 0], coords_B[:, 1], c='lightgray', s=10, alpha=0.1, label='Target Slice (All)')
    ax.scatter(src_anchor_coords[:, 0], src_anchor_coords[:, 1], c='blue', s=20, alpha=0.8, label='Source Anchors', edgecolors='k', linewidth=0.5)
    ax.scatter(tar_anchor_coords[:, 0], tar_anchor_coords[:, 1], c='red', s=20, alpha=0.8, label='Target Anchors', edgecolors='k', linewidth=0.5)

    lines = []
    for i in range(len(src_anchor_coords)):
        lines.append([src_anchor_coords[i], tar_anchor_coords[i]])
    
    # --- 诊断步骤 3: 让线条更粗、更不透明，以便观察 ---
    lc = LineCollection(lines, colors='purple', linewidths=1.5, alpha=0.9) # 增加了线宽和不透明度
    ax.add_collection(lc)

    ax.set_title(title + f" ({len(lines)} pairs plotted)")
    ax.set_xlabel('Coordinate 1')
    ax.set_ylabel('Coordinate 2')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"[保存] 锚点配对的可视化结果于: {save_path}")

def diagnose_transport_plan(
    t_low, 
    adata_A, 
    src_low_mask, 
    adata_B, 
    tar_low_mask, 
    exp_dir,
):
    """
    对非锚点传输计划 t_low 进行定量和可视化诊断。
    """
    print("--- 开始对非锚点传输矩阵 t_low 进行诊断 ---")

    # --- 1. 定量诊断 ---
    
    # 检查1: 是否存在无效值
    if np.isnan(t_low).any() or np.isinf(t_low).any():
        print("!!! 诊断失败: t_low 矩阵中包含 NaN 或 Inf 无效值！")
        return
    print("  [定量检查 1/3] ... t_low 中无 NaN/Inf 值，通过。")

    # 检查2: 分析匹配置信度分布
    # 置信度定义为每个源点映射到其最可能目标点的概率
    confidences = np.max(t_low, axis=1)
    avg_confidence = np.mean(confidences)
    print(f"  [定量检查 2/3] ... 平均最高置信度为: {avg_confidence:.4f}")
    if avg_confidence < 2.0 / t_low.shape[1]: # 如果平均置信度连随机猜测的两倍都不到
        print("  [警告] 平均置信度非常低，可能表示匹配效果不佳或高度不确定。")
    
    # 绘制置信度分布直方图
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].hist(confidences, bins=50, color='skyblue', edgecolor='black')
    ax[0].set_title('Distribution of Max Probabilities (Confidence)')
    ax[0].set_xlabel('Max Probability')
    ax[0].set_ylabel('Number of Source Points')
    ax[0].axvline(avg_confidence, color='r', linestyle='--', label=f'Mean: {avg_confidence:.3f}')
    ax[0].legend()

    # 检查3: 分析映射熵 (Entropy)
    # 熵越高，表示映射越分散、越不确定
    row_entropy = entropy(t_low + 1e-9, axis=1) # +1e-9 防止 log(0)
    avg_entropy = np.mean(row_entropy)
    print(f"  [定量检查 3/3] ... 平均映射熵为: {avg_entropy:.4f}")

    ax[1].hist(row_entropy, bins=50, color='salmon', edgecolor='black')
    ax[1].set_title('Distribution of Mapping Entropy')
    ax[1].set_xlabel('Entropy')
    ax[1].set_ylabel('Number of Source Points')
    ax[1].axvline(avg_entropy, color='r', linestyle='--', label=f'Mean: {avg_entropy:.3f}')
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(f"{exp_dir}/t_low_quantitative_diagnosis.png", dpi=200)
    plt.close(fig)
    print(f"  [保存] 定量诊断图已保存。")

    # --- 2. 可视化诊断 ---

    # 可视化1: 对齐置信度的空间分布图
    # 在源切片上，用颜色深浅表示每个非锚点匹配的置信度
    fig_spatial, ax_spatial = plt.subplots(figsize=(6, 6))
    coords_A = adata_A.obsm['spatial']
    src_low_indices = np.where(src_low_mask)[0]
    
    # 绘制所有点作为背景
    ax_spatial.scatter(coords_A[:, 0], coords_A[:, 1], c='lightgray', s=10, label='Anchors')
    # 绘制非锚点，并根据置信度着色
    scatter = ax_spatial.scatter(
        coords_A[src_low_indices, 0], 
        coords_A[src_low_indices, 1], 
        c=confidences, 
        s=15, 
        cmap='viridis'
    )
    cbar = fig_spatial.colorbar(scatter, ax=ax_spatial)
    cbar.set_label('Alignment Confidence')
    ax_spatial.set_title('Spatial Map of Alignment Confidence')
    ax_spatial.set_aspect('equal', adjustable='box')
    fig_spatial.tight_layout()
    fig_spatial.savefig(f"{exp_dir}/t_low_confidence_map.png", dpi=200)
    plt.close(fig_spatial)
    print(f"  [保存] 置信度空间分布图已保存。")

    # 可视化2: 排序后的传输矩阵热图
    # 如果保留了空间局部性，热图应该呈现出沿对角线的结构
    fig_heatmap, ax_heatmap = plt.subplots(figsize=(8, 8))
    
    # 根据 Y 坐标对源和目标非锚点进行排序
    src_coords_low = adata_A.obsm['spatial'][src_low_mask]
    tar_coords_low = adata_B.obsm['spatial'][tar_low_mask]
    
    src_order = np.argsort(src_coords_low[:, 1])
    tar_order = np.argsort(tar_coords_low[:, 1])
    
    t_low_sorted = t_low[src_order, :][:, tar_order]

    # 为了可视化效果，对数值进行裁剪，避免极端值影响
    im = ax_heatmap.imshow(t_low_sorted, cmap='hot', aspect='auto', 
                           norm=mcolors.PowerNorm(gamma=0.25))
    ax_heatmap.set_title('Sorted Transport Plan Heatmap (Non-Anchors)')
    ax_heatmap.set_xlabel('Sorted Target Points')
    ax_heatmap.set_ylabel('Sorted Source Points')
    fig_heatmap.colorbar(im, ax=ax_heatmap)
    fig_heatmap.savefig(f"{exp_dir}/t_low_sorted_heatmap.png", dpi=200)
    plt.close(fig_heatmap)
    print(f"  [保存] 排序后的热图已保存。")
    print("--- 诊断完成 ---")

def mclust_R(adata, num_cluster=None, modelNames='EEE', key='X_SpatialGlue', add_key='X_SpatialGlue', random_seed=2020):
    """
    使用mclust算法进行聚类分析。
    如果 num_cluster 为 None，则自动确定最优聚类数。
    
    Parameters:
    -----------
    adata : AnnData
        包含特征表示的数据对象
    num_cluster : int or None
        聚类数目。如果为 None，则由 mclust 使用 BIC 自动确定。
    modelNames : str or None
        mclust模型名称。如果为None，mclust会测试所有可用模型。
    key : str
        用于聚类的特征表示键名 (在 adata.obsm 中)
    add_key : str
        聚类结果保存的键名 (在 adata.obs 中)
    random_seed : int
        随机种子
        
    Returns:
    --------
    adata : AnnData
        添加了聚类结果的数据对象
    """
    try:
        np.random.seed(random_seed)
        import rpy2.robjects as robjects
        robjects.r.library("mclust")
        
        import rpy2.robjects.numpy2ri
        rpy2.robjects.numpy2ri.activate()
        
        r_random_seed = robjects.r['set.seed']
        r_random_seed(random_seed)
        rmclust = robjects.r['Mclust']
        
        data_r = rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[key])
        
        # 根据 num_cluster 是否为 None，决定如何调用 Mclust
        if num_cluster is None:
            print(" `num_cluster` is None. Mclust 将使用 BIC 自动确定最优聚类数...")
            # 不传递 G (聚类数) 参数，让 Mclust 自动选择
            res = rmclust(data_r, modelNames=modelNames)
        else:
            print(f" Mclust 被强制寻找 {num_cluster} 个聚类...")
            # 传递 G (聚类数) 参数，执行强制聚类
            res = rmclust(data_r, G=num_cluster, modelNames=modelNames)
        
        # 从结果中提取聚类标签 (更稳健的方式是按名称提取)
        # res[-2] 依赖于对象内部顺序, res.rx2('classification') 更安全
        mclust_res = np.array(res.rx2('classification'))
        
        # 保存聚类结果
        adata.obs[add_key] = mclust_res
        adata.obs[add_key] = adata.obs[add_key].astype('int')
        adata.obs[add_key] = adata.obs[add_key].astype('category')
        
        found_clusters = len(np.unique(mclust_res))
        if num_cluster is None:
            print(f"   Mclust 自动选择了 {found_clusters} 个聚类 (基于BIC)。")
        
        print(f"   Mclust 聚类完成, 结果包含 {found_clusters} 个簇, 已保存至 '{add_key}'")
        return adata
        
    except Exception as e:
        print(f"mclust 聚类出错: {e}")
        raise

def preprocess_rna_data(
        rna_ad, favor='adapted', n_hvg=5000, lognorm=True, 
        scale=False, n_comps=50, key='dimred_bc', return_hvf=False
    ):
    if favor=='scanpy':
        sc.pp.filter_genes(rna_ad, min_cells=10)
        if n_hvg:
            sc.pp.highly_variable_genes(rna_ad, flavor="seurat_v3", n_top_genes=n_hvg)
        if lognorm:
            sc.pp.normalize_total(rna_ad, target_sum=1e4)
            sc.pp.log1p(rna_ad)
        if scale: 
            sc.pp.scale(rna_ad)
        if n_hvg:
            rna_ad_hvg = rna_ad[:, rna_ad.var.query('highly_variable').index.to_numpy()].copy()
            sc.pp.pca(rna_ad_hvg, n_comps=min(n_comps, rna_ad_hvg.n_vars-1))

            # rna_ad = rna_ad[:, rna_ad.var.query('highly_variable').index.to_numpy()]
            # sc.pp.pca(rna_ad, n_comps=min(n_comps, rna_ad.n_vars-1))

            rna_ad.obsm['X_pca'] = rna_ad_hvg.obsm['X_pca']
        else:
            sc.pp.pca(rna_ad, n_comps=min(n_comps, rna_ad.n_vars-1))
        tmp_key = 'X_pca'
    else:
        n_hvg = n_hvg if n_hvg else rna_ad.shape[1]
        sc.pp.highly_variable_genes(rna_ad, flavor='seurat_v3', n_top_genes=n_hvg)
        transformer = lsiTransformer(
            n_components=n_comps, drop_first=False, log=True, norm=True, 
            z_score=True, tfidf=False, svd=True, pcaAlgo='arpack'
        )
        rna_ad.obsm['X_lsi'] = transformer.fit_transform(rna_ad[:, rna_ad.var.query('highly_variable').index.to_numpy()]).values
        tmp_key = 'X_lsi'
    
    rna_ad.obsm[key] = rna_ad.obsm[tmp_key]

    if n_hvg and return_hvf:
        return rna_ad.var.query('highly_variable').index.to_numpy(), np.where(rna_ad.var['highly_variable'])[0]


def preprocess_rna_data(
        rna_ad, favor='adapted', n_hvg=5000, lognorm=True, 
        scale=False, n_comps=50, key='dimred_bc', return_hvf=False,
        use_dimred=True  # <-- [核心新增] 控制是否进行降维
    ):
    """
    对RNA数据进行预处理，可选择是否进行降维。
    
    参数:
    ----------
    ... (原有参数)
    use_dimred (bool): 如果为True，则执行PCA或LSI降维。
                       如果为False，则跳过降维，将处理后的特征矩阵存入.obsm[key]。
    """
    print(f"--- 开始处理RNA数据 (favor='{favor}') ---")
    
    if favor=='scanpy':
        sc.pp.filter_genes(rna_ad, min_cells=10)
        
        # HVG筛选和数据子集化是降维和非降维路径的共同前置步骤
        if n_hvg:
            print(f"  - 筛选 {n_hvg} 个高变基因...")
            sc.pp.highly_variable_genes(rna_ad, flavor="seurat_v3", n_top_genes=n_hvg)
            rna_ad_proc = rna_ad[:, rna_ad.var.highly_variable].copy()
        else:
            rna_ad_proc = rna_ad.copy()

        if lognorm:
            print("  - 进行对数归一化...")
            sc.pp.normalize_total(rna_ad_proc, target_sum=1e4)
            sc.pp.log1p(rna_ad_proc)
        if scale: 
            print("  - 进行Z-score缩放...")
            sc.pp.scale(rna_ad_proc)
        
        # --- [核心修改] 根据 use_dimred 选择执行路径 ---
        if use_dimred:
            print(f"  - 正在进行PCA降维 (n_comps={n_comps})...")
            sc.pp.pca(rna_ad_proc, n_comps=min(n_comps, rna_ad_proc.n_vars-1))
            rna_ad.obsm[key] = rna_ad_proc.obsm['X_pca']
        else:
            print(f"  - 跳过降维。使用处理后的特征矩阵。")
            rna_ad.obsm[key] = rna_ad_proc.X.copy()

    else: # favor 'adapted' with LSI
        n_hvg = n_hvg if n_hvg else rna_ad.shape[1]
        print(f"  - 筛选 {n_hvg} 个高变基因...")
        sc.pp.highly_variable_genes(rna_ad, flavor='seurat_v3', n_top_genes=n_hvg)
        rna_ad_hvg = rna_ad[:, rna_ad.var.highly_variable]

        # --- [核心修改] 根据 use_dimred 选择执行路径 ---
        if use_dimred:
            print(f"  - 正在进行LSI降维 (n_comps={n_comps})...")
            transformer = lsiTransformer(
                n_components=n_comps, drop_first=False, log=True, norm=True, 
                z_score=True, tfidf=False, svd=True, pcaAlgo='arpack'
            )
            rna_ad.obsm[key] = transformer.fit_transform(rna_ad_hvg).values
        else:
            # 如果不降维，我们执行一个标准的lognorm流程以获得可用的特征矩阵
            print(f"  - 跳过降维。使用对数归一化后的高变基因矩阵。")
            rna_ad_proc = rna_ad_hvg.copy()
            sc.pp.normalize_total(rna_ad_proc, target_sum=1e4)
            sc.pp.log1p(rna_ad_proc)
            if scale:
                sc.pp.scale(rna_ad_proc)
            rna_ad.obsm[key] = rna_ad_proc.X.copy()
    
    print(f"--- RNA数据处理完成。结果保存在 .obsm['{key}'] ---")
    
    if n_hvg and return_hvf:
        return rna_ad.var.query('highly_variable').index.to_numpy(), np.where(rna_ad.var['highly_variable'])[0]

def preprocess_adt_data(
        adt_ad, favor='clr', lognorm=True, scale=False, 
        n_comps=50, key='dimred_bc',
        use_dimred=True # <-- [核心新增] 控制是否进行降维
    ):
    """
    对ADT数据进行预处理，可选择是否进行PCA降维。
    
    参数:
    ----------
    ... (原有参数)
    use_dimred (bool): 如果为True，则执行PCA降维。
                       如果为False，则跳过降维，将处理后的特征矩阵存入.obsm[key]。
    """
    print(f"--- 开始处理ADT数据 (favor='{favor}') ---")
    adt_ad_proc = adt_ad.copy()

    if favor=='clr':
        print("  - 进行CLR归一化...")
        adt_ad_proc = clr_normalize(adt_ad_proc)
        # pt.pp.clr(adt_ad_proc)
    else: # lognorm
        if lognorm:
            print("  - 进行对数归一化...")
            sc.pp.normalize_total(adt_ad_proc, target_sum=1e4)
            sc.pp.log1p(adt_ad_proc)
        if scale: 
            print("  - 进行Z-score缩放...")
            sc.pp.scale(adt_ad_proc)
            
    # --- [核心修改] 根据 use_dimred 选择执行路径 ---
    if use_dimred:
        print(f"  - 正在进行PCA降维 (n_comps={n_comps})...")
        sc.pp.pca(adt_ad_proc, n_comps=min(n_comps, adt_ad_proc.n_vars-1))
        adt_ad.obsm[key] = adt_ad_proc.obsm['X_pca']
    else:
        print(f"  - 跳过降维。使用处理后的特征矩阵。")
        adt_ad.obsm[key] = adt_ad_proc.X.copy()
        
    print(f"--- ADT数据处理完成。结果保存在 .obsm['{key}'] ---")

def preprocess_atac_data(
        atac_ad, n_hvg: int = 3000, n_comps: int = 50, key: str = 'dimred_bc', use_dimred: bool = True
    ):
    """
    对ATAC数据进行预处理（TF-IDF流程），可选择是否进行PCA降维。
    """
    print("--- 开始处理ATAC数据 ---")
    
    if n_hvg:
        print(f"  - 筛选 {n_hvg} 个高变基因...")
        sc.pp.highly_variable_genes(atac_ad, flavor="seurat_v3", n_top_genes=n_hvg)
        atac_ad_proc = atac_ad[:, atac_ad.var.highly_variable].copy()
    else:
        atac_ad_proc = atac_ad.copy()

    ac.pp.tfidf(atac_ad_proc, scale_factor=1e4)

    # 按细胞归一化
    print("  - 按细胞归一化 (library size normalization)...")
    sc.pp.normalize_per_cell(atac_ad_proc, counts_per_cell_after=1e4)

    # 对数转换
    print("  - 进行log1p对数转换...")
    sc.pp.log1p(atac_ad_proc)

    # Z-score缩放
    sc.pp.scale(atac_ad_proc)

    # 根据 use_dimred 选择执行路径
    if use_dimred:
        print(f"  - 正在进行PCA降维 (n_comps={n_comps})...")
        sc.pp.pca(atac_ad_proc, n_comps=min(n_comps, atac_ad_proc.n_vars-1))
        atac_ad.obsm[key] = atac_ad_proc.obsm['X_pca']
    else:
        print(f"  - 跳过降维。使用处理后的特征矩阵。")
        # 确保输出密集矩阵以兼容 SpatialGlue
        if sp.issparse(atac_ad_proc.X):
            atac_ad.obsm[key] = atac_ad_proc.X.toarray()
        else:
            atac_ad.obsm[key] = atac_ad_proc.X.copy()
                
    print(f"--- ATAC数据处理完成。结果保存在 .obsm['{key}'] ---")

# 映射过程需要在输入该函数前
def calculate_ari_score(adata, key, anno='lab_lynn'):
    """
    修复版本的ARI分数计算函数
    """
    print(f"\n7. Calculating ARI score for {key} vs {anno}...")
    
    # 检查列是否存在
    if key not in adata.obs.columns:
        print(f"   Error: Column '{key}' not found in adata.obs")
        return None
    if anno not in adata.obs.columns:
        print(f"   Error: Column '{anno}' not found in adata.obs")
        return None
    
    # 获取数据并处理缺失值
    true_labels = adata.obs[anno].copy()
    pred_labels = adata.obs[key].copy()
    
    # 检查数据长度
    if len(true_labels) != len(pred_labels):
        print(f"   Error: Length mismatch - {anno}: {len(true_labels)}, {key}: {len(pred_labels)}")
        return None
    
    # 移除缺失值
    valid_mask = (~pd.isna(true_labels)) & (~pd.isna(pred_labels))
    true_labels_clean = true_labels[valid_mask]
    pred_labels_clean = pred_labels[valid_mask]
    
    if len(true_labels_clean) == 0:
        print("   Error: No valid data after removing missing values")
        return None
    
    # 标签编码
    le_true = LabelEncoder()
    le_pred = LabelEncoder()
    
    true_encoded = le_true.fit_transform(true_labels_clean.astype(str))
    pred_encoded = le_pred.fit_transform(pred_labels_clean.astype(str))
    
    # 计算ARI
    ari_score = adjusted_rand_score(true_encoded, pred_encoded)
    
    print(f"   Used {len(true_labels_clean)} cells for ARI calculation")
    print(f"   Ground truth categories: {len(np.unique(true_encoded))}")
    print(f"   Predicted clusters: {len(np.unique(pred_encoded))}")
    print(f"   True labels: {list(le_true.classes_)}")
    print(f"   Pred labels: {list(le_pred.classes_)}")
    
    return ari_score

def clr_normalize(adata):
    """
    Perform centered log-ratio (CLR) normalization on count data.

    Parameters
    ----------
    adata : AnnData
        Input data with count matrix in `.X`.

    Returns
    -------
    adata : AnnData
        Normalized AnnData object.
    """
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    adata.X = np.apply_along_axis(
        seurat_clr, 1, (adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    )
    # sc.pp.pca(adata, n_comps=min(50, adata.n_vars-1))
    return adata

def set_all_seeds(seed, enforce_torch_deterministic=True, set_r_seed=True, set_thread_env=True):
    """
    统一设置所有常见随机源与环境变量，便于实验可复现。
    调用建议：在 kernel 启动后第一格运行一次，并在每次单次训练前再次调用一次。
    """
    import os, random, numpy as np, torch
    # 环境变量（可控制 BLAS/OMP 线程，减少并行非确定性）
    if set_thread_env:
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['NUMEXPR_NUM_THREADS'] = '1'

    # Python / numpy / random
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

    if enforce_torch_deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # 在支持的 torch 版本启用更严格的确定性选项
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
        except Exception:
            pass

    # Scanpy plotting defaults
    try:
        sc.settings.set_figure_params(dpi=80, facecolor='white')
    except Exception:
        pass

    # R seed (mclust) via rpy2，如果不可用则忽略
    os.environ['R_SEED'] = str(seed)
    if set_r_seed:
        try:
            import rpy2.robjects as ro
            ro.r['set.seed'](int(seed))
        except Exception:
            pass

    # SpatialGlue / other libs
    try:
        fix_seed(seed)
    except Exception:
        pass

def getcolordict(adata,my_cluster,true_cluster,colordict):
    v=adata.obs[[my_cluster,true_cluster]].value_counts()
    colordict1={}
    for a in v.index:
        if a[0] not in colordict1.keys() and colordict[a[1]] not in colordict1.values():
            colordict1[a[0]]=colordict[a[1]]
    for a in adata.obs[my_cluster].unique():
        if a not in colordict1.keys():
            print(a)
            for b in colordict.values():
                if b not in colordict1.values():
                    colordict1[a]=b
    return colordict1