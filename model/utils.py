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
    Convert adjacency matrix to edge_index and edge_weight format for GNNs.

    Supports SciPy sparse matrices, PyTorch (sparse/dense) tensors, and NumPy arrays.

    Args:
        adj: Input adjacency matrix.

    Returns:
        Tuple of (edge_index [2, E], edge_weight [E]).
    """
    # SciPy sparse matrix
    if sp.issparse(adj):
        coo = adj.tocoo()
        row = torch.from_numpy(coo.row)
        col = torch.from_numpy(coo.col)
        edge_weight = torch.from_numpy(coo.data).float()
        edge_index = torch.stack([row, col], dim=0).long()
        return edge_index, edge_weight

    # PyTorch tensor
    elif isinstance(adj, torch.Tensor):
        if adj.is_sparse:
            coo = adj.coalesce()
            edge_index = coo.indices().long()
            edge_weight = coo.values().float()
            return edge_index, edge_weight
        else:
            indices = adj.nonzero().t()
            weights = adj[indices[0], indices[1]]
            return indices.long(), weights.float()

    # NumPy array
    elif isinstance(adj, np.ndarray):
        rows, cols = adj.nonzero()
        edge_index = torch.from_numpy(np.vstack((rows, cols))).long()
        edge_weight = torch.from_numpy(adj[rows, cols]).float()
        return edge_index, edge_weight

    else:
        raise TypeError(f"Unsupported adjacency matrix type: {type(adj)}")

def plot_anchor_pair_alignment(
    adata_A,
    adata_B,
    anchor_src_indices,
    anchor_tar_indices,
    save_path,
    title='Anchor Point Pair Alignment'
):
    """
    Visualize one-to-one anchor pair matches by drawing lines between matched anchors.
    """
    # Check anchor pair count
    num_pairs_in = len(anchor_src_indices)
    print(f"--- Generating anchor pair visualization for {num_pairs_in} pairs ---")
    if num_pairs_in == 0:
        logging.warning("No anchor pairs provided, skipping plot.")
        return

    coords_A = adata_A.obsm['spatial']
    coords_B = adata_B.obsm['spatial']

    src_anchor_coords = coords_A[anchor_src_indices]
    tar_anchor_coords = coords_B[anchor_tar_indices]

    # Compute line lengths and count short lines
    distances = np.linalg.norm(src_anchor_coords - tar_anchor_coords, axis=1)
    short_lines_threshold = 1.0
    num_short_lines = np.sum(distances < short_lines_threshold)
    print(f"  [Diagnostic] {num_short_lines}/{num_pairs_in} lines shorter than {short_lines_threshold} (may be hard to see).")
    print(f"  [Diagnostic] Mean line length: {np.mean(distances):.2f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(coords_A[:, 0], coords_A[:, 1], c='gray', s=10, alpha=0.1, label='Source Slice (All)')
    ax.scatter(coords_B[:, 0], coords_B[:, 1], c='lightgray', s=10, alpha=0.1, label='Target Slice (All)')
    ax.scatter(src_anchor_coords[:, 0], src_anchor_coords[:, 1], c='blue', s=20, alpha=0.8, label='Source Anchors', edgecolors='k', linewidth=0.5)
    ax.scatter(tar_anchor_coords[:, 0], tar_anchor_coords[:, 1], c='red', s=20, alpha=0.8, label='Target Anchors', edgecolors='k', linewidth=0.5)

    lines = []
    for i in range(len(src_anchor_coords)):
        lines.append([src_anchor_coords[i], tar_anchor_coords[i]])
    
    lc = LineCollection(lines, colors='purple', linewidths=1.5, alpha=0.9)
    ax.add_collection(lc)

    ax.set_title(title + f" ({len(lines)} pairs plotted)")
    ax.set_xlabel('Coordinate 1')
    ax.set_ylabel('Coordinate 2')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"[Saved] Anchor pair visualization to: {save_path}")

def diagnose_transport_plan(
    t_low, 
    adata_A, 
    src_low_mask, 
    adata_B, 
    tar_low_mask, 
    exp_dir,
):
    """
    Quantitative and visual diagnostics for the non-anchor transport plan t_low.
    """
    print("--- Starting diagnosis of non-anchor transport matrix t_low ---")

    # 1. Quantitative diagnostics
    
    # Check 1: Invalid values
    if np.isnan(t_low).any() or np.isinf(t_low).any():
        print("!!! Diagnosis failed: t_low contains NaN or Inf values!")
        return
    print("  [Quant Check 1/3] ... t_low has no NaN/Inf values, passed.")

    # Check 2: Match confidence distribution (confidence = max prob per source)
    confidences = np.max(t_low, axis=1)
    avg_confidence = np.mean(confidences)
    print(f"  [Quant Check 2/3] ... Mean max confidence: {avg_confidence:.4f}")
    if avg_confidence < 2.0 / t_low.shape[1]:
        print("  [Warning] Mean confidence very low, matching may be poor or uncertain.")
    
    # Plot confidence histogram
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].hist(confidences, bins=50, color='skyblue', edgecolor='black')
    ax[0].set_title('Distribution of Max Probabilities (Confidence)')
    ax[0].set_xlabel('Max Probability')
    ax[0].set_ylabel('Number of Source Points')
    ax[0].axvline(avg_confidence, color='r', linestyle='--', label=f'Mean: {avg_confidence:.3f}')
    ax[0].legend()

    # Check 3: Mapping entropy (higher = more dispersed / uncertain)
    row_entropy = entropy(t_low + 1e-9, axis=1)
    avg_entropy = np.mean(row_entropy)
    print(f"  [Quant Check 3/3] ... Mean mapping entropy: {avg_entropy:.4f}")

    ax[1].hist(row_entropy, bins=50, color='salmon', edgecolor='black')
    ax[1].set_title('Distribution of Mapping Entropy')
    ax[1].set_xlabel('Entropy')
    ax[1].set_ylabel('Number of Source Points')
    ax[1].axvline(avg_entropy, color='r', linestyle='--', label=f'Mean: {avg_entropy:.3f}')
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(f"{exp_dir}/t_low_quantitative_diagnosis.png", dpi=200)
    plt.close(fig)
    print(f"  [Saved] Quantitative diagnosis plots saved.")

    # 2. Visual diagnostics

    # Vis 1: Spatial distribution of alignment confidence on source slice
    fig_spatial, ax_spatial = plt.subplots(figsize=(6, 6))
    coords_A = adata_A.obsm['spatial']
    src_low_indices = np.where(src_low_mask)[0]
    
    ax_spatial.scatter(coords_A[:, 0], coords_A[:, 1], c='lightgray', s=10, label='Anchors')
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
    print(f"  [Saved] Confidence spatial map saved.")

    # Vis 2: Sorted transport plan heatmap (diagonal structure = good spatial locality)
    fig_heatmap, ax_heatmap = plt.subplots(figsize=(8, 8))
    
    src_coords_low = adata_A.obsm['spatial'][src_low_mask]
    tar_coords_low = adata_B.obsm['spatial'][tar_low_mask]
    
    src_order = np.argsort(src_coords_low[:, 1])
    tar_order = np.argsort(tar_coords_low[:, 1])
    
    t_low_sorted = t_low[src_order, :][:, tar_order]

    im = ax_heatmap.imshow(t_low_sorted, cmap='hot', aspect='auto', 
                           norm=mcolors.PowerNorm(gamma=0.25))
    ax_heatmap.set_title('Sorted Transport Plan Heatmap (Non-Anchors)')
    ax_heatmap.set_xlabel('Sorted Target Points')
    ax_heatmap.set_ylabel('Sorted Source Points')
    fig_heatmap.colorbar(im, ax=ax_heatmap)
    fig_heatmap.savefig(f"{exp_dir}/t_low_sorted_heatmap.png", dpi=200)
    plt.close(fig_heatmap)
    print(f"  [Saved] Sorted heatmap saved.")
    print("--- Diagnosis complete ---")

def mclust_R(adata, num_cluster=None, modelNames='EEE', key='X_SpatialGlue', add_key='X_SpatialGlue', random_seed=2020):
    """
    Clustering using the mclust algorithm. Auto-determines optimal clusters if num_cluster is None.

    Parameters:
    -----------
    adata : AnnData
        Data object containing feature representations
    num_cluster : int or None
        Number of clusters. If None, mclust auto-determines via BIC.
    modelNames : str or None
        mclust model name. If None, all available models are tested.
    key : str
        Key for feature representation (in adata.obsm)
    add_key : str
        Key for saving clustering results (in adata.obs)
    random_seed : int
        Random seed

    Returns:
    --------
    adata : AnnData
        Data object with added clustering results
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
        
        if num_cluster is None:
            print(" `num_cluster` is None. Mclust auto-determining optimal clusters via BIC...")
            res = rmclust(data_r, modelNames=modelNames)
        else:
            print(f" Mclust forced to find {num_cluster} clusters...")
            res = rmclust(data_r, G=num_cluster, modelNames=modelNames)
        
        mclust_res = np.array(res.rx2('classification'))
        
        adata.obs[add_key] = mclust_res
        adata.obs[add_key] = adata.obs[add_key].astype('int')
        adata.obs[add_key] = adata.obs[add_key].astype('category')
        
        found_clusters = len(np.unique(mclust_res))
        if num_cluster is None:
            print(f"   Mclust auto-selected {found_clusters} clusters (BIC-based).")
        
        print(f"   Mclust clustering complete, {found_clusters} clusters saved to '{add_key}'")
        return adata
        
    except Exception as e:
        print(f"mclust clustering error: {e}")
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
        use_dimred=True
    ):
    """
    Preprocess RNA data with optional dimensionality reduction.

    Args:
        use_dimred: If True, run PCA/LSI. If False, skip dimred and store processed features in .obsm[key].
    """
    print(f"--- Processing RNA data (favor='{favor}') ---")
    
    if favor=='scanpy':
        sc.pp.filter_genes(rna_ad, min_cells=10)
        
        if n_hvg:
            print(f"  - Selecting {n_hvg} HVGs...")
            sc.pp.highly_variable_genes(rna_ad, flavor="seurat_v3", n_top_genes=n_hvg)
            rna_ad_proc = rna_ad[:, rna_ad.var.highly_variable].copy()
        else:
            rna_ad_proc = rna_ad.copy()

        if lognorm:
            print("  - Log-normalizing...")
            sc.pp.normalize_total(rna_ad_proc, target_sum=1e4)
            sc.pp.log1p(rna_ad_proc)
        if scale: 
            print("  - Z-score scaling...")
            sc.pp.scale(rna_ad_proc)
        
        if use_dimred:
            print(f"  - Running PCA (n_comps={n_comps})...")
            sc.pp.pca(rna_ad_proc, n_comps=min(n_comps, rna_ad_proc.n_vars-1))
            rna_ad.obsm[key] = rna_ad_proc.obsm['X_pca']
        else:
            print(f"  - Skipping dimred, using processed feature matrix.")
            rna_ad.obsm[key] = rna_ad_proc.X.copy()

    else:
        n_hvg = n_hvg if n_hvg else rna_ad.shape[1]
        print(f"  - Selecting {n_hvg} HVGs...")
        sc.pp.highly_variable_genes(rna_ad, flavor='seurat_v3', n_top_genes=n_hvg)
        rna_ad_hvg = rna_ad[:, rna_ad.var.highly_variable]

        if use_dimred:
            print(f"  - Running LSI (n_comps={n_comps})...")
            transformer = lsiTransformer(
                n_components=n_comps, drop_first=False, log=True, norm=True, 
                z_score=True, tfidf=False, svd=True, pcaAlgo='arpack'
            )
            rna_ad.obsm[key] = transformer.fit_transform(rna_ad_hvg).values
        else:
            print(f"  - Skipping dimred, using log-normalized HVG matrix.")
            rna_ad_proc = rna_ad_hvg.copy()
            sc.pp.normalize_total(rna_ad_proc, target_sum=1e4)
            sc.pp.log1p(rna_ad_proc)
            if scale:
                sc.pp.scale(rna_ad_proc)
            rna_ad.obsm[key] = rna_ad_proc.X.copy()
    
    print(f"--- RNA processing complete. Results in .obsm['{key}'] ---")
    
    if n_hvg and return_hvf:
        return rna_ad.var.query('highly_variable').index.to_numpy(), np.where(rna_ad.var['highly_variable'])[0]

def preprocess_adt_data(
        adt_ad, favor='clr', lognorm=True, scale=False, 
        n_comps=50, key='dimred_bc',
        use_dimred=True
    ):
    """
    Preprocess ADT data with optional PCA dimensionality reduction.

    Args:
        use_dimred: If True, run PCA. If False, skip dimred and store features in .obsm[key].
    """
    print(f"--- Processing ADT data (favor='{favor}') ---")
    adt_ad_proc = adt_ad.copy()

    if favor=='clr':
        print("  - CLR normalizing...")
        adt_ad_proc = clr_normalize(adt_ad_proc)
    else:
        if lognorm:
            print("  - Log-normalizing...")
            sc.pp.normalize_total(adt_ad_proc, target_sum=1e4)
            sc.pp.log1p(adt_ad_proc)
        if scale: 
            print("  - Z-score scaling...")
            sc.pp.scale(adt_ad_proc)
            
    if use_dimred:
        print(f"  - Running PCA (n_comps={n_comps})...")
        sc.pp.pca(adt_ad_proc, n_comps=min(n_comps, adt_ad_proc.n_vars-1))
        adt_ad.obsm[key] = adt_ad_proc.obsm['X_pca']
    else:
        print(f"  - Skipping dimred, using processed feature matrix.")
        adt_ad.obsm[key] = adt_ad_proc.X.copy()
        
    print(f"--- ADT processing complete. Results in .obsm['{key}'] ---")

def preprocess_atac_data(
        atac_ad, n_hvg: int = 3000, n_comps: int = 50, key: str = 'dimred_bc', use_dimred: bool = True
    ):
    """
    Preprocess ATAC data (TF-IDF pipeline) with optional PCA.
    """
    print("--- Processing ATAC data ---")
    
    if n_hvg:
        print(f"  - Selecting {n_hvg} HVGs...")
        sc.pp.highly_variable_genes(atac_ad, flavor="seurat_v3", n_top_genes=n_hvg)
        atac_ad_proc = atac_ad[:, atac_ad.var.highly_variable].copy()
    else:
        atac_ad_proc = atac_ad.copy()

    ac.pp.tfidf(atac_ad_proc, scale_factor=1e4)

    print("  - Library size normalization...")
    sc.pp.normalize_per_cell(atac_ad_proc, counts_per_cell_after=1e4)

    print("  - Log1p transform...")
    sc.pp.log1p(atac_ad_proc)

    sc.pp.scale(atac_ad_proc)

    if use_dimred:
        print(f"  - Running PCA (n_comps={n_comps})...")
        sc.pp.pca(atac_ad_proc, n_comps=min(n_comps, atac_ad_proc.n_vars-1))
        atac_ad.obsm[key] = atac_ad_proc.obsm['X_pca']
    else:
        print(f"  - Skipping dimred, using processed feature matrix.")
        if sp.issparse(atac_ad_proc.X):
            atac_ad.obsm[key] = atac_ad_proc.X.toarray()
        else:
            atac_ad.obsm[key] = atac_ad_proc.X.copy()
                
    print(f"--- ATAC processing complete. Results in .obsm['{key}'] ---")

def calculate_ari_score(adata, key, anno='lab_lynn'):
    """
    Fixed ARI score calculation with missing value handling.
    """
    print(f"\n7. Calculating ARI score for {key} vs {anno}...")
    
    if key not in adata.obs.columns:
        print(f"   Error: Column '{key}' not found in adata.obs")
        return None
    if anno not in adata.obs.columns:
        print(f"   Error: Column '{anno}' not found in adata.obs")
        return None
    
    true_labels = adata.obs[anno].copy()
    pred_labels = adata.obs[key].copy()
    
    if len(true_labels) != len(pred_labels):
        print(f"   Error: Length mismatch - {anno}: {len(true_labels)}, {key}: {len(pred_labels)}")
        return None
    
    valid_mask = (~pd.isna(true_labels)) & (~pd.isna(pred_labels))
    true_labels_clean = true_labels[valid_mask]
    pred_labels_clean = pred_labels[valid_mask]
    
    if len(true_labels_clean) == 0:
        print("   Error: No valid data after removing missing values")
        return None
    
    le_true = LabelEncoder()
    le_pred = LabelEncoder()
    
    true_encoded = le_true.fit_transform(true_labels_clean.astype(str))
    pred_encoded = le_pred.fit_transform(pred_labels_clean.astype(str))
    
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
    Set all common random seeds and env vars for reproducibility.
    Recommended: call once after kernel start and again before each training run.
    """
    import os, random, numpy as np, torch
    # Env vars (control BLAS/OMP threads to reduce nondeterminism)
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

    # R seed (mclust) via rpy2, ignore if unavailable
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