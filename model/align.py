#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid Spatial Alignment Script (Final Version)

Workflow:
1.  **Spatial Preprocessing**: 
    a. Backup original coordinates, create a set of coordinates for alignment.
    b. (Stretching) Scale X and Y axes of alignment coordinates independently to [0,1], unifying the aspect ratio.
    c. (Centering) Translate the centroid of the alignment coordinates to the origin.
2.  **Anchor Identification**:
    a. (Morphology) Calculate morphological features of cell clusters on the alignment coordinates.
    b. (Matching) Find the most morphologically similar cell clusters as anchor clusters.
3.  **Point-to-Point Alignment**:
    a. (CPD) Use the CPD algorithm within anchor clusters to perform robust point-to-point matching on the alignment coordinates.
4.  **Non-Anchor Alignment**:
    a. (Geodesic Signature) Build a spatial graph on the alignment coordinates and calculate the geodesic distance signature from non-anchors to anchors.
    b. (OT) Use Optimal Transport (OT) to match non-anchor points with similar signatures.
5.  **Result Mapping**:
    a. (Merging) Merge the transport plans of anchor and non-anchor points.
    b. (Interpolation) Based on the transport plan, map the target data onto the **original coordinates** of the source data.
"""

import os
import scanpy as sc
import numpy as np
import pandas as pd
import logging
import scipy
import ot
from anndata import AnnData
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import kneighbors_graph
from skimage.measure import regionprops_table
from pycpd import DeformableRegistration
import matplotlib.pyplot as plt

import sys
sys.path.append('/data/pengyu/Code/DIME')

from model.utils import preprocess_rna_data, preprocess_adt_data
from SpatialGlue.utils import clustering
from scipy.optimize import linear_sum_assignment

# =============================================================================
# 1. Spatial Preprocessing Utility Functions
# =============================================================================

def stretch_spatial_coordinates(adata_list: list, spatial_key: str, key_added: str):
    """
    Independently stretches the spatial coordinates of each AnnData object 
    so that their bounding box becomes a 1x1 square.
    The result is saved in a new obsm key.
    """
    logging.warning(f"--- Performing anisotropic stretching on '{spatial_key}', result in '{key_added}'. This will alter aspect ratio. ---")
    for i, adata in enumerate(adata_list):
        coords = adata.obsm[spatial_key].copy()
        coord_min = coords.min(axis=0)
        coord_range = coords.max(axis=0) - coord_min
        coord_range[coord_range == 0] = 1
        adata.obsm[key_added] = (coords - coord_min) / coord_range
    return adata_list

def center_spatial_coordinates(adata_list: list, spatial_key: str, key_added: str):
    """
    Independently centers the spatial coordinates of each AnnData object to the origin (0, 0).
    The result is saved in a new obsm key.
    """
    logging.info(f"--- Performing independent centering on '{spatial_key}', result in '{key_added}'. ---")
    for i, adata in enumerate(adata_list):
        coords = adata.obsm[spatial_key].copy()
        centroid = coords.mean(axis=0)
        adata.obsm[key_added] = coords - centroid
    return adata_list

# =============================================================================
# 2. Core Alignment Algorithm Utility Functions (Adapted for spatial_key)
# =============================================================================

def get_morphological_features(adata: AnnData, cluster_key: str, spatial_key: str) -> pd.DataFrame:
    """
    [MODIFIED]
    Calculates morphological features AND spatial centroid for each cluster 
    using specified coordinates.
    """
    
    # ===================================================================
    # == 1. Morphological Features (Same as original code) ==
    # ===================================================================
    coords = adata.obsm[spatial_key]
    coords_range = coords.max(axis=0) - coords.min(axis=0)
    coords_range[coords_range == 0] = 1
    coords_normalized = (coords - coords.min(axis=0)) / coords_range
    grid_coords = (coords_normalized * 10).astype(int) 
    max_coords = grid_coords.max(axis=0)
    image = np.zeros((max_coords[1] + 2, max_coords[0] + 2), dtype=np.int32)

    if not pd.api.types.is_categorical_dtype(adata.obs[cluster_key]):
        adata.obs[cluster_key] = adata.obs[cluster_key].astype('category')
    cluster_map = {label: i + 1 for i, label in enumerate(adata.obs[cluster_key].cat.categories)}
    numeric_labels = adata.obs[cluster_key].map(cluster_map).values
    image[grid_coords[:, 1], grid_coords[:, 0]] = numeric_labels

    if np.all(image == 0): return pd.DataFrame()

    props = regionprops_table(image, properties=('label', 'area', 'solidity', 'eccentricity', 'perimeter', 
                                                 'major_axis_length', 'minor_axis_length', 'orientation', 
                                                 'extent', 'filled_area', 'convex_area'))
    df = pd.DataFrame(props).set_index('label')
    df['aspect_ratio'] = df['major_axis_length'] / (df['minor_axis_length'] + 1e-8)
    df['compactness'] = (df['perimeter'] ** 2) / (4 * np.pi * df['area'] + 1e-8)
    df['convexity'] = df['convex_area'] / (df['area'] + 1e-8)
    
    # Up to this point, df contains all morphological features
    
    reverse_map = {v: k for k, v in cluster_map.items()}
    df.index = df.index.map(reverse_map)
    
    # ===================================================================
    # == 2. [NEW CODE]: Calculate Spatial Centroid ==
    # ===================================================================
    
    # We calculate the centroid directly on the 'spatial_key' (e.g., "spatial_aligned") coordinates
    # to obtain high-precision position, rather than on the low-resolution image
    
    logging.info(f"       - Calculating cluster centroids from '{spatial_key}'...")
    
    centroids = []
    # Iterate through all clusters recognized by regionprops (df.index)
    for cluster_name in df.index:
        # Find all points belonging to this cluster
        mask = (adata.obs[cluster_key] == cluster_name)
        
        # Get the coordinates of these points in 'spatial_key'
        cluster_coords = adata.obsm[spatial_key][mask]
        
        if cluster_coords.shape[0] > 0:
            # Calculate the mean of coordinates, i.e., the centroid
            centroid = cluster_coords.mean(axis=0)
            centroids.append({
                'cluster': cluster_name, 
                'centroid_x': centroid[0], 
                'centroid_y': centroid[1]
            })
        else:
            # Should theoretically not happen, as df.index is based on clusters with points
            centroids.append({
                'cluster': cluster_name, 
                'centroid_x': np.nan, 
                'centroid_y': np.nan
            })

    # Convert the centroid list to a DataFrame
    centroid_df = pd.DataFrame(centroids).set_index('cluster')
    
    # Merge centroid features (centroid_x, centroid_y) into morphological features (df)
    df = df.join(centroid_df)
    df = df.dropna() # Remove any clusters where calculation might have failed

    return df

def select_anchor_clusters(morph_A: pd.DataFrame, morph_B: pd.DataFrame, max_anchors: int, distance_threshold: float) -> list:
    """Step 1: Select anchor cluster pairs based on morphological features."""
    logging.info(f"--- Step 1: Finding up to {max_anchors} anchor cluster pairs ---")
    
    if morph_A.empty or morph_B.empty:
        raise ValueError("Morphological features are empty. Cannot select anchor clusters.")
        
    common_features = morph_A.columns.intersection(morph_B.columns)
    morph_A, morph_B = morph_A[common_features], morph_B[common_features]
    
    scaler = StandardScaler()
    combined_scaled = scaler.fit_transform(pd.concat([morph_A, morph_B], axis=0))
    morph_A_scaled, morph_B_scaled = combined_scaled[:len(morph_A)], combined_scaled[len(morph_A):]
    
    dist_matrix = cdist(morph_A_scaled, morph_B_scaled, metric='euclidean')
    
    anchor_pairs = []
    temp_dist_matrix = dist_matrix.copy()

    for _ in range(max_anchors):
        if np.all(np.isinf(temp_dist_matrix)): break
        min_dist = temp_dist_matrix.min()
        if min_dist > distance_threshold:
            logging.info(f"    - Best remaining match distance {min_dist:.2f} > threshold {distance_threshold}. Stopping.")
            break

        idx_A, idx_B = np.unravel_index(np.argmin(temp_dist_matrix), temp_dist_matrix.shape)
        label_A, label_B = morph_A.index[idx_A], morph_B.index[idx_B]
        
        anchor_pairs.append({'A': label_A, 'B': label_B, 'dist': min_dist})
        logging.info(f"    - Found anchor pair {len(anchor_pairs)}: '{label_A}' <-> '{label_B}' (Distance: {min_dist:.2f})")
        
        temp_dist_matrix[idx_A, :] = np.inf
        temp_dist_matrix[:, idx_B] = np.inf

    if not anchor_pairs:
        raise ValueError("No anchor clusters found that meet the criteria.")
        
    return anchor_pairs

from scipy.optimize import linear_sum_assignment

def extract_anchor_point_pairs(
    adata_A, 
    adata_B, 
    anchor_clusters, 
    cluster_key, 
    cpd_alpha, 
    cpd_beta, 
    spatial_key: str,
    point_distance_threshold: float = np.inf,
    centroid_filter_percentile: float = 100.0
    ):
    """
    Step 2 (Hybrid): Use CPD + Linear Assignment.
    [MODIFIED]: Added [Pre-filtering] functionality to remove points far from the centroid before CPD.
    """
    logging.info(f"--- Step 2 (CPD + Linear Assignment) on '{spatial_key}': Extracting one-to-one anchor pairs ---")
    
    all_anchor_src_indices = []
    all_anchor_tar_indices = []

    for pair in anchor_clusters:
        mask_A = (adata_A.obs[cluster_key] == pair['A'])
        mask_B = (adata_B.obs[cluster_key] == pair['B'])
        
        global_indices_A = np.where(mask_A)[0]
        global_indices_B = np.where(mask_B)[0]

        coords_A_orig = adata_A.obsm[spatial_key][global_indices_A]
        coords_B_orig = adata_B.obsm[spatial_key][global_indices_B]

        if len(coords_A_orig) == 0 or len(coords_B_orig) == 0:
            continue
        
        # ===============================================================
        # == [NEW CODE BLOCK]: (Pre-filtering) Remove outliers based on distance to centroid ==
        # ===============================================================
        
        coords_A_final = coords_A_orig
        global_indices_A_final = global_indices_A
        coords_B_final = coords_B_orig
        global_indices_B_final = global_indices_B

        # Execute filtering only if the set percentile is less than 100
        if centroid_filter_percentile < 100.0 and centroid_filter_percentile > 0:
            logging.info(f"       - Pre-filtering clusters to {centroid_filter_percentile}th percentile...")
            
            # Filter A
            if len(coords_A_orig) > 1:
                centroid_A = coords_A_orig.mean(axis=0)
                distances_A = np.linalg.norm(coords_A_orig - centroid_A, axis=1)
                # Find the distance threshold corresponding to the percentile
                threshold_A = np.percentile(distances_A, centroid_filter_percentile)
                mask_A_filtered = (distances_A <= threshold_A)
                
                coords_A_final = coords_A_orig[mask_A_filtered]
                global_indices_A_final = global_indices_A[mask_A_filtered]
                logging.info(f"         - Cluster A ({pair['A']}): Kept {len(coords_A_final)} / {len(coords_A_orig)} points.")
            
            # Filter B
            if len(coords_B_orig) > 1:
                centroid_B = coords_B_orig.mean(axis=0)
                distances_B = np.linalg.norm(coords_B_orig - centroid_B, axis=1)
                threshold_B = np.percentile(distances_B, centroid_filter_percentile)
                mask_B_filtered = (distances_B <= threshold_B)
                
                coords_B_final = coords_B_orig[mask_B_filtered]
                global_indices_B_final = global_indices_B[mask_B_filtered]
                logging.info(f"         - Cluster B ({pair['B']}): Kept {len(coords_B_final)} / {len(coords_B_orig)} points.")

        # ===============================================================
        # == [MODIFICATION]: All subsequent code uses the _final variables ==
        # ===============================================================

        if len(coords_A_final) == 0 or len(coords_B_final) == 0:
            logging.warning("       - Pre-filtering left no points in one cluster. Skipping pair.")
            continue
            
        # 1. Determine Source and Target, using filtered points
        if len(coords_A_final) >= len(coords_B_final):
            coords_src, coords_tar = coords_A_final, coords_B_final
            global_indices_src, global_indices_tar = global_indices_A_final, global_indices_B_final
            src_is_A = True
        else:
            coords_src, coords_tar = coords_B_final, coords_A_final
            global_indices_src, global_indices_tar = global_indices_B_final, global_indices_A_final
            src_is_A = False
        
        n_src, n_tar = len(coords_src), len(coords_tar)
        logging.info(f"       - Matching {n_tar} target points against {n_src} source points (after pre-filtering).")

        # 2. Run CPD, Y=Source (larger), X=Target (smaller)
        reg = DeformableRegistration(**{'X': coords_tar, 'Y': coords_src, 'alpha': cpd_alpha, 'beta': cpd_beta})
        reg.register()
        prob_matrix = reg.P 
        cost_matrix = -prob_matrix
        
        # 3. Solve the Linear Assignment Problem
        src_local_indices, tar_local_indices = linear_sum_assignment(cost_matrix)
        
        # 4. Get the global indices of the matched point pairs
        matched_global_src = global_indices_src[src_local_indices]
        matched_global_tar = global_indices_tar[tar_local_indices]
        
        # ===============================================================
        # == (Post-filtering): Filter matched pairs based on [Absolute Spatial Distance] ==
        # ===============================================================
        
        # 4a. Get the coordinates of the matched point pairs
        matched_coords_src = coords_src[src_local_indices]
        matched_coords_tar = coords_tar[tar_local_indices]
        
        # 4b. Calculate the Euclidean distance between them
        distances = np.linalg.norm(matched_coords_src - matched_coords_tar, axis=1)
        
        # 4c. Create a mask, keeping only pairs below the threshold
        valid_matches_mask = (distances <= point_distance_threshold)
        
        num_before = len(matched_global_src)
        
        # 4d. Filter global indices
        filtered_global_src = matched_global_src[valid_matches_mask]
        filtered_global_tar = matched_global_tar[valid_matches_mask]
        
        num_after = len(filtered_global_src)
        
        if num_before > num_after:
            logging.info(f"       - (Post-filter) Filtered out {num_before - num_after} pairs (distance > {point_distance_threshold:.2f}). Kept {num_after} pairs.")
        
        # 5. Save results according to the original order (A, B)
        if src_is_A:
            all_anchor_src_indices.extend(filtered_global_src)
            all_anchor_tar_indices.extend(filtered_global_tar)
        else:
            all_anchor_src_indices.extend(filtered_global_tar)
            all_anchor_tar_indices.extend(filtered_global_src)

    logging.info(f"       - Extracted a total of {len(all_anchor_src_indices)} unique one-to-one anchor pairs after all filtering.")
    return np.array(all_anchor_src_indices), np.array(all_anchor_tar_indices)

def align_non_anchor_points(adata_A, adata_B, anchor_src_indices, anchor_tar_indices, n_neighbors, reg, spatial_key: str):
    """Step 3: Align non-anchor points using OT on geodesic distance signatures."""
    logging.info(f"--- Step 3 on '{spatial_key}': Aligning non-anchor regions ---")
    logging.info("    - Calculating geodesic distances...")
    graph_A = kneighbors_graph(adata_A.obsm[spatial_key], n_neighbors=n_neighbors, mode='distance')
    dist_matrix_A = shortest_path(csgraph=graph_A, directed=False)
    if np.isinf(dist_matrix_A).any():
        logging.warning("    - Warning: Source spatial graph is disconnected. Filling inf with max*2.")
        dist_matrix_A[np.isinf(dist_matrix_A)] = dist_matrix_A[~np.isinf(dist_matrix_A)].max() * 2
    graph_B = kneighbors_graph(adata_B.obsm[spatial_key], n_neighbors=n_neighbors, mode='distance')
    dist_matrix_B = shortest_path(csgraph=graph_B, directed=False)
    if np.isinf(dist_matrix_B).any():
        logging.warning("    - Warning: Target spatial graph is disconnected. Filling inf with max*2.")
        dist_matrix_B[np.isinf(dist_matrix_B)] = dist_matrix_B[~np.isinf(dist_matrix_B)].max() * 2
    src_mask = np.ones(adata_A.n_obs, dtype=bool); src_mask[anchor_src_indices] = False
    src_low_indices = np.where(src_mask)[0]
    tar_mask = np.ones(adata_B.n_obs, dtype=bool); tar_mask[anchor_tar_indices] = False
    tar_low_indices = np.where(tar_mask)[0]
    if len(src_low_indices) == 0 or len(tar_low_indices) == 0:
        logging.info("    - No non-anchor points to align.")
        return None, src_mask, tar_mask
    if len(anchor_src_indices) == 0:
        raise ValueError("No anchor points found to build geodesic signatures.")
    F_src_raw = dist_matrix_A[np.ix_(src_low_indices, anchor_src_indices)]
    F_tar_raw = dist_matrix_B[np.ix_(tar_low_indices, anchor_tar_indices)]
    logging.info("    - Normalizing distance signatures...")
    F_src = F_src_raw / (F_src_raw.sum(axis=1, keepdims=True) + 1e-9)
    F_tar = F_tar_raw / (F_tar_raw.sum(axis=1, keepdims=True) + 1e-9)
    M_low = cdist(F_src, F_tar, metric='euclidean')
    M_low /= (M_low.max() + 1e-9)
    logging.info(f"    - Solving OT for {len(src_low_indices)} vs {len(tar_low_indices)} non-anchor points...")
    p_low = ot.unif(F_src.shape[0])
    q_low = ot.unif(F_tar.shape[0])
    # t_low = ot.unbalanced.sinkhorn_unbalanced(p_low, q_low, M_low, reg=reg, reg_m=1.0)
    t_low = ot.sinkhorn(p_low, q_low, M_low, reg=reg)
    return t_low, src_mask, tar_mask

def merge_transport_plans(adata_A, adata_B, anchor_src_indices, anchor_tar_indices, t_low, src_low_mask, tar_low_mask):
    """Step 4: Merge the anchor and non-anchor transport plans into a final matrix."""
    logging.info("--- Step 4: Merging transport plans ---")
    merged_plan = np.zeros((adata_A.n_obs, adata_B.n_obs), dtype=np.float32)
    
    # Anchor part: Hard assignment for high-confidence pairs
    if len(anchor_src_indices) > 0:
        merged_plan[anchor_src_indices, anchor_tar_indices] = 1.0 
    
    # Non-anchor part: Soft assignment from OT
    if t_low is not None:
        low_conf_src_indices = np.where(src_low_mask)[0]
        low_conf_tar_indices = np.where(tar_low_mask)[0]
        
        if scipy.sparse.issparse(t_low):
            merged_plan[np.ix_(low_conf_src_indices, low_conf_tar_indices)] = t_low.toarray()
        else:
            merged_plan[np.ix_(low_conf_src_indices, low_conf_tar_indices)] = t_low

    return merged_plan

def plot_anchor_pair_alignment_flexible(adata_A, adata_B, indices_A, indices_B, save_path, spatial_key):
    """Plots the alignment of anchor point pairs on specified coordinates."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(adata_A.obsm[spatial_key][:, 0], adata_A.obsm[spatial_key][:, 1], c='lightblue', s=10, label='Source (RNA)')
    ax.scatter(adata_B.obsm[spatial_key][:, 0], adata_B.obsm[spatial_key][:, 1], c='lightcoral', s=10, label='Target (ADT)')
    
    coords_A = adata_A.obsm[spatial_key][indices_A]
    coords_B = adata_B.obsm[spatial_key][indices_B]
    
    ax.scatter(coords_A[:, 0], coords_A[:, 1], c='blue', s=25, label='Source Anchors')
    ax.scatter(coords_B[:, 0], coords_B[:, 1], c='red', s=25, label='Target Anchors')

    for i in range(len(coords_A)):
        ax.plot([coords_A[i, 0], coords_B[i, 0]], [coords_A[i, 1], coords_B[i, 1]], 'k-', lw=0.5, alpha=0.6)
        
    ax.set_title(f"Anchor Point Pair Alignment (on '{spatial_key}')")
    ax.legend()
    ax.set_aspect('equal', 'box')
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    logging.info(f"Anchor pair alignment plot saved to {save_path}")

# =============================================================================
# 3. Core Alignment Algorithm Main Function
# =============================================================================

def calculate_hybrid_transport_plan(
    rna_adata: AnnData,
    adt_adata: AnnData,
    pre_cluster_key: str = 'pre_cluster',
    spatial_key: str = 'spatial',
    max_anchors: int = 1,
    distance_threshold: float = 2.5,
    cpd_alpha: float = 0.7,
    cpd_beta: float = 2,
    point_distance_threshold: float = np.inf,
    centroid_filter_percentile: float = 100.0, # <-- [NEW]
    non_anchor_neighbors: int = 7,
    non_anchor_reg: float = 0.001,
    plot_anchors_path: str = None
) -> np.ndarray:
    """Executes the complete hybrid alignment strategy on specified coordinates."""
    logging.info(f"--- Starting Hybrid Spatial Alignment Process on obsm key: '{spatial_key}' ---")
    rna_adata_processed = rna_adata.copy()
    adt_adata_processed = adt_adata.copy()
    
    try:
        # ... (Step 1 remains unchanged) ...
        morph_A = get_morphological_features(rna_adata_processed, pre_cluster_key, spatial_key=spatial_key)
        morph_B = get_morphological_features(adt_adata_processed, pre_cluster_key, spatial_key=spatial_key)
        anchor_clusters = select_anchor_clusters(morph_A, morph_B, max_anchors, distance_threshold)

        # Step 2: Extract point-to-point anchor pairs
        # [MODIFICATION] Pass new parameters
        anchor_src_indices, anchor_tar_indices = extract_anchor_point_pairs(
            rna_adata_processed, 
            adt_adata_processed, 
            anchor_clusters, 
            pre_cluster_key, 
            cpd_alpha, 
            cpd_beta, 
            spatial_key=spatial_key,
            point_distance_threshold=point_distance_threshold,
            centroid_filter_percentile=centroid_filter_percentile # <-- [NEW]
        )

        if plot_anchors_path:
            plot_anchor_pair_alignment_flexible(
                rna_adata_processed, adt_adata_processed, anchor_src_indices, anchor_tar_indices,
                save_path=plot_anchors_path, spatial_key=spatial_key
            )

        # Step 3: Align non-anchor regions using OT
        t_low, src_low_mask, tar_low_mask = align_non_anchor_points(
            rna_adata_processed, adt_adata_processed, anchor_src_indices, anchor_tar_indices, 
            n_neighbors=non_anchor_neighbors, reg=non_anchor_reg, spatial_key=spatial_key
        )

        # Step 4: Merge anchor and non-anchor plans
        final_transport_plan = merge_transport_plans(
            rna_adata_processed, adt_adata_processed, anchor_src_indices, anchor_tar_indices,
            t_low, src_low_mask, tar_low_mask
        )
        
        logging.info("--- Hybrid Spatial Alignment Process Finished Successfully ---")
        return final_transport_plan

    except Exception as e:
        logging.error(f"Alignment process failed: {str(e)}", exc_info=True)
        raise

# =============================================================================
# 4. Result Mapping and Visualization
# =============================================================================

def impute_from_plan(
    src_adata, 
    tar_adata,
    transport_plan,
    imputation_mode= 'direct'
):
    """Imputes data based on a transport plan."""
    pi = transport_plan
    new_obs = pd.DataFrame(index=src_adata.obs.index)
    new_obsm = {}
    if imputation_mode == 'direct':
        best_tar_indices = np.argmax(pi, axis=1)
        new_X = tar_adata.X[best_tar_indices, :]
        new_obs = pd.DataFrame(tar_adata.obs.iloc[best_tar_indices].values, 
                               index=src_adata.obs.index, 
                               columns=tar_adata.obs.columns)
        for key, value in tar_adata.obsm.items():
            if key != 'spatial': # Do not copy the target's spatial coordinates
                if isinstance(value, np.ndarray):
                    new_obsm[key] = value[best_tar_indices, :]
    elif imputation_mode == 'barycentric':
        mass_on_src = pi.sum(axis=1, keepdims=True)
        mass_on_src[mass_on_src == 0] = 1e-9
        weights_for_src = pi / mass_on_src
        new_X = weights_for_src @ tar_adata.X
        for key, value in tar_adata.obsm.items():
            if key != 'spatial':
                if isinstance(value, np.ndarray):
                    new_obsm[key] = weights_for_src @ value
    else:
        raise ValueError("imputation_mode must be 'direct' or 'barycentric'")

    # CRITICAL: Use the original spatial coordinates from the source adata for visualization
    new_obsm['spatial'] = src_adata.obsm['spatial']
    
    imputed_adata = AnnData(X=new_X, obs=new_obs, obsm=new_obsm, var=tar_adata.var)
    return imputed_adata

def plot_clusters(adata, labels, title, save_path):
    """Visualizes clustering results on original coordinates."""
    coords = adata.obsm['spatial']
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = adata.obs[labels].astype('category').cat.codes
    
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=15, cmap='tab20', alpha=0.9)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Original Coordinate 1')
    ax.set_ylabel('Original Coordinate 2')
    ax.set_aspect('equal', 'box')
    plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04).set_label('Cluster')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    logging.info(f"Final cluster plot saved to {save_path}")

# =============================================================================
# 5. Main Execution Function
# =============================================================================

def main():
    """Main function to run the complete, robust workflow."""
    
    # --- 1. Configuration Parameters ---
    EXP_DIR = "/data/pengyu/Code/DIME/temp"
    RNA_PATH = '/data/pengyu/Code/DIME/data/Human_Lymph_Node/s1_adata_rna.h5ad'
    ADT_PATH = '/data/pengyu/Code/DIME/data/Human_Lymph_Node/s2_adata_adt.h5ad'
    N_CLUSTERS = 7

    # RNA_PATH = '/data/pengyu/Code/SpaMosaic-reproduce/demo/data/Simulations/dataset1/replicate2/s1_adata_rna.h5ad'
    # ADT_PATH = '/data/pengyu/Code/SpaMosaic-reproduce/demo/data/Simulations/dataset1/replicate2/s3_adata_adt.h5ad'
    
    PRE_CLUSTER_KEY = 'molecular_feat'
    ALIGNED_SPATIAL_KEY = 'spatial_aligned' # Define the key for alignment coordinates

    # --- 2. Initialization ---
    os.makedirs(EXP_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(f"{EXP_DIR}/run.log", mode='w'), logging.StreamHandler()],
                        force=True)

    logging.info("--- Loading data... ---")
    rna_adata = sc.read_h5ad(RNA_PATH)
    adt_adata = sc.read_h5ad(ADT_PATH)

    # Process HLN_S2
    adt_adata.obsm['spatial'] = 2 * adt_adata.obsm['spatial'].mean(axis=0) - adt_adata.obsm['spatial']
    
    # --- 3. Spatial Preprocessing ---
    logging.info("--- Starting spatial pre-processing for alignment... ---")
    # CRITICAL: Copy original coordinates to a new key; subsequent operations use the new key
    rna_adata.obsm[ALIGNED_SPATIAL_KEY] = rna_adata.obsm['spatial'].copy()
    adt_adata.obsm[ALIGNED_SPATIAL_KEY] = adt_adata.obsm['spatial'].copy()

    # Step 1: (Use with caution) Independent stretching, addressing inconsistent aspect ratio
    rna_adata, adt_adata = stretch_spatial_coordinates([rna_adata, adt_adata], spatial_key=ALIGNED_SPATIAL_KEY, key_added=ALIGNED_SPATIAL_KEY)

    # Step 2: Independent centering, aligning the centroid to the origin
    rna_adata, adt_adata = center_spatial_coordinates([rna_adata, adt_adata], spatial_key=ALIGNED_SPATIAL_KEY, key_added=ALIGNED_SPATIAL_KEY)

    logging.info(f"--- Spatial pre-processing complete. Original coords in 'spatial', alignment coords in '{ALIGNED_SPATIAL_KEY}'. ---")

    # --- 4. Molecular Feature Preprocessing and Clustering ---
    logging.info("--- Starting molecular feature pre-processing and clustering... ---")
    preprocess_rna_data(rna_adata, favor='scanpy', n_hvg=3000, lognorm=True, scale=True, key=PRE_CLUSTER_KEY, use_dimred=True, n_comps=20)
    preprocess_adt_data(adt_adata, favor='scanpy', lognorm=True, scale=True, key=PRE_CLUSTER_KEY, use_dimred=True, n_comps=30)

    # preprocess_rna_data(rna_adata, favor='scanpy', n_hvg=None, lognorm=False, scale=True, key=PRE_CLUSTER_KEY, use_dimred=True, n_comps=30)
    # preprocess_adt_data(adt_adata, favor='scanpy', lognorm=False, scale=True, key=PRE_CLUSTER_KEY, use_dimred=True, n_comps=30)

    clustering(rna_adata, key=PRE_CLUSTER_KEY, add_key=PRE_CLUSTER_KEY, n_clusters=N_CLUSTERS, method='mclust', use_pca=False)
    clustering(adt_adata, key=PRE_CLUSTER_KEY, add_key=PRE_CLUSTER_KEY, n_clusters=N_CLUSTERS, method='mclust', use_pca=False)

    # --- 5. Run Alignment Algorithm on the "Aligned Coordinates" ---
    final_transport_plan = calculate_hybrid_transport_plan(
        rna_adata,
        adt_adata,
        pre_cluster_key=PRE_CLUSTER_KEY,
        spatial_key=ALIGNED_SPATIAL_KEY, 
        max_anchors=1, 
        distance_threshold=3.0,
        centroid_filter_percentile=90.0,
        point_distance_threshold=0.1, 
        plot_anchors_path=f"{EXP_DIR}/anchor_pair_alignment_on_aligned_space.png"
    )

    # --- 6. Apply and Visualize Results on the "Original Coordinates" ---
    if final_transport_plan is not None:
        logging.info("--- Using optimal transport plan for imputation (results will be on original coordinates) ---")
        
        # impute_from_plan internally assigns src_adata.obsm['spatial'] (original coordinates) to the new object
        aligned_tar_adata = impute_from_plan(rna_adata, adt_adata, final_transport_plan)
        
        # Perform downstream analysis on the newly generated object
        clustering(aligned_tar_adata, key=PRE_CLUSTER_KEY, add_key='final_cluster', n_clusters=N_CLUSTERS, method='mclust', use_pca=False)
        
        # plot_clusters defaults to using obsm['spatial'], thus plotting on original coordinates
        plot_clusters(aligned_tar_adata, 'final_cluster', title='Final Alignment on Original Coordinates', 
                      save_path=f"{EXP_DIR}/final_alignment_on_original_space.png")
        logging.info(f"Alignment complete! Final visualization saved to: {EXP_DIR}")


if __name__ == "__main__":
    main()