import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from tqdm import tqdm
import numpy as np
import random
from torch_geometric.nn import GCNConv
# from model.align import calculate_hybrid_transport_plan
from model.align import calculate_hybrid_transport_plan, stretch_spatial_coordinates, center_spatial_coordinates
from model.utils import convert_adj_to_edge_index

# ------------- Loss Definitions ---------------
def intra_modal_contrastive_loss(z, edge_index, edge_weight, temperature=0.1):
    """
    Calculates the intra-modal contrastive loss (updated to handle edge_index format).
    Objective: Neighbors in the graph should be closer in the latent space.

    Args:
        z (torch.Tensor): Latent representation of nodes [N, D]
        edge_index (torch.Tensor): Edge indices of the graph [2, E]
        edge_weight (torch.Tensor): Edge weights of the graph [E]
        temperature (float): Temperature parameter for InfoNCE loss

    Returns:
        torch.Tensor: Calculated loss value
    """
    num_nodes = z.shape[0]
    device = z.device
    
    # L2 normalization
    z = F.normalize(z, p=2, dim=1)
    
    # --- Reconstruct the weighted adjacency matrix from edge_index and edge_weight ---
    # 1. Create a sparse COO tensor
    adj_sparse = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes))
    # 2. Convert to a dense matrix
    adj_dense = adj_sparse.to_dense()
    # ----------------------------------------------------
    
    # Handle diagonal (a node is not its own positive sample)
    adj_dense.fill_diagonal_(0)
    
    # Normalize adjacency matrix as soft labels
    soft_labels = adj_dense / adj_dense.sum(dim=1, keepdim=True).clamp(min=1e-8)
    
    # Calculate similarity between all pairs of nodes
    logits = torch.matmul(z, z.T) / temperature
    
    # Calculate log_softmax
    log_prob = F.log_softmax(logits, dim=1)
    
    # Calculate cross-entropy loss
    loss = -torch.sum(soft_labels * log_prob, dim=1)
    
    # Filter out isolated nodes with no neighbors
    valid_nodes_mask = adj_dense.sum(dim=1) > 0
    if valid_nodes_mask.sum() > 0:
        loss = loss[valid_nodes_mask].mean()
    else:
        loss = torch.tensor(0.0, device=device)

    return loss

def create_translated_adjacencies(adj_f1, adj_f2, transport_plan):
    """
    Translates the feature adjacency matrices of two modalities based on the optimal transport plan.

    Args:
        adj_f1 (torch.Tensor): Feature adjacency matrix of modality 1, sparse tensor, size (N1, N1).
        adj_f2 (torch.Tensor): Feature adjacency matrix of modality 2, sparse tensor, size (N2, N2).
        transport_plan (scipy.sparse matrix or np.ndarray): Optimal transport plan matrix, size (N1, N2).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing two tensors:
            - adj_f1_map (torch.Tensor): New adjacency matrix for adj_f1 translated to modality 2 space (size N2 x N2).
            - adj_f2_map (torch.Tensor): New adjacency matrix for adj_f2 translated to modality 1 space (size N1 x N1).
    """
    # Infer device and dimensions from input adjacency matrices
    device = adj_f1.device
    N1, N2 = adj_f1.shape[0], adj_f2.shape[0]

    # Handle sparse matrices: convert to dense array
    if hasattr(transport_plan, 'toarray'):
        transport_plan_dense = transport_plan.toarray()
    else:
        transport_plan_dense = transport_plan

    # --- Internal helper function for single adjacency matrix translation ---
    def _translate_single_adj(adj_source_sparse, mapping, new_size):
        """Translates a single sparse adjacency matrix based on a hard mapping."""
        # Convert numpy mapping array to Tensor
        mapping_tensor = torch.tensor(mapping, dtype=torch.long, device=device)
        
        # Get edge indices and values
        adj_source_sparse = adj_source_sparse.coalesce()
        edge_indices = adj_source_sparse.indices()
        edge_values = adj_source_sparse.values()
        
        # Get the original source and destination nodes
        src_nodes, dst_nodes = edge_indices[0, :], edge_indices[1, :]
        
        # Translate node indices
        new_src_nodes = mapping_tensor[src_nodes]
        new_dst_nodes = mapping_tensor[dst_nodes]
        
        # Build the new sparse matrix
        new_edge_indices = torch.stack([new_src_nodes, new_dst_nodes], dim=0)
        new_adj_sparse = torch.sparse_coo_tensor(new_edge_indices, edge_values, new_size).coalesce()
        return new_adj_sparse

    # 1. Generate hard assignment mappings from the OT plan
    # mapping_1_to_2: For each node in modality 1, find its highest probability correspondence in modality 2
    mapping_1_to_2 = np.argmax(transport_plan_dense, axis=1)
    # mapping_2_to_1: For each node in modality 2, find its highest probability correspondence in modality 1
    mapping_2_to_1 = np.argmax(transport_plan_dense.T, axis=1)

    # 2. Translate adj_f1 to fit modality 2's space
    adj_f1_map = _translate_single_adj(adj_f1, mapping_1_to_2, (N2, N2))
    
    # 3. Translate adj_f2 to fit modality 1's space
    adj_f2_map = _translate_single_adj(adj_f2, mapping_2_to_1, (N1, N1))

    return adj_f1_map, adj_f2_map

def create_translated_features(
    features1: np.ndarray or torch.Tensor,
    features2: np.ndarray or torch.Tensor,
    transport_plan: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(features1, torch.Tensor):
        device = features1.device
    elif isinstance(features2, torch.Tensor):
        device = features2.device
    else:
        device = torch.device('cpu')

    t_features1 = torch.as_tensor(features1, dtype=torch.float, device=device)
    t_features2 = torch.as_tensor(features2, dtype=torch.float, device=device)

    if hasattr(transport_plan, 'toarray'):
        transport_plan = transport_plan.toarray()
    t_transport_plan = torch.as_tensor(transport_plan, dtype=torch.float, device=device)

    # Determine the mapping from 2 to 1 (source to target)
    mapping_2_to_1 = torch.argmax(t_transport_plan, dim=1) 
    # Determine the mapping from 1 to 2 (target to source) - should be argmax over columns for consistency, 
    # but the original code seems to be transposed, so we keep the argmax over rows of the transpose
    mapping_1_to_2 = torch.argmax(t_transport_plan.T, dim=1) # Note: this is correct for 1 -> 2 using argmax(T)

    # Map features2 to the space of features1 (N1 x D)
    f2_map = t_features2[mapping_2_to_1, :]
    # Map features1 to the space of features2 (N2 x D)
    f1_map = t_features1[mapping_1_to_2, :]

    return f1_map, f2_map

# ------------- Network Components ---------------
class GCN_Encoder(nn.Module):
    def __init__(self, in_feat, out_feat, hidden_dims=[64], dropout=0.1):
        super(GCN_Encoder, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        
        dims = [in_feat] + hidden_dims
        for i in range(len(dims) - 1):
            self.convs.append(GCNConv(dims[i], dims[i+1]))
        
        # Last layer
        self.convs.append(GCNConv(dims[-1], out_feat))

    def forward(self, x, edge_index, edge_weight=None):
        for i, conv in enumerate(self.convs):
            # GCNConv automatically handles normalization and self-loops
            x = conv(x, edge_index, edge_weight=edge_weight)
            
            # The last layer usually omits activation and dropout
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class GCN_Decoder(GCN_Encoder):
    """Decoder has symmetric structure to the encoder, can inherit."""
    pass

class MLP_Decoder(Module):
    """MLP decoder, adapts to different batch sizes, does not rely on graph structure"""

    def __init__(self, in_feat, out_feat, hidden_dims=[128, 64], dropout=0.1):
        super(MLP_Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.dropout = dropout

        # Build multi-layer MLP structure
        dims = [in_feat] + hidden_dims + [out_feat]
        for i in range(len(dims) - 1):
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))
        
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.layers:
            torch.nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)

    def forward(self, feat, adj=None):
        """
        Forward pass, adj parameter is kept for interface compatibility but not used

        Args:
            feat: Input features [N, D] or [B, N, D]
            adj: Adjacency matrix (kept for compatibility, not actually used)

        Returns:
            Reconstructed features, same dimension as input
        """
        x = feat
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            # Apply activation and dropout for all but the last layer
            if i < len(self.layers) - 1:
                x = F.silu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x


class AttentionLayer(Module):
    """Intra-modal attention, used to fuse embeddings from two graphs (e.g., spatial and feature graphs)."""
    def __init__(self, in_feat, out_feat):
        super(AttentionLayer, self).__init__()
        self.w_omega = Parameter(torch.FloatTensor(in_feat, out_feat))
        self.u_omega = Parameter(torch.FloatTensor(out_feat, 1))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.w_omega)
        torch.nn.init.xavier_uniform_(self.u_omega)

    def forward(self, emb1, emb2):

        emb_stacked = torch.stack([emb1, emb2], dim=-2)
        
        # matmul can automatically handle batch dimension
        v = torch.tanh(torch.matmul(emb_stacked, self.w_omega))
        vu = torch.matmul(v, self.u_omega)
        
        alpha = F.softmax(vu, dim=-2)
        emb_combined = torch.sum(alpha * emb_stacked, dim=-2)
        return emb_combined, alpha.squeeze(-1).squeeze(-1)


class CrossAttentionLayer(nn.Module):
    """Inter-modal cross-attention, used for deep feature-level fusion between two sets of nodes."""

    def __init__(self, dim_latent, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim_latent // n_heads
        assert self.head_dim * n_heads == dim_latent, "dim_latent must be divisible by n_heads"
        
        self.to_q = nn.Linear(dim_latent, dim_latent, bias=False)
        self.to_k = nn.Linear(dim_latent, dim_latent, bias=False)
        self.to_v = nn.Linear(dim_latent, dim_latent, bias=False)
        self.to_out = nn.Linear(dim_latent, dim_latent)
        self.scale = self.head_dim ** -0.5

    def forward(self, query_src, context_src):
        # Assume input is [N, D], add a temporary batch dimension
        if query_src.dim() == 2:
            query_src = query_src.unsqueeze(0)
            context_src = context_src.unsqueeze(0)
        
        b, n_q, d = query_src.shape
        b, n_c, _ = context_src.shape

        q = self.to_q(query_src)
        k = self.to_k(context_src)
        v = self.to_v(context_src)

        q = q.view(b, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n_c, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n_c, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = F.softmax(scores, dim=-1)

        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(b, n_q, d)
        
        return self.to_out(out).squeeze(0) # Remove the temporary batch dimension


class AttentionFusionBlock(nn.Module):
    """Fusion module containing cross-attention and a feed-forward network."""

    def __init__(self, dim_latent, n_heads=4, dropout=0.1):
        super().__init__()
        self.cross_attention = CrossAttentionLayer(dim_latent, n_heads)
        self.layer_norm1 = nn.LayerNorm(dim_latent)
        self.ffn = nn.Sequential(
            nn.Linear(dim_latent, dim_latent * 4),
            nn.GELU(),
            nn.Linear(dim_latent * 4, dim_latent),
            nn.Dropout(dropout)
        )
        self.layer_norm2 = nn.LayerNorm(dim_latent)

    def forward(self, query_src, context_src):
        # Pre-LN structure: normalize input first
        norm_q = self.layer_norm1(query_src)
        norm_c = self.layer_norm1(context_src) # Also normalize context

        # Residual connection: add the result of cross-attention to the original query
        x = query_src + self.cross_attention(norm_q, norm_c)
        
        # Second residual connection
        norm_x = self.layer_norm2(x)
        x = x + self.ffn(norm_x)
        
        return x


class CrossSliceFusionModel(Module):
    """Cross-slice fusion model using linear layers as encoders."""

    def __init__(self, dim_in_a, dim_in_b, dim_latent=128, num_fusion_layers=1):
        super(CrossSliceFusionModel, self).__init__()

        self.encoder_a_spatial = GCN_Encoder(dim_in_a, dim_latent)
        self.encoder_a_feature = GCN_Encoder(dim_in_a, dim_latent)
        self.atten_a = AttentionLayer(dim_latent, dim_latent)
        
        self.encoder_b_spatial = GCN_Encoder(dim_in_b, dim_latent)
        self.encoder_b_feature = GCN_Encoder(dim_in_b, dim_latent)
        self.atten_b = AttentionLayer(dim_latent, dim_latent)

        # Cross-modal interaction components
        self.fusion_blocks_a = nn.ModuleList([
            AttentionFusionBlock(dim_latent) for _ in range(num_fusion_layers)
        ])
        self.fusion_blocks_b = nn.ModuleList([
            AttentionFusionBlock(dim_latent) for _ in range(num_fusion_layers)
        ])
        
        self.decoder_gcn_a = GCN_Decoder(dim_latent, dim_in_a)
        self.decoder_gcn_b = GCN_Decoder(dim_latent, dim_in_b)

        self.decoder_a = MLP_Decoder(dim_latent, dim_in_a)
        self.decoder_b = MLP_Decoder(dim_latent, dim_in_b)


    def forward(self, 
                 features_a, edge_index_s_a, edge_weight_s_a, edge_index_f_a, edge_weight_f_a,
                 features_b, edge_index_s_b, edge_weight_s_b, edge_index_f_b, edge_weight_f_b):
        
        # --- Encoding Modality A ---
        emb_a_spatial = self.encoder_a_spatial(features_a, edge_index_s_a, edge_weight_s_a)
        emb_a_feature = self.encoder_a_feature(features_a, edge_index_f_a, edge_weight_f_a)
        emb_latent_a, _ = self.atten_a(emb_a_spatial, emb_a_feature)
        
        # --- Encoding Modality B ---
        emb_b_spatial = self.encoder_b_spatial(features_b, edge_index_s_b, edge_weight_s_b)
        emb_b_feature = self.encoder_b_feature(features_b, edge_index_f_b, edge_weight_f_b)
        emb_latent_b, _ = self.atten_b(emb_b_spatial, emb_b_feature)

        temp_a, temp_b = emb_latent_a, emb_latent_b

        # --- Deep Fusion ---
        for i in range(len(self.fusion_blocks_a)):
            next_a = self.fusion_blocks_a[i](temp_a, temp_b)
            next_b = self.fusion_blocks_b[i](temp_b, temp_a)
            temp_a, temp_b = next_a, next_b
        
        fused_latent_a = temp_a
        fused_latent_b = temp_b

        # --- Decoding/Reconstruction ---
        # Note: GCN decoders here also require edge_index
        # recon_emb_a = self.decoder_gcn_a(emb_latent_a, edge_index_f_a, edge_weight_f_a)
        # recon_emb_b = self.decoder_gcn_b(emb_latent_b, edge_index_f_b, edge_weight_f_b)

        # recon_self_a = self.decoder_a(fused_latent_a)
        # recon_self_b = self.decoder_b(fused_latent_b)

        # recon_cross_a = self.decoder_b(fused_latent_a)
        # recon_cross_b = self.decoder_a(fused_latent_b)
        
        # (Return dictionary part remains unchanged)
        return {
            "final_latent_a": fused_latent_a,
            "final_latent_b": fused_latent_b,
            # "recon_emb_a": recon_emb_a,
            # "recon_emb_b": recon_emb_b,
            # "recon_self_a": recon_self_a,
            # "recon_self_b": recon_self_b,
            # "recon_cross_a": recon_cross_a,
            # "recon_cross_b": recon_cross_b,
        }

def train_denoising(adata, adj, model, n_epochs=500, lr=0.0002, key_added='denoised', **kwargs):
    """Trains a Graph Autoencoder (GAE) for denoising and returns the updated adata object."""
    # (This function is the version you previously provided, with minor formatting adjustments)
    device = kwargs.get('device', torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))
    use_rep = kwargs.get('use_rep', 'feat')
    
    random.seed(kwargs.get('random_seed', 0))
    torch.manual_seed(kwargs.get('random_seed', 0))
    
    features = torch.FloatTensor(adata.obsm[use_rep].copy()).to(device)
    adj = adj.to(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=kwargs.get('weight_decay', 0.0001))
    
    min_loss = float('inf')
    best_model_state = None
    
    pbar = tqdm(range(1, n_epochs + 1), desc=f"Denoising {key_added}")
    for epoch in pbar:
        model.train()
        z, out = model(features, adj)
        loss = F.mse_loss(features, out)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_postfix(loss=loss.item())
        if loss.item() < min_loss:
            min_loss = loss.item()
            best_model_state = model.state_dict().copy()
            
    model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        z, out = model(features, adj)
        adata.obsm[key_added] = z.cpu().detach().numpy()
        if kwargs.get('save_reconstruction', False):
            adata.obsm[key_added + '_recon'] = out.cpu().detach().numpy()
            
    print(f"Denoising complete, results saved in adata.obsm['{key_added}'], minimum loss: {min_loss:.4f}")
    return adata

def train(
    adata_omics1, adata_omics2, adj,
    use_rep='feat', cluster_key='mclust', dim_output=64,
    epochs=600, learning_rate=0.0001, weight_decay=1e-6,
    weight_factors=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
    cpd_alpha=0.7, centroid_filter_percentile=None, point_distance_threshold=None, spa_norm=False
):
    """(Optimized) Main function for training the cross-slice fusion model."""
    print("\n--- 1. Preparing fusion data ---")
    features1 = torch.FloatTensor(adata_omics1.obsm[use_rep].copy()).to(device)
    features2 = torch.FloatTensor(adata_omics2.obsm[use_rep].copy()).to(device)

    adj_s1 = adj['adj_spatial_omics1'].to(device)
    adj_f1 = adj['adj_feature_omics1'].to(device)
    adj_s2 = adj['adj_spatial_omics2'].to(device)
    adj_f2 = adj['adj_feature_omics2'].to(device)

    if spa_norm:
        ALIGNED_SPATIAL_KEY = 'spatial_aligned'
        adata_omics1.obsm[ALIGNED_SPATIAL_KEY] = adata_omics1.obsm['spatial'].copy()
        adata_omics2.obsm[ALIGNED_SPATIAL_KEY] = adata_omics2.obsm['spatial'].copy()
        adata_omics1, adata_omics2 = stretch_spatial_coordinates([adata_omics1, adata_omics2], spatial_key=ALIGNED_SPATIAL_KEY, key_added=ALIGNED_SPATIAL_KEY)
        adata_omics1, adata_omics2 = center_spatial_coordinates([adata_omics1, adata_omics2], spatial_key=ALIGNED_SPATIAL_KEY, key_added=ALIGNED_SPATIAL_KEY)
    else:
        ALIGNED_SPATIAL_KEY = 'spatial'
    
    print("--- 2. Pre-calculating optimal transport correspondence ---")

    transport_plan = calculate_hybrid_transport_plan(
        adata_omics1,
        adata_omics2,
        pre_cluster_key=use_rep,
        spatial_key=ALIGNED_SPATIAL_KEY, 
        max_anchors=1,
        distance_threshold=2.5,
        cpd_alpha=cpd_alpha,
        cpd_beta=2,
        centroid_filter_percentile=centroid_filter_percentile,
        point_distance_threshold=point_distance_threshold,
        plot_anchors_path=f"/data/pengyu/Code/DIME/anchor_pair_alignment_on_aligned_space.png"
    )

    adj_f1_translated_for_2, adj_f2_translated_for_1 = create_translated_adjacencies(adj_f1, adj_f2, transport_plan)
    f1_map, f2_map = create_translated_features(features1, features2, transport_plan)


    edge_index_f1, edge_weight_f1 = convert_adj_to_edge_index(adj_f1)
    edge_index_f2, edge_weight_f2 = convert_adj_to_edge_index(adj_f2)
    edge_index_s1, edge_weight_s1 = convert_adj_to_edge_index(adj_s1)
    edge_index_s2, edge_weight_s2 = convert_adj_to_edge_index(adj_s2)
    edge_index_f1_for_2, edge_weight_f1_for_2 = convert_adj_to_edge_index(adj_f1_translated_for_2)
    edge_index_f2_for_1, edge_weight_f2_for_1 = convert_adj_to_edge_index(adj_f2_translated_for_1)

    print("\n--- 3. Initializing fusion model and optimizer ---")
    model = CrossSliceFusionModel(features1.shape[1], features2.shape[1], dim_latent=dim_output).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=learning_rate, 
        weight_decay=weight_decay,
        betas=(0.9, 0.999)
    )
    
    print("\n--- 4. Starting model training ---")
    pbar = tqdm(range(epochs), desc="Training Fusion Model")
    for epoch in pbar:
        model.train()
        results = model(
            features1, edge_index_s1, edge_weight_s1, edge_index_f1, edge_weight_f1,
            features2, edge_index_s2, edge_weight_s2, edge_index_f2, edge_weight_f2
        )

        
        loss_intra1 = intra_modal_contrastive_loss(
            results['final_latent_a'], edge_index_f1, edge_weight_f1, temperature=0.07
        )
        loss_intra2 = intra_modal_contrastive_loss(
            results['final_latent_b'], edge_index_f2, edge_weight_f2, temperature=0.07
        )
        total_intra_loss = weight_factors[0] * loss_intra1 + weight_factors[1] * loss_intra2

        loss_inter1 = intra_modal_contrastive_loss(
            results['final_latent_a'], edge_index_f2_for_1, edge_weight_f2_for_1, temperature=0.07
        )
        loss_inter2 = intra_modal_contrastive_loss(
            results['final_latent_b'], edge_index_f1_for_2, edge_weight_f1_for_2, temperature=0.07
        )
        total_inter_loss = weight_factors[2] * loss_inter1 + weight_factors[3] * loss_inter2


        # loss_r1 = F.mse_loss(features1, results['recon_emb_a'])
        # loss_r2 = F.mse_loss(features2, results['recon_emb_b'])
        # total_recon_loss = weight_factors[4] * loss_r1 + weight_factors[5] * loss_r2

        loss = total_intra_loss + total_inter_loss
        # loss = total_intra_loss + total_inter_loss + total_recon_loss
        
        optimizer.zero_grad()
        loss.backward() 
        optimizer.step()

        pbar.set_postfix(
            loss=loss.item(), 
            intra=total_intra_loss.item(),
            inter=total_inter_loss.item(),
            # recon=total_recon_loss.item(),
        )

    print("Model training complete!\n")
    
    print("--- 5. Generating final embeddings ---")
    with torch.no_grad():
        model.eval()
        results = model(
            features1, edge_index_s1, edge_weight_s1, edge_index_f1, edge_weight_f1,
            features2, edge_index_s2, edge_weight_s2, edge_index_f2, edge_weight_f2
        )

    return {
        'final_omics1': results['final_latent_a'].detach().cpu().numpy(),
        'final_omics2': results['final_latent_b'].detach().cpu().numpy()
    }