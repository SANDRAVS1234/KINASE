"""
module5_models.py
==================
Configuration-driven model system for kinase–ligand pIC50 prediction.

All 11 configurations share a single BaseModel class. Behaviour is determined
entirely by a ModelConfig dataclass — NO separate classes per configuration.

Architecture overview
---------------------

    ┌────────────────────┐    ┌───────────────────────┐
    │  Ligand Encoder    │    │  Protein Encoder       │
    │  (GNN or MLP)      │    │  (MLP or Transformer)  │
    └────────┬───────────┘    └──────────┬─────────────┘
             │  node emb                 │  pocket emb
             │  (N_atoms, d_lig)         │  (85, d_prot)
             └───────────┬───────────────┘
                         │
               ┌─────────▼──────────┐
               │  Interaction Module │
               │  (cross-attn or    │
               │   concatenation)   │
               └─────────┬──────────┘
                         │  (B, d_interact)
              optional   │
          ┌──────────────┤
          │  Physchem    │
          │  features    │
          └──────────────┤
                         │  (B, d_total)
               ┌─────────▼──────────┐
               │   Output Head      │
               │   μ and log σ²     │
               └────────────────────┘

Output
------
Every forward() call returns (mu, log_var):
    mu      : (B, 1)  predicted pIC50
    log_var : (B, 1)  log predicted variance (aleatoric uncertainty)

Model 11 — CVAE generative extension
--------------------------------------
Adds a Conditional Variational Autoencoder on top of BaseModel.
    Encoder  : GNN → μ_z, log_var_z  (latent space conditioned on protein)
    Decoder  : GRU autoregressive SMILES decoder
    Training : ELBO = reconstruction loss + KL divergence
    Inference: sample z from N(μ_z, σ_z), decode to SMILES

Configurations (config_id)
---------------------------
 1. ligand_only
 2. protein_only
 3. ligand_plus_protein_no_interaction
 4. ligand_plus_protein_plus_cross_attention
 5. plus_physicochemical_features
 6. plus_protein_confidence_weighting
 7. deeper_gnn
 8. transformer_protein_encoder
 9. no_uncertainty_ablation
10. full_model
11. generative_extension  (CVAE)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATv2Conv,
    GINEConv,
    GlobalAttention,
    global_add_pool,
    global_mean_pool,
)
from torch_geometric.utils import to_dense_batch

from module4_interaction import (
    CrossAttentionInteraction,
    ConcatInteraction,
    InteractionConfig,
    build_interaction_module,
)

# ──────────────────────────────────────────────────────────────────────────────
# Feature dimension constants (must match module2 / module3)
# ──────────────────────────────────────────────────────────────────────────────
ATOM_FEAT_DIM:     int = 43     # from module2
BOND_FEAT_DIM:     int = 12     # from module2
PHYSCHEM_DIM:      int = 22     # from module2
ESM_EMBED_DIM:     int = 1280   # from module3
KLIFS_POCKET_SIZE: int = 85     # from module3

# SMILES vocabulary for the CVAE decoder
SMILES_VOCAB = list(
    "CNOSP"                                       # common atoms
    "FClBrI"                                      # halogens (Cl, Br as 2-char)
    "=#-:."                                       # bond chars
    "()[]"                                        # brackets / branches
    "1234567890"                                  # ring closures
    "@/\\"                                        # stereo
    "Hcnospfelbri"                                # aromatic / lower
    "<SOS><EOS><PAD><UNK>"                        # special tokens
)
# Build a clean vocab with multi-char tokens handled explicitly
_SMILES_TOKENS = (
    ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]
    + list("CNOSPFIBr Cl cnospe #=@.+-()/\\ [] 1234567890 H".split())
)
# Simplified single-char vocab for implementation (production: use regex tokenizer)
SMILES_CHAR_VOCAB: list[str] = (
    ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]
    + sorted(set(
        "CNOSPFIBrClcnosph=#@.+-()[]/\\@1234567890"
    ))
)
VOCAB_SIZE:    int = len(SMILES_CHAR_VOCAB)
CHAR_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(SMILES_CHAR_VOCAB)}
IDX_TO_CHAR: dict[int, str] = {i: c for c, i in CHAR_TO_IDX.items()}
PAD_IDX:   int = CHAR_TO_IDX["<PAD>"]
SOS_IDX:   int = CHAR_TO_IDX["<SOS>"]
EOS_IDX:   int = CHAR_TO_IDX["<EOS>"]


# ──────────────────────────────────────────────────────────────────────────────
# Model configuration dataclass
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    """
    Single configuration dataclass that controls ALL model behaviour.

    Ligand encoder
    ---------------
    ligand_encoder     : 'gnn' | 'mlp'
    gnn_type           : 'gine' | 'gat'   (only when ligand_encoder='gnn')
    gnn_layers         : number of GNN message-passing layers
    gnn_hidden         : hidden dim of GNN
    gnn_dropout        : dropout in GNN

    Protein encoder
    ---------------
    protein_encoder    : 'mlp' | 'transformer' | 'none'
    prot_hidden        : output dim of protein encoder
    prot_transformer_layers : number of transformer encoder layers (if transformer)

    Interaction
    -----------
    interaction        : 'cross_attention' | 'concat' | 'none'
    interaction_d_attn : cross-attn projection dim
    interaction_heads  : number of attention heads
    use_physchem       : concat physicochemical features to prediction head input
    use_protein_confidence : weight attention by AlphaFold pLDDT
    interaction_pooling: 'mean' | 'attention' | 'max'

    Output head
    -----------
    head_hidden        : hidden dim in output MLP head
    head_layers        : depth of output head
    head_dropout       : dropout in output head
    use_uncertainty    : if False, only predict mu (no log_var)

    Generative extension (config 11 only)
    --------------------------------------
    use_generative     : activate CVAE branch
    cvae_latent_dim    : dimensionality of CVAE latent space
    cvae_decoder_hidden: GRU hidden state size
    cvae_decoder_layers: number of GRU layers
    cvae_max_len       : max SMILES length for decoding

    Meta
    ----
    config_id          : string identifier used in logging / results.csv
    d_model            : shared representation dimension through the model
    dropout            : global dropout rate (used where not overridden)
    """
    # ── Ligand encoder ──
    ligand_encoder:          str   = "gnn"
    gnn_type:                str   = "gine"
    gnn_layers:              int   = 4
    gnn_hidden:              int   = 256
    gnn_dropout:             float = 0.1

    # ── Protein encoder ──
    protein_encoder:         str   = "mlp"
    prot_hidden:             int   = 256
    prot_transformer_layers: int   = 2

    # ── Interaction ──
    interaction:             str   = "cross_attention"
    interaction_d_attn:      int   = 256
    interaction_heads:       int   = 4
    use_physchem:            bool  = True
    use_protein_confidence:  bool  = False
    interaction_pooling:     str   = "mean"

    # ── Output head ──
    head_hidden:             int   = 256
    head_layers:             int   = 3
    head_dropout:            float = 0.1
    use_uncertainty:         bool  = True
    task_type:               str   = "regression"

    # ── Generative extension ──
    use_generative:          bool  = False
    cvae_latent_dim:         int   = 128
    cvae_decoder_hidden:     int   = 512
    cvae_decoder_layers:     int   = 2
    cvae_max_len:            int   = 120

    # ── Meta ──
    config_id:               str   = "full_model"
    d_model:                 int   = 256
    dropout:                 float = 0.1
    family:                  str   = "regression"
    label_scheme:            str   = "pIC50_continuous"


# ──────────────────────────────────────────────────────────────────────────────
# 11 pre-defined configurations
# ──────────────────────────────────────────────────────────────────────────────
def get_model_config(config_id: str) -> ModelConfig:
    """Return a pre-defined ModelConfig for the given config_id."""
    base = ModelConfig()  # full_model defaults

    configs: dict[str, ModelConfig] = {

        "ligand_only": ModelConfig(
            config_id="ligand_only",
            protein_encoder="none",
            interaction="none",
            use_physchem=False,
            use_protein_confidence=False,
        ),

        "protein_only": ModelConfig(
            config_id="protein_only",
            ligand_encoder="mlp",     # no graph; just physchem as ligand rep
            interaction="none",
            use_physchem=True,
        ),

        "ligand_plus_protein_no_interaction": ModelConfig(
            config_id="ligand_plus_protein_no_interaction",
            interaction="concat",
            use_physchem=False,
        ),

        "ligand_plus_protein_plus_cross_attention": ModelConfig(
            config_id="ligand_plus_protein_plus_cross_attention",
            interaction="cross_attention",
            use_physchem=False,
            use_protein_confidence=False,
        ),

        "plus_physicochemical_features": ModelConfig(
            config_id="plus_physicochemical_features",
            interaction="cross_attention",
            use_physchem=True,
            use_protein_confidence=False,
        ),

        "plus_protein_confidence_weighting": ModelConfig(
            config_id="plus_protein_confidence_weighting",
            interaction="cross_attention",
            use_physchem=True,
            use_protein_confidence=True,
        ),

        "deeper_gnn": ModelConfig(
            config_id="deeper_gnn",
            gnn_layers=8,
            gnn_hidden=512,
            gnn_dropout=0.15,
            interaction="cross_attention",
            use_physchem=True,
            use_protein_confidence=True,
            interaction_d_attn=512,
            interaction_heads=8,
            head_hidden=512,
            d_model=512,
        ),

        "transformer_protein_encoder": ModelConfig(
            config_id="transformer_protein_encoder",
            protein_encoder="transformer",
            prot_transformer_layers=4,
            interaction="cross_attention",
            use_physchem=True,
            use_protein_confidence=True,
        ),

        "no_uncertainty_ablation": ModelConfig(
            config_id="no_uncertainty_ablation",
            use_uncertainty=False,
            interaction="cross_attention",
            use_physchem=True,
            use_protein_confidence=True,
        ),

        "full_model": ModelConfig(
            config_id="full_model",
            gnn_layers=6,
            gnn_hidden=256,
            protein_encoder="transformer",
            prot_transformer_layers=3,
            interaction="cross_attention",
            interaction_d_attn=256,
            interaction_heads=4,
            use_physchem=True,
            use_protein_confidence=True,
            interaction_pooling="attention",
            head_hidden=256,
            head_layers=4,
        ),

        "generative_extension": ModelConfig(
            config_id="generative_extension",
            gnn_layers=6,
            gnn_hidden=256,
            protein_encoder="transformer",
            prot_transformer_layers=3,
            interaction="cross_attention",
            use_physchem=True,
            use_protein_confidence=True,
            use_generative=True,
            cvae_latent_dim=128,
            cvae_decoder_hidden=512,
            cvae_decoder_layers=2,
            cvae_max_len=120,
        ),

        "classification_hard_threshold": ModelConfig(
            config_id="classification_hard_threshold",
            gnn_layers=6,
            gnn_hidden=256,
            protein_encoder="transformer",
            prot_transformer_layers=3,
            interaction="cross_attention",
            interaction_d_attn=256,
            interaction_heads=4,
            use_physchem=True,
            use_protein_confidence=True,
            interaction_pooling="attention",
            head_hidden=256,
            head_layers=4,
            task_type="classification",
            use_uncertainty=False,
        ),

        "classification_binary": ModelConfig(
            config_id="classification_binary",
            gnn_layers=6,
            gnn_hidden=256,
            protein_encoder="transformer",
            prot_transformer_layers=3,
            interaction="cross_attention",
            interaction_d_attn=256,
            interaction_heads=4,
            use_physchem=True,
            use_protein_confidence=True,
            interaction_pooling="attention",
            head_hidden=256,
            head_layers=4,
            task_type="classification",
            use_uncertainty=False,
        ),

        "logistic_regression_nn": ModelConfig(
            config_id="logistic_regression_nn",
            ligand_encoder="mlp",
            protein_encoder="none",
            interaction="none",
            use_physchem=True,
            use_protein_confidence=False,
            head_hidden=128,
            head_layers=2,
            task_type="classification",
            use_uncertainty=False,
        ),
    }

    if config_id not in configs:
        raise ValueError(
            f"Unknown config_id: '{config_id}'. "
            f"Valid options: {sorted(configs.keys())}"
        )
    return configs[config_id]


# ──────────────────────────────────────────────────────────────────────────────
# Ligand encoders
# ──────────────────────────────────────────────────────────────────────────────
class GNNLigandEncoder(nn.Module):
    """
    Graph Neural Network encoder for ligand molecular graphs.

    Supports GINE (GIN with edge features) and GATv2 (graph attention).

    Input
    -----
    x          : (total_atoms, ATOM_FEAT_DIM)
    edge_index : (2, total_edges)
    edge_attr  : (total_edges, BOND_FEAT_DIM)
    batch      : (total_atoms,)  batch assignment vector

    Output
    ------
    node_emb : (total_atoms, gnn_hidden)   per-atom embeddings
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.gnn_hidden

        # Input projection
        self.atom_embed  = nn.Linear(ATOM_FEAT_DIM, d)
        self.bond_embed  = nn.Linear(BOND_FEAT_DIM, d)

        # GNN layers
        self.convs  = nn.ModuleList()
        self.norms  = nn.ModuleList()
        for i in range(cfg.gnn_layers):
            in_d = d
            if cfg.gnn_type == "gine":
                mlp = nn.Sequential(
                    nn.Linear(in_d, d * 2), nn.GELU(),
                    nn.Dropout(cfg.gnn_dropout),
                    nn.Linear(d * 2, d),
                )
                conv = GINEConv(mlp, edge_dim=d)
            elif cfg.gnn_type == "gat":
                heads = 4
                conv = GATv2Conv(
                    in_d, d // heads, heads=heads,
                    edge_dim=d, dropout=cfg.gnn_dropout, concat=True,
                )
            else:
                raise ValueError(f"Unknown gnn_type: '{cfg.gnn_type}'")
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(d))

        self.drop = nn.Dropout(cfg.gnn_dropout)

    def forward(
        self,
        x:          torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr:  torch.Tensor,
        batch:      torch.Tensor,
    ) -> torch.Tensor:
        """Returns node embeddings (total_atoms, gnn_hidden)."""
        h = F.gelu(self.atom_embed(x))
        e = F.gelu(self.bond_embed(edge_attr))

        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index, e)
            h = norm(self.drop(h_new) + h)   # residual + norm
        return h   # (total_atoms, d)


class MLPLigandEncoder(nn.Module):
    """
    Ligand encoder for the MLP/protein_only ablation path.

    Combines the 22-dim physicochemical vector with a 1024-bit Morgan
    fingerprint (ECFP4) from module2.  Using physchem alone is informationally
    impoverished — the fingerprint supplies the critical substructure signal.

    Input  : physchem (B, PHYSCHEM_DIM) + morgan_fp (B, 1024)
    Output : (B, 1, d_model)  — wrapped in atom dim for cross-attn API compat.
    """
    # Combined input dim: 22 physchem + 1024 Morgan ECFP4
    _IN_DIM: int = PHYSCHEM_DIM + 1024

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.net = nn.Sequential(
            nn.Linear(self._IN_DIM, d * 2), nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d), nn.GELU(),
            nn.Linear(d, d),
        )

    def forward(
        self,
        physchem:  torch.Tensor,             # (B, PHYSCHEM_DIM)
        morgan_fp: Optional[torch.Tensor] = None,  # (B, 1024)
    ) -> torch.Tensor:
        """Returns (B, 1, d_model) for API compatibility with cross-attention."""
        if morgan_fp is not None:
            x = torch.cat([physchem, morgan_fp], dim=-1)
        else:
            # Fallback: pad with zeros if morgan_fp absent (should not happen)
            pad = torch.zeros(
                physchem.size(0), 1024, device=physchem.device, dtype=physchem.dtype
            )
            x = torch.cat([physchem, pad], dim=-1)
        return self.net(x).unsqueeze(1)


# ──────────────────────────────────────────────────────────────────────────────
# Protein encoders
# ──────────────────────────────────────────────────────────────────────────────
class MLPProteinEncoder(nn.Module):
    """
    Two-layer MLP to project ESM pocket embeddings to d_model.

    Input  : (B, 85, 1280)
    Output : (B, 85, prot_hidden)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.prot_hidden
        self.proj = nn.Sequential(
            nn.Linear(ESM_EMBED_DIM, d * 2), nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        esm_pocket: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.norm(self.proj(esm_pocket))


class TransformerProteinEncoder(nn.Module):
    """
    Transformer encoder on top of ESM pocket embeddings.
    Adds position-in-KLIFS-pocket information via learned positional encoding.

    Input  : (B, 85, 1280)
    Output : (B, 85, prot_hidden)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.prot_hidden

        self.input_proj = nn.Linear(ESM_EMBED_DIM, d)
        self.pos_embed  = nn.Embedding(KLIFS_POCKET_SIZE + 1, d)  # +1 for safety

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=max(1, d // 64),
            dim_feedforward=d * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,    # pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.prot_transformer_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        esm_pocket: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        esm_pocket            : (B, 85, 1280)
        src_key_padding_mask  : (B, 85) bool — True for padded positions
        """
        B, P, _ = esm_pocket.shape
        positions = torch.arange(P, device=esm_pocket.device).unsqueeze(0).expand(B, -1)
        h = self.input_proj(esm_pocket) + self.pos_embed(positions)
        h = self.transformer(h, src_key_padding_mask=src_key_padding_mask)
        return self.norm(h)


# ──────────────────────────────────────────────────────────────────────────────
# Output prediction head
# ──────────────────────────────────────────────────────────────────────────────
class PredictionHead(nn.Module):
    """
    Multi-layer MLP prediction head.

    Predicts either:
    - regression outputs: (mu, log_var)
    - classification output: logits

    Input  : (B, in_dim)
    Output : (B, 1) tensor or tuple[(B, 1), (B, 1)]
    """

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.head_hidden

        layers: list[nn.Module] = []
        current_dim = in_dim
        for i in range(cfg.head_layers - 1):
            layers += [
                nn.Linear(current_dim, d),
                nn.GELU(),
                nn.Dropout(cfg.head_dropout),
            ]
            current_dim = d

        self.trunk = nn.Sequential(*layers)
        self.task_type = cfg.task_type
        self.mu_head      = nn.Linear(current_dim, 1)
        self.log_var_head = (
            nn.Linear(current_dim, 1)
            if cfg.use_uncertainty and cfg.task_type == "regression"
            else None
        )
        self.use_uncertainty = cfg.use_uncertainty

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        if self.task_type == "classification":
            return self.mu_head(h)

        mu = self.mu_head(h)                    # (B, 1)
        if self.use_uncertainty:
            log_var_raw = self.log_var_head(h)
            # Smooth bounded mapping instead of clamp
            log_var = -2.5 + 7.5 * torch.tanh(log_var_raw / 7.5)
        else:
            log_var = torch.zeros_like(mu)
        return mu, log_var


# ──────────────────────────────────────────────────────────────────────────────
# CVAE components (Model 11)
# ──────────────────────────────────────────────────────────────────────────────
class CVAEEncoder(nn.Module):
    """
    CVAE encoder: maps ligand graph embedding (conditioned on protein pocket)
    to a latent distribution N(μ_z, σ²_z).

    Input
    -----
    lig_graph_emb : (B, d_lig)    pooled ligand graph embedding
    prot_emb      : (B, d_prot)   pooled protein pocket embedding

    Output
    ------
    mu_z     : (B, cvae_latent_dim)
    log_var_z: (B, cvae_latent_dim)
    """

    def __init__(self, d_lig: int, d_prot: int, cfg: ModelConfig) -> None:
        super().__init__()
        d_z = cfg.cvae_latent_dim
        d_in = d_lig + d_prot
        self.net = nn.Sequential(
            nn.Linear(d_in, d_in // 2), nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d_in // 2, d_in // 2), nn.GELU(),
        )
        self.mu_proj      = nn.Linear(d_in // 2, d_z)
        self.log_var_proj = nn.Linear(d_in // 2, d_z)

    def forward(
        self,
        lig_emb: torch.Tensor,
        prot_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([lig_emb, prot_emb], dim=-1))
        mu_z      = self.mu_proj(h)
        log_var_z = torch.clamp(self.log_var_proj(h), min=-10.0, max=5.0)
        return mu_z, log_var_z

    @staticmethod
    def reparameterise(
        mu: torch.Tensor,
        log_var: torch.Tensor,
        training: bool = True,
    ) -> torch.Tensor:
        """
        Reparameterisation trick: z = μ + ε · σ,  ε ~ N(0, I).

        During inference (eval mode), return μ directly for deterministic generation.
        """
        if not training:
            # Deterministic inference: return mean directly
            return mu
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std


class CVAEDecoder(nn.Module):
    """
    Autoregressive GRU decoder: latent vector z → SMILES string.

    The latent vector z is used to initialise the GRU hidden state
    (conditioned on the protein pocket representation, which is injected
    at every decoder step as context).

    This is an autoregressive character-level decoder.

    Steps
    -----
    1. z → initial hidden state h₀ via a learned projection.
    2. At each step t:
       a. embed the previous token (teacher forcing during training)
       b. concatenate with protein context vector
       c. GRU step: h_t = GRU([embed(token_t), context], h_{t-1})
       d. output logits: Linear(h_t) → vocab_size

    Teacher forcing correction:
    The model processes input_seq (target_seq[:, :-1]) and outputs logits for
    predicting target_seq[:, 1:]. This prevents identity mapping.
    """

    def __init__(self, cfg: ModelConfig, d_prot: int) -> None:
        super().__init__()
        d_z    = cfg.cvae_latent_dim
        d_h    = cfg.cvae_decoder_hidden
        n_lay  = cfg.cvae_decoder_layers

        # Project latent + protein context → initial hidden state
        self.h0_proj = nn.Linear(d_z + d_prot, d_h * n_lay)
        self.n_layers = n_lay
        self.d_h      = d_h

        # Token embedding
        self.embed = nn.Embedding(VOCAB_SIZE, d_h // 2, padding_idx=PAD_IDX)

        # Protein context projection (injected at each step)
        self.ctx_proj = nn.Linear(d_prot, d_h // 2)

        # GRU: input = embedded_token + context
        self.gru = nn.GRU(
            input_size  = d_h,          # embed(d_h//2) + ctx(d_h//2)
            hidden_size = d_h,
            num_layers  = n_lay,
            batch_first = True,
            dropout     = cfg.dropout if n_lay > 1 else 0.0,
        )

        self.output_proj = nn.Linear(d_h, VOCAB_SIZE)
        self.drop        = nn.Dropout(cfg.dropout)

    def _init_hidden(
        self,
        z: torch.Tensor,
        prot_pooled: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the initial GRU hidden state from z and the protein embedding.

        Returns (n_layers, B, d_h).
        """
        B = z.size(0)
        h0 = torch.tanh(self.h0_proj(torch.cat([z, prot_pooled], dim=-1)))
        # Reshape to (n_layers, B, d_h)
        return h0.view(B, self.n_layers, self.d_h).permute(1, 0, 2).contiguous()

    def forward(
        self,
        z:           torch.Tensor,
        prot_pooled: torch.Tensor,
        target_seq:  Optional[torch.Tensor] = None,
        max_len:     int = 120,
    ) -> tuple[torch.Tensor, list[str]]:
        """
        Parameters
        ----------
        z            : (B, d_z)         latent vector
        prot_pooled  : (B, d_prot)      pooled protein embedding
        target_seq   : (B, T) long      teacher-forcing targets (train only)
        max_len      : maximum decoding length (inference)

        Returns
        -------
        logits : (B, T-1, VOCAB_SIZE)   during training (teacher forcing)
        tokens : list[str]            decoded SMILES strings (greedy, inference)

        Note
        ----
        Loss must be computed against target_seq[:, 1:] (shifted target).
        """
        B = z.size(0)
        h = self._init_hidden(z, prot_pooled)   # (n_layers, B, d_h)
        ctx = F.gelu(self.ctx_proj(prot_pooled))   # (B, d_h//2)

        if target_seq is not None:
            # Shift input right (teacher forcing)
            seq_in = target_seq[:, :-1]
            T_in = seq_in.size(1)

            embedded = self.drop(self.embed(seq_in))

            ctx_rep = ctx.unsqueeze(1).expand(-1, T_in, -1)
            gru_in = torch.cat([embedded, ctx_rep], dim=-1)

            out, _ = self.gru(gru_in, h)
            logits = self.output_proj(self.drop(out))

            return logits, []

        else:
            # ── Greedy autoregressive decoding (inference) ─────────────
            token = torch.full((B,), SOS_IDX, dtype=torch.long, device=z.device)
            all_logits: list[torch.Tensor] = []
            decoded_ids: list[list[int]] = [[] for _ in range(B)]
            done = torch.zeros(B, dtype=torch.bool, device=z.device)

            for _ in range(max_len):
                emb     = self.drop(self.embed(token))             # (B, d_h//2)
                gru_in  = torch.cat([emb, ctx], dim=-1).unsqueeze(1)  # (B, 1, d_h)
                out, h  = self.gru(gru_in, h)                     # (B, 1, d_h)
                logits  = self.output_proj(self.drop(out.squeeze(1)))  # (B, vocab)
                all_logits.append(logits)

                token = logits.argmax(dim=-1)   # greedy
                for b in range(B):
                    if not done[b]:
                        if token[b].item() == EOS_IDX:
                            done[b] = True
                        else:
                            decoded_ids[b].append(token[b].item())
                if done.all():
                    break

            # Convert to SMILES strings
            decoded_smiles = [
                "".join(IDX_TO_CHAR.get(idx, "<UNK>") for idx in ids)
                for ids in decoded_ids
            ]
            logits_stacked = torch.stack(all_logits, dim=1) if all_logits else \
                torch.zeros(B, 1, VOCAB_SIZE, device=z.device)
            return logits_stacked, decoded_smiles


# ──────────────────────────────────────────────────────────────────────────────
# BaseModel — single class, all 11 configurations
# ──────────────────────────────────────────────────────────────────────────────
class BaseModel(nn.Module):
    """
    Unified kinase–ligand pIC50 prediction model.

    All 11 model configurations (ligand_only → generative_extension)
    are implemented as a single class driven by ModelConfig.

    Forward signature
    -----------------
    Regression path:
        mu, log_var = model(batch)
    CVAE path (config 11, training):
        mu, log_var, cvae_out = model(batch, return_cvae=True)

    Input batch dict
    ----------------
    {
        "x":            (total_atoms, ATOM_FEAT_DIM)   atom features
        "edge_index":   (2, total_edges)
        "edge_attr":    (total_edges, BOND_FEAT_DIM)
        "batch":        (total_atoms,)                 batch vector
        "physchem":     (B, PHYSCHEM_DIM)              physicochemical
        "esm_pocket":   (B, 85, 1280)                  ESM-2 pocket
        "confidence":   (B, 85)                        pLDDT/100
        "target_seq":   (B, T)          optional, CVAE training only
        "ligand_mask":  (B, N_max)      optional, for batched cross-attn
    }
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # ── Ligand encoder ───────────────────────────────────────────────
        if cfg.ligand_encoder == "gnn":
            self.ligand_enc: nn.Module = GNNLigandEncoder(cfg)
            d_lig_out = cfg.gnn_hidden
        elif cfg.ligand_encoder == "mlp":
            self.ligand_enc = MLPLigandEncoder(cfg)
            d_lig_out = cfg.d_model
        else:
            raise ValueError(f"Unknown ligand_encoder: '{cfg.ligand_encoder}'")

        # ── Protein encoder ──────────────────────────────────────────────
        if cfg.protein_encoder == "mlp":
            self.protein_enc: Optional[nn.Module] = MLPProteinEncoder(cfg)
            d_prot_out = cfg.prot_hidden
        elif cfg.protein_encoder == "transformer":
            self.protein_enc = TransformerProteinEncoder(cfg)
            d_prot_out = cfg.prot_hidden
        elif cfg.protein_encoder == "none":
            self.protein_enc = None
            d_prot_out = 0
        else:
            raise ValueError(f"Unknown protein_encoder: '{cfg.protein_encoder}'")

        # ── Interaction module ───────────────────────────────────────────
        if cfg.interaction == "cross_attention" and d_prot_out > 0:
            int_cfg = InteractionConfig(
                d_ligand               = d_lig_out,
                d_protein              = d_prot_out,
                d_attn                 = cfg.interaction_d_attn,
                n_heads                = cfg.interaction_heads,
                dropout                = cfg.dropout,
                pooling                = cfg.interaction_pooling,
                use_protein_confidence = cfg.use_protein_confidence,
                output_dim             = cfg.interaction_d_attn,
            )
            self.interaction_mod: nn.Module = CrossAttentionInteraction(int_cfg)
            d_interact_out = cfg.interaction_d_attn

        elif cfg.interaction == "concat" and d_prot_out > 0:
            self.interaction_mod = ConcatInteraction(
                d_ligand=d_lig_out, d_protein=d_prot_out,
                d_proj=cfg.interaction_d_attn,
            )
            d_interact_out = cfg.interaction_d_attn * 3

        elif cfg.interaction == "none" or d_prot_out == 0:
            self.interaction_mod = None
            d_interact_out = d_lig_out

        else:
            raise ValueError(f"Unknown interaction: '{cfg.interaction}'")

        # ── Physicochemical normalization (fixes gradient bomb) ──────────
        if cfg.use_physchem:
            self.physchem_norm = nn.BatchNorm1d(PHYSCHEM_DIM)
        else:
            self.physchem_norm = None

        d_physchem_extra = PHYSCHEM_DIM if cfg.use_physchem else 0

        # ── Pre-head normalization (ensures consistent scaling) ─────────
        d_head_in = d_interact_out + d_physchem_extra
        self.pre_head_norm = nn.LayerNorm(d_head_in)

        # ── Prediction head ──────────────────────────────────────────────
        self.head = PredictionHead(in_dim=d_head_in, cfg=cfg)

        # ── CVAE extension (config 11) ────────────────────────────────────
        if cfg.use_generative:
            prot_pool_dim = d_prot_out if d_prot_out > 0 else cfg.d_model
            self.cvae_encoder = CVAEEncoder(
                d_lig  = d_interact_out,
                d_prot = prot_pool_dim,
                cfg    = cfg,
            )
            self.cvae_decoder = CVAEDecoder(cfg=cfg, d_prot=prot_pool_dim)
        else:
            self.cvae_encoder = None
            self.cvae_decoder = None

        # ── Parameter count logging ──────────────────────────────────────
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        import logging
        logging.getLogger("module5").info(
            "BaseModel [%s]: %.2fM trainable parameters",
            cfg.config_id, n_params / 1e6,
        )

    # ------------------------------------------------------------------
    def _encode_ligand(
        self,
        batch: dict,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode the ligand.

        Returns
        -------
        node_emb : (total_atoms, d_lig_out)  for GNN  OR
                   (B, 1, d_lig_out)          for MLP
        ligand_mask : None for GNN (batch vector used instead)
        """
        if self.cfg.ligand_encoder == "gnn":
            node_emb = self.ligand_enc(
                x          = batch["x"],
                edge_index  = batch["edge_index"],
                edge_attr   = batch["edge_attr"],
                batch       = batch["batch"],
            )
            return node_emb, None

        elif self.cfg.ligand_encoder == "mlp":
            morgan_fp = batch.get("morgan_fp", None)
            return self.ligand_enc(batch["physchem"], morgan_fp=morgan_fp), None

        raise ValueError(f"Unknown ligand_encoder: {self.cfg.ligand_encoder}")

    def _pool_ligand_nodes(
        self, node_emb: torch.Tensor, batch_vec: torch.Tensor, batch_size: int
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        from torch_geometric.utils import to_dense_batch
        padded, mask = to_dense_batch(node_emb, batch_vec, max_num_nodes=None)
        return padded, mask

    # ------------------------------------------------------------------
    def forward(
        self,
        batch:        dict,
        return_cvae:  bool = False,
    ) -> tuple:
        """
        Main forward pass.

        Returns
        -------
        logits                           for classification configs
        (mu, log_var)                    for regression configs
        (mu, log_var, cvae_out_dict)     when return_cvae=True (config 11)

        cvae_out_dict keys:
            "logits"    : (B, T-1, VOCAB_SIZE)  decoder logits
            "mu_z"      : (B, d_z)
            "log_var_z" : (B, d_z)
            "decoded"   : list[str]  SMILES strings (inference only)
        """
        B = batch["esm_pocket"].size(0) if "esm_pocket" in batch else batch["physchem"].size(0)

        # Initialise protein_mask to None; set below if protein encoder is active
        protein_mask = None

        # ── Ligand encoding ───────────────────────────────────────────────
        node_emb, _ = self._encode_ligand(batch)

        # ── Protein encoding with explicit masking ──────────────────────
        if self.protein_enc is not None and "esm_pocket" in batch:
            pad_mask = None
            if "confidence" in batch:
                pad_mask = (batch["confidence"] == 0.0)
            protein_mask = pad_mask

            if isinstance(self.protein_enc, TransformerProteinEncoder):
                prot_emb = self.protein_enc(
                    batch["esm_pocket"],
                    src_key_padding_mask=pad_mask
                )
            else:
                prot_emb = self.protein_enc(batch["esm_pocket"])

            confidence = batch.get("confidence", None)
        else:
            prot_emb   = None
            confidence = None

        # ── Interaction with batched dense conversion ────────────────────
        if self.interaction_mod is not None and prot_emb is not None:
            if self.cfg.ligand_encoder == "gnn":
                # CRITICAL FIX: Use to_dense_batch instead of manual padding
                dense_nodes, ligand_mask = to_dense_batch(node_emb, batch["batch"])
                # dense_nodes: (B, N_max, d_lig)
                # ligand_mask: (B, N_max) bool, True = valid atom
            else:
                dense_nodes = node_emb   # (B, 1, d_model) from MLP encoder
                ligand_mask = None

            interact_vec, attn_weights = self.interaction_mod(
                ligand_emb  = dense_nodes,
                protein_emb = prot_emb,
                confidence  = confidence,
                protein_mask=protein_mask,
                ligand_mask = ligand_mask,
            )   # (B, d_interact_out)

        else:
            # No interaction: handle protein-only and ligand-only fallbacks
            if self.cfg.config_id == "protein_only":
                if prot_emb is None:
                    raise ValueError("protein_only requires protein input")

                if protein_mask is not None:
                    valid = (~protein_mask).float().unsqueeze(-1)
                    interact_vec = (prot_emb * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
                else:
                    interact_vec = prot_emb.mean(dim=1)

            elif self.cfg.ligand_encoder == "gnn":
                interact_vec = global_mean_pool(node_emb, batch["batch"])
            else:
                interact_vec = node_emb.view(node_emb.size(0), -1)

            attn_weights = None

        # ── Physicochemical concatenation with normalization ──────────────
        if self.cfg.use_physchem and "physchem" in batch:
            normed_physchem = self.physchem_norm(batch["physchem"])
            head_input = torch.cat([interact_vec, normed_physchem], dim=-1)
        else:
            head_input = interact_vec

        # ── Pre-head normalization ────────────────────────────────────────
        head_input = self.pre_head_norm(head_input)

        # ── Prediction head ───────────────────────────────────────────────
        head_out = self.head(head_input)

        if self.cfg.task_type == "classification":
            return head_out

        mu, log_var = head_out

        if not return_cvae or not self.cfg.use_generative:
            return mu, log_var

        # ── CVAE extension ────────────────────────────────────────────────
        # Pool protein embedding for CVAE conditioning with explicit masking
        if protein_mask is not None:
            valid = (~protein_mask).float().unsqueeze(-1)
            prot_pooled = (prot_emb * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        else:
            prot_pooled = prot_emb.mean(dim=1) if prot_emb is not None else \
                torch.zeros(B, self.cfg.prot_hidden, device=mu.device)

        mu_z, log_var_z = self.cvae_encoder(interact_vec, prot_pooled)
        z = CVAEEncoder.reparameterise(mu_z, log_var_z, training=self.training)

        target_seq = batch.get("target_seq", None)
        logits, decoded = self.cvae_decoder(z, prot_pooled, target_seq=target_seq)

        cvae_out = {
            "logits":     logits,
            "mu_z":       mu_z,
            "log_var_z":  log_var_z,
            "z":          z,
            "decoded":    decoded,
        }
        return mu, log_var, cvae_out

    # ------------------------------------------------------------------
    def get_attention_weights(self, batch: dict) -> Optional[torch.Tensor]:
        """
        Convenience method: run forward pass and return attention weights.
        Returns None for configs without cross-attention.
        """
        if self.interaction_mod is None or \
                not isinstance(self.interaction_mod, CrossAttentionInteraction):
            return None

        B = batch["esm_pocket"].size(0)
        node_emb, _  = self._encode_ligand(batch)
        protein_mask = batch.get("protein_mask", None)
        prot_emb     = self.protein_enc(
            batch["esm_pocket"],
            src_key_padding_mask=protein_mask,
        )

        # Use to_dense_batch for consistent batching
        dense_nodes, ligand_mask = to_dense_batch(node_emb, batch["batch"])
        confidence   = batch.get("confidence", None)

        _, attn_weights = self.interaction_mod.cross_attn(
            ligand_emb  = dense_nodes,
            protein_emb = prot_emb,
            confidence  = confidence,
            protein_mask=protein_mask,
            ligand_mask = ligand_mask,
        )
        return attn_weights   # (B, n_heads, N_atoms, 85)


# ──────────────────────────────────────────────────────────────────────────────
# Model factory
# ──────────────────────────────────────────────────────────────────────────────
def build_model(config_id: str) -> BaseModel:
    """Instantiate a BaseModel from a pre-defined configuration name."""
    cfg = get_model_config(config_id)
    return BaseModel(cfg)


ALL_CONFIG_IDS: list[str] = [
    "ligand_only",
    "protein_only",
    "ligand_plus_protein_no_interaction",
    "ligand_plus_protein_plus_cross_attention",
    "plus_physicochemical_features",
    "plus_protein_confidence_weighting",
    "deeper_gnn",
    "transformer_protein_encoder",
    "no_uncertainty_ablation",
    "full_model",
    "generative_extension",
    "classification_hard_threshold",
    "classification_binary",
    "logistic_regression_nn",
]


# ──────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("module5_test")

    B, N_atoms = 2, 20

    # Minimal fake batch
    def fake_batch(B=2, N=20, use_gnn=True):
        total = B * N
        batch_vec = torch.cat([torch.full((N,), b, dtype=torch.long) for b in range(B)])
        fb = {
            "x":          torch.randn(total, ATOM_FEAT_DIM),
            "edge_index": torch.randint(0, total, (2, total * 2)),
            "edge_attr":  torch.randn(total * 2, BOND_FEAT_DIM),
            "batch":      batch_vec,
            "physchem":   torch.randn(B, PHYSCHEM_DIM),
            "esm_pocket": torch.randn(B, 85, 1280),
            "confidence": torch.rand(B, 85),
            "protein_mask": torch.zeros(B, 85, dtype=torch.bool),
        }
        return fb

    errors = []
    for cid in ALL_CONFIG_IDS:
        try:
            model = build_model(cid)
            model.eval()
            fb = fake_batch()
            with torch.no_grad():
                if cid == "generative_extension":
                    mu, lv, cvae = model(fb, return_cvae=True)
                    assert mu.shape == (B, 1)
                    assert cvae["mu_z"].shape[1] == model.cfg.cvae_latent_dim
                elif model.cfg.task_type == "classification":
                    logits = model(fb)
                    assert logits.shape == (B, 1), f"logits.shape={logits.shape}"
                else:
                    mu, lv = model(fb)
                    assert mu.shape == (B, 1), f"mu.shape={mu.shape}"
                    assert lv.shape == (B, 1), f"lv.shape={lv.shape}"
            shape = tuple(logits.shape) if model.cfg.task_type == "classification" else tuple(mu.shape)
            log.info("  ✓  %-50s  out=%s", cid, shape)
        except Exception as e:
            errors.append((cid, str(e)))
            log.error("  ✗  %-50s  ERROR: %s", cid, e)

    if errors:
        print(f"\n{len(errors)} configs FAILED:")
        for cid, err in errors:
            print(f"  {cid}: {err}")
    else:
        print(f"\nAll {len(ALL_CONFIG_IDS)} model configurations passed ✓")
