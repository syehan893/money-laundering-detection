from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        fn_cost: float = 1.0,
        fp_cost: float = 1.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.fn_cost = fn_cost
        self.fp_cost = fp_cost
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets.clamp(0.0, 1.0)
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p = torch.sigmoid(logits)
        p_t = targets * p + (1 - targets) * (1 - p)

        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)

        cost_t = targets * self.fn_cost + (1 - targets) * self.fp_cost

        focal_weight = alpha_t * cost_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class EdgeGATModel(nn.Module):
    def __init__(
        self,
        node_feat_dim: int = 7,
        edge_feat_dim: int = 8,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.3,
        use_layer_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()

        if num_layers < 2:
            raise ValueError("num_layers must be >= 2")

        self.dropout = dropout
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.gat_layers = nn.ModuleList()
        self.gat_norms = nn.ModuleList()

        self.gat_layers.append(
            GATConv(
                in_channels=node_feat_dim,
                out_channels=hidden_dim,
                heads=num_heads,
                dropout=dropout,
                concat=True,
            )
        )

        for i in range(1, num_layers - 1):
            self.gat_layers.append(
                GATConv(
                    in_channels=hidden_dim * num_heads,
                    out_channels=hidden_dim,
                    heads=1,
                    dropout=dropout,
                    concat=False,
                )
            )

        last_in_channels = hidden_dim * num_heads if num_layers == 2 else hidden_dim
        self.gat_layers.append(
            GATConv(
                in_channels=last_in_channels,
                out_channels=hidden_dim,
                heads=1,
                dropout=dropout,
                concat=False,
            )
        )

        for i in range(num_layers):
            out_dim = hidden_dim * num_heads if i == 0 else hidden_dim
            if use_layer_norm:
                self.gat_norms.append(nn.LayerNorm(out_dim))
            else:
                self.gat_norms.append(nn.BatchNorm1d(out_dim))

        node_emb_dim = hidden_dim

        edge_proj_dim = 32
        self.edge_transform = nn.Sequential(
            nn.Linear(edge_feat_dim, edge_proj_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

        classifier_input_dim = node_emb_dim * 2 + edge_proj_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 64),
            nn.ELU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

        self.edge_chunk_size = 200_000

    def _gat_forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.gat_norms)):
            h_out = gat(h, edge_index)
            h_out = norm(h_out)
            h_out = F.elu(h_out)
            h_out = F.dropout(h_out, p=self.dropout, training=self.training)

            if self.use_residual and i > 0 and h.shape == h_out.shape:
                h_out = h_out + h

            h = h_out
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self._gat_forward(x, edge_index)

        src, dst = edge_index[0], edge_index[1]
        num_edges = src.shape[0]
        chunk = self.edge_chunk_size
        all_logits = []

        for i in range(0, num_edges, chunk):
            end = min(i + chunk, num_edges)
            src_emb = h[src[i:end]]
            dst_emb = h[dst[i:end]]
            edge_feat = self.edge_transform(edge_attr[i:end])
            edge_repr = torch.cat([src_emb, dst_emb, edge_feat], dim=1)
            logits = self.classifier(edge_repr).squeeze(-1)
            all_logits.append(logits)

        return torch.cat(all_logits)

    def predict(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward(x, edge_index, edge_attr)
        return torch.sigmoid(logits)

    def get_node_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            return self._gat_forward(x, edge_index)


def get_risk_category(prob: float) -> str:
    if prob < 0.30:
        return "Low"
    elif prob < 0.70:
        return "Moderate"
    elif prob < 0.90:
        return "High"
    else:
        return "Critical"


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_confusion_matrix_rates(
    tn: int, fp: int, fn: int, tp: int
) -> dict:
    fpr = fp / max((tn + fp), 1)
    fnr = fn / max((tp + fn), 1)
    tpr = tp / max((tp + fn), 1)
    tnr = tn / max((tn + fp), 1)
    return {
        "fpr": fpr,
        "fnr": fnr,
        "tpr": tpr,
        "tnr": tnr,
        "precision": tp / max((tp + fp), 1),
        "recall": tpr,
        "accuracy": (tp + tn) / max((tp + tn + fp + fn), 1),
    }


if __name__ == "__main__":
    print("EdgeGATModel — Architecture Summary")
    print("=" * 50)
    model = EdgeGATModel(node_feat_dim=7, edge_feat_dim=8, num_layers=3)
    print(model)
    print(f"\nTrainable parameters: {count_parameters(model):,}")

    x = torch.randn(100, 7)
    edge_index = torch.randint(0, 100, (2, 500))
    edge_attr = torch.randn(500, 8)

    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        probs = model.predict(x, edge_index, edge_attr)
    print(f"Logits shape: {logits.shape}")
    print(f"Logits range: [{logits.min():.4f}, {logits.max():.4f}]")
    print(f"Probs shape: {probs.shape}")
    print(f"Probs range: [{probs.min():.4f}, {probs.max():.4f}]")
    print("\n[OK] Model sanity check passed!")
