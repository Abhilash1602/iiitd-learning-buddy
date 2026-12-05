"""Train a heterogeneous GNN for placement link prediction.

Target edge:
('student', 'placed_at', 'company')

Input:
data/processed/hetero_graph.pt

Output:
models/gcn_placement_model.pth
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.transforms import ToUndirected

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_GRAPH_PATH = ROOT_DIR / "data" / "processed" / "hetero_graph.pt"
MODEL_OUTPUT_DIR = ROOT_DIR / "models"
MODEL_OUTPUT_PATH = MODEL_OUTPUT_DIR / "gcn_placement_model.pth"

TARGET_EDGE_TYPE = ("student", "placed_at", "company")
TARGET_REV_EDGE_TYPE = ("company", "rev_placed_at", "student")


class GNNEncoder(nn.Module):
    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), hidden_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class EdgeDecoder(nn.Module):
    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self,
        z_student: torch.Tensor,
        z_company: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_label_index
        edge_embeddings = torch.cat([z_student[src], z_company[dst]], dim=-1)
        logits = self.mlp(edge_embeddings).view(-1)
        return logits


class HeteroPlacementModel(nn.Module):
    def __init__(self, metadata: tuple[list[str], list[tuple[str, str, str]]], hidden_channels: int = 16) -> None:
        super().__init__()
        base_encoder = GNNEncoder(hidden_channels=hidden_channels)
        self.encoder = to_hetero(base_encoder, metadata=metadata, aggr="sum")
        self.decoder = EdgeDecoder(hidden_channels=hidden_channels)

    def forward(self, data) -> torch.Tensor:
        z_dict = self.encoder(data.x_dict, data.edge_index_dict)
        edge_label_index = data[TARGET_EDGE_TYPE].edge_label_index
        logits = self.decoder(z_dict["student"], z_dict["company"], edge_label_index)
        return logits


def compute_auc_roc_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute binary AUC-ROC without external dependencies.

    Uses pairwise ranking between positive and negative scores:
    AUC = P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg)
    """
    probs = torch.sigmoid(logits).detach().cpu()
    labels = labels.detach().cpu().to(torch.long)

    pos_scores = probs[labels == 1]
    neg_scores = probs[labels == 0]

    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return float("nan")

    greater = (pos_scores[:, None] > neg_scores[None, :]).float().mean()
    equal = (pos_scores[:, None] == neg_scores[None, :]).float().mean()
    auc = greater + 0.5 * equal
    return float(auc.item())


@torch.no_grad()
def evaluate(model: nn.Module, split_data, device: torch.device) -> tuple[float, float]:
    model.eval()
    split_data = split_data.to(device)

    logits = model(split_data)
    labels = split_data[TARGET_EDGE_TYPE].edge_label.float()
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    auc = compute_auc_roc_from_logits(logits, labels)
    return float(loss.item()), auc


def main() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not PROCESSED_GRAPH_PATH.exists():
        raise FileNotFoundError(f"Input graph not found: {PROCESSED_GRAPH_PATH}")

    print(f"Loading HeteroData from: {PROCESSED_GRAPH_PATH}")
    data = torch.load(PROCESSED_GRAPH_PATH, map_location="cpu", weights_only=False)
    data = ToUndirected()(data)
    print("Loaded graph metadata:", data.metadata())
    print("Target edge count before split:", data[TARGET_EDGE_TYPE].edge_index.shape[1])

    split_transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=False,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0,
        edge_types=TARGET_EDGE_TYPE,
        rev_edge_types=TARGET_REV_EDGE_TYPE,
    )

    train_data, val_data, test_data = split_transform(data)

    print("Split summary:")
    print("train edge_label_index:", train_data[TARGET_EDGE_TYPE].edge_label_index.shape)
    print("train edge_label:", train_data[TARGET_EDGE_TYPE].edge_label.shape)
    print("val edge_label_index:", val_data[TARGET_EDGE_TYPE].edge_label_index.shape)
    print("val edge_label:", val_data[TARGET_EDGE_TYPE].edge_label.shape)
    print("test edge_label_index:", test_data[TARGET_EDGE_TYPE].edge_label_index.shape)
    print("test edge_label:", test_data[TARGET_EDGE_TYPE].edge_label.shape)

    model = HeteroPlacementModel(metadata=data.metadata(), hidden_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)

    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    patience = 20

    print("Starting training for 200 epochs with early stopping (patience=20)...")
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()

        logits = model(train_data)
        labels = train_data[TARGET_EDGE_TYPE].edge_label.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()

        val_loss, val_auc = evaluate(model, val_data, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {loss.item():.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val AUC-ROC: {val_auc:.4f}"
            )

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered at epoch {epoch:03d} after "
                f"{patience} epochs without val loss improvement."
            )
            break

    if best_state_dict is None:
        raise RuntimeError("Early stopping failed to capture a best model state.")

    model.load_state_dict(best_state_dict)
    print(f"Restored best model from epoch {best_epoch:03d} with val loss {best_val_loss:.4f}")

    test_loss, test_auc = evaluate(model, test_data, device)
    print(f"Final Test Loss: {test_loss:.4f}")
    print(f"Final Test AUC-ROC: {test_auc:.4f}")

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_OUTPUT_PATH)
    print(f"Saved trained model weights to: {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()