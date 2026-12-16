"""Lineage of reused runs and a short proof that both networks can reduce loss."""

from __future__ import annotations

import torch

from src.lineage import index_results, physical_source, run_label
from src.models import PlanktonResNet, build_model


def test_reused_row_resolves_to_the_completed_source():
    source = {
        "experiment_id": "E13",
        "fold": 2,
        "seed": 42,
        "eval_split": "cv_val",
        "amp": True,
        "status": "completed",
        "reused_from": None,
    }
    citation = {
        "experiment_id": "E20T3",
        "fold": 2,
        "seed": 42,
        "eval_split": "cv_val",
        "amp": True,
        "status": "skipped_duplicate",
        "reused_from": run_label(source),
    }
    indexed = index_results([source, citation])
    resolved = physical_source(citation, indexed)
    assert run_label(resolved) == run_label(source)
    assert resolved["status"] == "completed"


def test_a_citation_is_not_counted_as_its_own_training():
    source = {
        "experiment_id": "E13",
        "fold": 0,
        "seed": 42,
        "eval_split": "cv_val",
        "amp": True,
        "status": "completed",
    }
    citation = {
        "experiment_id": "E20T3",
        "fold": 0,
        "seed": 42,
        "eval_split": "cv_val",
        "amp": True,
        "status": "skipped_duplicate",
        "reused_from": run_label(source),
    }
    indexed = index_results([source, citation])
    names = {run_label(physical_source(row, indexed)) for row in (source, citation)}
    assert names == {run_label(source)}


def _loss_falls(model: torch.nn.Module, steps: int = 40) -> tuple[float, float]:
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(12, 3, 224, 224, generator=generator)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-3, weight_decay=0.0)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses[0], min(losses[-5:])


def test_plankton_resnet_loss_falls_on_a_balanced_batch():
    torch.manual_seed(11)
    first, last = _loss_falls(PlanktonResNet(3, dropout=0.0))
    assert last < first


def test_frozen_resnet_head_loss_falls_on_a_balanced_batch():
    torch.manual_seed(11)
    model = build_model("resnet18", 3, pretrained=False, strategy="feature_extraction")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable == ["fc.weight", "fc.bias"]
    first, last = _loss_falls(model)
    assert last < first
