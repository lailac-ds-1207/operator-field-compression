import math

import torch
from torch import nn

from operator_field_compression.baselines import grouped_symmetric_quantize, truncated_svd
from operator_field_compression.config import TrainConfig
from operator_field_compression.fields import (
    DirectBlockLookupField,
    IndependentBlockField,
    IndependentBlockLatentField,
    SharedBlockField,
    fake_quantized_copy,
)
from operator_field_compression.metrics import activation_distortion, parameter_bits, replaced_weights, weight_metrics
from operator_field_compression.targets import BlockStore, select_linear_weights
from operator_field_compression.training import fit_field, reconstruct


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleDict({"q_proj": nn.Linear(7, 5, bias=False)}) for _ in range(2)])


def make_store():
    model = TinyModel()
    specs, weights = select_linear_weights(model, [r"layers\.\d+\.q_proj$"], block_size=4)
    return specs, weights, BlockStore(specs, weights, 4)


def test_block_store_covers_edge_blocks():
    specs, weights, store = make_store()
    assert len(specs) == 2
    assert len(store) == 2 * math.ceil(5 / 4) * math.ceil(7 / 4)
    last = store.get(torch.tensor([len(store) - 1]))
    assert last["masks"].sum().item() == 3
    expected = weights[specs[-1].name][4:5, 4:7]
    assert torch.equal(last["values"].view(4, 4)[0, :3], expected[0])
    assert last["values"].view(4, 4)[:, 3:].count_nonzero() == 0


def test_fields_reconstruct_expected_shapes():
    specs, weights, store = make_store()
    device = torch.device("cpu")
    fields = [
        IndependentBlockField(specs, 4, hidden_dim=8, depth=2, fourier_bands=2),
        SharedBlockField(specs, 4, latent_dim=3, module_dim=2, hidden_dim=8, depth=2, fourier_bands=2),
        IndependentBlockLatentField(specs, 4, latent_dim=3, hidden_dim=8, depth=2),
        DirectBlockLookupField(specs, 4),
    ]
    for field in fields:
        candidate = reconstruct(field, store, device, batch_size=3)
        assert {name: value.shape for name, value in candidate.items()} == {
            name: value.shape for name, value in weights.items()
        }


def test_independent_field_supports_mixed_precision_assignment_and_backward():
    specs, _, store = make_store()
    field = IndependentBlockField(specs, 4, hidden_dim=8, depth=2, fourier_bands=2)
    batch = store.get(torch.arange(len(store)))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        prediction = field(batch["tensor_ids"], batch["row_ids"], batch["col_ids"])
        loss = prediction.square().mean()
    loss.backward()
    assert prediction.dtype == torch.float32
    assert all(parameter.grad is not None for parameter in field.parameters())


def test_direct_lookup_reconstructs_block_addressing_exactly():
    specs, weights, store = make_store()
    field = DirectBlockLookupField(specs, 4)
    all_blocks = store.get(torch.arange(len(store)))
    with torch.no_grad():
        field.blocks.weight.copy_(all_blocks["values"])
    candidate = reconstruct(field, store, torch.device("cpu"))
    assert weight_metrics(weights, candidate)["relative_weight_mse"] == 0.0


def test_rate_and_baselines_are_finite():
    weight = torch.randn(9, 7)
    quantized, quant_bits = grouped_symmetric_quantize(weight, bits=4, group_size=8)
    low_rank, svd_bits = truncated_svd(weight, rank_fraction=0.5)
    assert quantized.shape == weight.shape and quant_bits > 0
    assert low_rank.shape == weight.shape and svd_bits > 0
    metrics = weight_metrics({"w": weight}, {"w": quantized})
    assert 0 <= metrics["relative_weight_mse"] < 1
    assert metrics["reconstruction_energy_ratio"] > 0
    assert -1.000001 <= metrics["cosine_similarity"] <= 1.000001


def test_fake_quantized_field_keeps_parameter_count():
    specs, _, _ = make_store()
    field = SharedBlockField(specs, 4, 3, 2, 8, 2, 2)
    quantized = fake_quantized_copy(field, 4)
    parameter_count = sum(parameter.numel() for parameter in field.parameters())
    scale_count = sum(1 for _ in field.parameters())
    assert parameter_bits(quantized, 4) == parameter_count * 4 + scale_count * 16


def test_activation_distortion_and_weight_replacement():
    model = nn.ModuleDict({"proj": nn.Linear(3, 2, bias=False)})
    inputs = [torch.tensor([[0, 1, 2]], dtype=torch.long)]

    class Wrapper(nn.Module):
        def __init__(self, projection):
            super().__init__()
            self.proj = projection

        def forward(self, input_ids):
            return self.proj(input_ids.float())

    wrapper = Wrapper(model["proj"])
    original = wrapper.proj.weight.detach().clone()
    assert activation_distortion(wrapper, {"proj": original}, inputs, torch.device("cpu")) == 0.0
    replacement = torch.zeros_like(original)
    with replaced_weights(wrapper, {"proj": replacement}):
        assert wrapper.proj.weight.count_nonzero() == 0
    assert torch.equal(wrapper.proj.weight, original)


def test_epoch_sampling_visits_complete_store():
    specs, _, store = make_store()
    field = DirectBlockLookupField(specs, 4)
    config = TrainConfig(
        steps=0,
        epochs=2,
        sampling="epoch",
        loss="global_relative",
        batch_size=3,
        learning_rate=1e-2,
        weight_decay=0.0,
        log_every=100,
        amp=False,
    )
    history = fit_field(field, store, config, torch.device("cpu"), logger=lambda _: None)
    assert len(history) == 2 * math.ceil(len(store) / 3)
