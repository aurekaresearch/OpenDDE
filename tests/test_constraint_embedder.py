import pytest
import torch

from opendde.model.modules.embedders import ConstraintEmbedder


def test_generic_constraint_embedder_projects_the_five_distance_channels():
    embedder = ConstraintEmbedder(c_z=5)
    assert embedder() is None
    torch.testing.assert_close(
        embedder.distance_z_embedder.weight,
        torch.zeros_like(embedder.distance_z_embedder.weight),
    )

    with torch.no_grad():
        embedder.distance_z_embedder.weight.copy_(torch.eye(5))
    distance = torch.zeros(2, 2, 5)
    distance[0, 1] = torch.tensor([1.0, 0.1, 0.2, 1.0, 0.3])
    distance[1, 0, :3] = distance[0, 1, :3]
    pair = embedder({"distance": distance})

    assert pair.shape == (2, 2, 5)
    torch.testing.assert_close(pair, distance)


def test_zero_initialized_distance_projection_receives_gradient():
    embedder = ConstraintEmbedder(c_z=3)
    distance = torch.zeros(2, 2, 5)
    distance[0, 1] = torch.tensor([1.0, 0.1, 0.2, 1.0, 0.3])
    distance[1, 0, :3] = distance[0, 1, :3]
    embedder({"distance": distance}).sum().backward()
    assert torch.count_nonzero(embedder.distance_z_embedder.weight.grad) > 0


@pytest.mark.parametrize(
    "constraint,exception",
    [
        ({}, KeyError),
        ({"distance": torch.zeros(2, 3, 5)}, ValueError),
        ({"distance": torch.zeros(2, 2, 4)}, ValueError),
        ({"distance": torch.zeros(2, 2, 5, dtype=torch.long)}, TypeError),
    ],
)
def test_constraint_embedder_rejects_noncanonical_features(
    constraint: dict[str, torch.Tensor], exception: type[Exception]
):
    with pytest.raises(exception):
        ConstraintEmbedder(c_z=3)(constraint)
