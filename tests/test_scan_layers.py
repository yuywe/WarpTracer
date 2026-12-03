"""Layered tracks imported from per-layer Cartographer maps (warptracer_bridge's export)."""
import json

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import binary_dilation

from warptracer.layers import LayeredTrack, figure_eight_bridge
from warptracer.maps import load_map
from warptracer.scene import Vehicle


def save_layered_map(folder, track, laps=1.2, start=0):
    """What export_maps and layer_mapper save after driving the track's route."""
    names = []
    for layer in range(track.layer_count):
        road = track.free[layer]
        walls = binary_dilation(road, iterations=2) & ~road & ~track.seam[layer]
        pixels = np.full(road.shape, 205, np.uint8)
        pixels[road], pixels[walls] = 254, 0
        Image.fromarray(pixels.T[::-1]).save(folder / f"track_layer_{layer}.pgm")
        (folder / f"track_layer_{layer}.yaml").write_text(
            f"image: track_layer_{layer}.pgm\nmode: trinary\nresolution: {track.resolution}\n"
            f"origin: [{track.origin[0]}, {track.origin[1]}, 0]\nnegate: 0\n"
            "occupied_thresh: 0.65\nfree_thresh: 0.25\n")
        names.append(f"track_layer_{layer}.yaml")
    route, n = track.route, len(track.route)
    index = (start + np.arange(int(laps * n))) % n
    ahead = route[(index + 1) % n] - route[index]
    path = {"time": (np.arange(len(index)) / 60).tolist(), "x": route[index, 0].tolist(),
            "y": route[index, 1].tolist(), "yaw": np.arctan2(ahead[:, 1], ahead[:, 0]).tolist(),
            "pitch": np.arctan2(ahead[:, 2], np.linalg.norm(ahead[:, :2], axis=1)).tolist(),
            "layer": track.route_layers[index].tolist()}
    sidecar = folder / "track_layers.json"
    sidecar.write_text(json.dumps({"layers": track.layer_count, "frames": [[0, 0, 0]] * track.layer_count,
                                   "maps": names, "path": path}))
    return sidecar


@pytest.fixture(scope="module")
def truth():
    return figure_eight_bridge()


@pytest.fixture(scope="module")
def imported(truth, tmp_path_factory):
    return load_map(save_layered_map(tmp_path_factory.mktemp("map"), truth))


def test_heights_come_from_the_lap_pitch(truth, imported):
    assert isinstance(imported, LayeredTrack) and imported.name == "track"
    assert imported.route_length == pytest.approx(truth.route_length, rel=.01)
    assert imported.route[:, 2].max() == pytest.approx(truth.route[:, 2].max(), abs=.02)
    for layer in (0, 1):
        on = imported.route[imported.route_layers == layer]
        np.testing.assert_allclose(imported.height_at(layer, on), truth.height_at(layer, on), atol=.02)


def test_roads_follow_the_mapped_walls_and_meet_at_seams(truth, imported):
    imported.validate_vehicle(Vehicle())
    for layer in (0, 1):
        road = imported.free[layer, 4:-4, 4:-4]
        expected = truth.free[layer]
        assert (road & expected).sum() / (road | expected).sum() > .85
        # Both layers are road at one height where the ramps meet the floor.
        other = imported.free[1 - layer]
        assert (imported.seam[layer] & other & imported.free[layer]).sum() * imported.resolution ** 2 > 1


def test_lap_starts_and_ends_on_the_floor(truth, tmp_path):
    bridge_start = int(np.flatnonzero(truth.route_layers == 1)[len(truth.route) // 8])
    with pytest.raises(ValueError, match="Start mapping on the floor"):
        load_map(save_layered_map(tmp_path, truth, start=bridge_start))
    with pytest.raises(ValueError, match="never comes back"):
        load_map(save_layered_map(tmp_path, truth, laps=.9))


def test_ppo_smoke_trains_on_an_imported_map(truth, tmp_path):
    torch = pytest.importorskip("torch")
    from warptracer.train import main as train
    output = tmp_path / "ppo"
    train(["smoke", "--updates", "1", "--map", str(save_layered_map(tmp_path, truth)), "--output", str(output)])
    state = torch.load(output / "checkpoint.pt", weights_only=True)
    assert state["environment"]["track"]["kind"] == "layered" and "heights" in state["environment"]["track"]
