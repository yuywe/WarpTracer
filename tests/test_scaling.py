"""Batch indexing at PPO-sized batches."""
import numpy as np
import pytest
import warp as wp

from warptracer.benchmark import make_runner


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA driver unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
def test_4096_navigation_matches_independent_phases(device):
    options = dict(integrator="fused", track="bridge")
    batch = make_runner("navigation", "graph", device, 4, num_envs=4096, **options)
    car = make_runner("navigation", "graph", device, 4, num_envs=1, **options)
    track = batch.sim.track
    # Cars spread around the whole route, each on its sample's layer (both layers, ramps included).
    samples = np.linspace(0, len(track.route), 4096, endpoint=False).astype(int)
    batch.sim.initial_pose[:] = track.path(batch.sim.drive.ride_height(batch.sim.vehicle))[samples]
    batch.sim.initial_layers[:] = track.route_layers[samples]
    batch.reset()
    for _ in range(2):
        batch.advance()
    q, qd = batch.sim.snapshot()
    _, ranges, valid = batch.sim.lidar.snapshot()
    controls = batch.sim.applied_controls.numpy()
    assert np.isfinite(q).all() and np.isfinite(qd).all()
    assert not batch.sim.wall_contact_substeps.numpy().any()
    for index in (0, 257, 1023, 4095):
        car.sim.initial_pose[:] = batch.sim.initial_pose[index]
        car.sim.initial_layers[:] = batch.sim.initial_layers[index]
        car.reset()
        for _ in range(2):
            car.advance()
        single_q, single_qd = car.sim.snapshot()
        _, single_ranges, single_valid = car.sim.lidar.snapshot()
        np.testing.assert_allclose(q[index], single_q, atol=2e-5)
        np.testing.assert_allclose(qd[index], single_qd, atol=2e-5)
        np.testing.assert_allclose(controls[index], car.sim.applied_controls.numpy()[0], atol=2e-5)
        np.testing.assert_allclose(ranges[index], single_ranges, atol=2e-5)
        np.testing.assert_array_equal(valid[index], single_valid)
