"""Observable scan reactions and closed-loop navigation on the bridge across execution modes."""
import numpy as np
import pytest
import warp as wp

from warptracer.disparity import DisparityConfig, DisparityController, extend_disparities
from warptracer.execution import TransitionRunner
from warptracer.layers import figure_eight_bridge
from warptracer.lidar import LidarConfig
from warptracer.simulation import Simulation

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA driver unavailable"))]
BRIDGE = figure_eight_bridge()


def car(n=1, device="cpu", hz=60):
    return Simulation(track=BRIDGE, device=device, num_envs=n, lidar=LidarConfig(frequency=hz))


def spawn(sim, samples, offset=0., turn=0.):
    """Start the cars on these route samples and layers, offset m to the left, turned turn rad."""
    poses = BRIDGE.path(sim.drive.ride_height(sim.vehicle))[samples].copy()
    qx, qy, qz, qw = poses[:, 3:].T
    heading = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    poses[:, 0] -= offset * np.sin(heading)
    poses[:, 1] += offset * np.cos(heading)
    if turn:
        poses[:, 3:] = np.column_stack((0 * heading, 0 * heading, np.sin((heading + turn) / 2),
                                        np.cos((heading + turn) / 2)))
    sim.initial_pose[:] = poses
    sim.initial_layers[:] = BRIDGE.route_layers[samples]


@pytest.mark.parametrize("device", DEVICES)
def test_extension_covers_far_side_without_overwriting_closer_obstacles(device):
    # At 1 m, radius .28 covers one .3-radian sample on either side.
    raw = wp.array([[5, 5, 1, 5, 5, 5, 5], [5, 1, 5, .5, 5, 5, 5]], dtype=float, device=device)
    valid = wp.ones((2, 7), dtype=int, device=device)
    out = wp.empty_like(raw)
    wp.launch(extend_disparities, dim=(2, 7), inputs=[raw, valid, out, 7, .3, .28, .5, 6.], device=device)
    np.testing.assert_allclose(out.numpy()[0], [5, 1, 1, 1, 5, 5, 5])
    # The nearer .5 m obstacle extends two rays; overlapping extensions use min.
    np.testing.assert_allclose(out.numpy()[1], [1, .5, .5, .5, .5, .5, 5])
    np.testing.assert_array_equal(raw.numpy()[0], [5, 5, 1, 5, 5, 5, 5])


@pytest.mark.parametrize("device", DEVICES)
def test_scan_controls_turn_direction_and_invalid_scans_stop(device):
    sim = car(4, device)
    controller = DisparityController(sim)
    values = np.full((4, 108), 4., np.float32)
    angles = np.linspace(-135, 135, 108)
    values[0, angles > 0] = .7  # left blocked -> right
    values[1] = values[0, ::-1]  # right blocked -> left
    values[2] = .2  # too close to proceed
    values[3] = np.nan
    sim.lidar.result.values.assign(values)
    sim.lidar.result.valid.assign(np.ones_like(values, dtype=np.int32))
    controller.update()
    commands = sim.device_commands.numpy()
    assert commands[0, 2] < 0 < commands[1, 2]
    assert commands[0, 3] > 0 and commands[1, 3] > 0
    np.testing.assert_allclose(commands[0, 2], -commands[1, 2], atol=1e-6)
    np.testing.assert_array_equal(commands[2:, 3], 0)
    assert np.isfinite(commands).all()
    sim.lidar.result.valid.zero_()
    controller.update()
    np.testing.assert_array_equal(sim.device_commands.numpy()[:, 3], 0)


@pytest.mark.parametrize("device", DEVICES)
def test_missed_rays_count_as_open_space(device):
    sim = car(1, device)
    controller = DisparityController(sim)
    angles = np.linspace(-135, 135, 108)
    values = np.full((1, 108), 4., np.float32)
    valid = np.ones_like(values, dtype=np.int32)
    missed = (angles > 34) & (angles < 45)
    values[0, missed], valid[0, missed] = sim.lidar.config.far, 0
    sim.lidar.result.values.assign(values)
    sim.lidar.result.valid.assign(valid)
    controller.update()
    assert sim.device_commands.numpy()[0, 3] > 0
    assert controller.filtered.numpy()[0, missed].max() == controller.config.range_cap


@pytest.mark.parametrize("hz", [30, 40, 60])
def test_navigation_laps_without_wall_contacts(hz):
    sim = car(hz=hz)
    r = TransitionRunner(sim, backend="graph", integrator="fused", substeps=240 // hz, controller="disparity")
    poses = []
    for _ in range(45 * hz):
        r.advance()
        poses.append(sim.snapshot()[0])
    assert BRIDGE.route_progress(np.asarray(poses)) > 1  # excludes a controller that just stops
    assert sim.wall_contact_substeps.numpy()[0] == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend,integrator", [("eager", "unfused"), ("graph", "unfused"), ("eager", "fused"), ("graph", "fused")])
def test_distinct_batch_matches_independent_cars_and_reset(device, backend, integrator):
    sim = car(3, device)
    spawn(sim, [0, 300, 600])  # the floor, the climb and the deck
    batch = TransitionRunner(sim, backend=backend, integrator=integrator, controller="disparity")
    singles = []
    for i in range(3):
        s = car(device=device)
        s.initial_pose[:] = sim.initial_pose[i]
        s.initial_layers[:] = sim.initial_layers[i]
        singles.append(TransitionRunner(s, controller="disparity"))
    for _ in range(2):
        for r in [batch, *singles]:
            r.reset()
        for _ in range(300):
            for r in [batch, *singles]:
                r.advance()
        q, v = sim.snapshot()
        for i, single in enumerate(singles):
            sq, sv = single.sim.snapshot()
            np.testing.assert_allclose(q[i], sq, atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(v[i], sv, atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(sim.device_commands.numpy()[i], single.sim.device_commands.numpy()[0], atol=2e-4)
        assert not np.allclose(q[0], q[1])
        assert sim.steps == 1200


def test_brakes_before_front_wall_and_contact_counter_resets():
    sim = car()
    # On the flat ground straight, turned square to the road, 0.45 m from the wall ahead.
    spawn(sim, [0], offset=.3, turn=np.pi / 2)
    r = TransitionRunner(sim, backend="graph", integrator="fused", controller="disparity")
    sim.lean_motion.assign(np.array([[1, 0, 0, 0]], np.float32))
    r.advance()
    assert sim.applied_controls.numpy()[0, 1] > 0
    for _ in range(120):
        r.advance()
    assert sim.wall_contact_substeps.numpy()[0] == 0
    sim.wall_contact_substeps.assign(np.array([10], np.int32))
    r.reset()
    assert sim.wall_contact_substeps.numpy()[0] == 0


def test_unsupported_sensor_and_parameters_rejected():
    with pytest.raises(ValueError, match="LiDAR"):
        DisparityController(Simulation(device="cpu"))
    with pytest.raises(ValueError, match="closed tracks"):
        DisparityController(Simulation(device="cpu", lidar=LidarConfig()))
    with pytest.raises(ValueError, match="unrotated"):
        DisparityController(Simulation(track=BRIDGE, device="cpu",
                                       lidar=LidarConfig(mount_rpy=(0, 0, .2))))
    with pytest.raises(ValueError):
        DisparityConfig(max_speed=float("nan"))
    with pytest.raises(ValueError, match="search sector"):
        DisparityController(car(), DisparityConfig(search_degrees=.5))


@pytest.mark.parametrize("device", DEVICES)
def test_direct_controller_update_allows_manual_override(device):
    sim = car(device=device)
    controller = DisparityController(sim)
    controller.update()
    assert sim.device_commands.numpy()[0, 3] > 0
    sim.set_action(throttle=0, brake=0, steering=0)
    np.testing.assert_array_equal(sim.device_commands.numpy()[0], [0, 0, 0, -1])


def test_transition_recording_keeps_sensor_and_pose_timestamps():
    sim = car(hz=40)
    r = TransitionRunner(sim, controller="disparity", backend="graph", integrator="fused", substeps=6)
    tr = sim.run(1, record_fps=20, runner=r)
    np.testing.assert_allclose(tr.times, np.arange(21) / 20)
    np.testing.assert_allclose(tr.lidar.times, np.arange(41) / 40)
    assert tr.actions.shape == (21, 3)
    assert tr.lidar.ranges.shape == (41, 108)
    assert tr.metadata["controller"] == "disparity"
    assert tr.metadata["wall_contact_substeps"] == 0
    assert np.linalg.norm(tr.poses[-1, :2] - tr.poses[0, :2]) > .1
    headless = sim.run(1, record=False, runner=r)
    np.testing.assert_allclose(headless.poses[-1], tr.poses[-1], atol=1e-6)
