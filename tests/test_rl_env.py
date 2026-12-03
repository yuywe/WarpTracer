"""Batched episodes on the bridge figure eight, wrapped progress and Torch stream ownership."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
import warp as wp
from warptracer.rl_env import EpisodeConfig, RacingEnv

DEVICES = ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not wp.is_cuda_available() or not torch.cuda.is_available(), reason='CUDA unavailable'))]


def place(env, index, offset=0., turn=0., speed=0.):
    """Put car 0 on route sample `index`, `offset` m to its left, turned `turn` rad."""
    pose = env.track.path(env.sim.drive.ride_height(env.sim.vehicle))[index].copy()
    qx, qy, qz, qw = pose[3:]
    heading = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    pose[:2] += offset * np.array([-np.sin(heading), np.cos(heading)])
    pose[3:] = 0, 0, np.sin((heading + turn) / 2), np.cos((heading + turn) / 2)
    env.sim.state.body_q.assign(pose[None])
    env.sim.lean_motion.assign(np.array([[speed, 0, 0, heading + turn]], np.float32))
    env.layers.assign(np.array([env.track.route_layers[index]], np.int32))
    env.route_index.assign(np.array([index], np.int32))


@pytest.mark.parametrize('device', DEVICES)
def test_timeout_has_fresh_final_observation_and_only_resets_finished_car(device):
    env = RacingEnv(EpisodeConfig(num_envs=3, max_steps=4), device=device)
    env.tensors['lengths'][1] = 3
    before = env.tensors['episodes'].clone()
    env.step(torch.ones(3, 2, device=env.torch_device) * .3)
    assert env.tensors['terminated'].tolist() == [0, 0, 0]
    assert env.tensors['truncated'].tolist() == [0, 1, 0]
    assert env.tensors['episodes'].tolist() == (before + torch.tensor([0, 1, 0], device=env.torch_device)).tolist()
    assert env.tensors['lengths'].tolist() == [1, 0, 1]
    assert not torch.equal(env.observation[1], env.final_observation[1])
    torch.testing.assert_close(env.observation[[0, 2]], env.final_observation[[0, 2]])
    assert env.observation[1, 108].item() == pytest.approx(env.config.start_speed/env.config.max_speed)


@pytest.mark.parametrize('device', DEVICES)
def test_collision_is_terminal_and_penalized_even_if_timeout_coincides(device):
    env = RacingEnv(EpisodeConfig(num_envs=1, max_steps=1), device=device)
    # On the flat ground straight, 0.7 m left of center, driving straight at the 1 m wall.
    place(env, 0, offset=.7, turn=np.pi / 2, speed=5.)
    _, reward, term, trunc = env.step(torch.tensor([[0., 1.]], device=env.torch_device))
    assert term[0] == 1 and trunc[0] == 0 and env.tensors['reason'][0] == 1
    assert reward[0] == -env.config.collision_penalty
    assert env.tensors['finished_length'][0] == 1 and env.tensors['lengths'][0] == 0
    assert torch.isfinite(env.observation).all()


def test_progress_wraps_signed_and_lap_completion_continues_the_episode():
    env = RacingEnv(EpisodeConfig(num_envs=1, start_speed=0), device='cpu')
    # Standing at the route's start, just past the line from the previous lap's end.
    place(env, 0)
    env.tensors['previous'][0] = 2*np.pi-.01
    env.step(torch.zeros(1, 2))
    assert env.tensors['progress'][0].item() == pytest.approx(.01, abs=1e-3)
    assert env.tensors['reward'][0] > 0
    env.tensors['progress'][0] = 2*np.pi+.01
    env.step(torch.zeros(1, 2))
    assert env.tensors['lap_completed'][0] == 1 and env.tensors['laps'][0] == 1
    assert env.tensors['reason'][0] == 0 and env.tensors['terminated'][0] == 0
    assert env.tensors['done'][0] == 0 and env.tensors['finished_laps'][0] == 0


@pytest.mark.parametrize('device', DEVICES)
def test_each_lap_pays_its_bonus_once(device):
    config = EpisodeConfig(num_envs=1, start_speed=0, stall_steps=10000)
    env = RacingEnv(config, device=device)
    actions = torch.zeros(1, 2, device=env.torch_device)

    def reward_at(progress):
        env.tensors['progress'][0] = progress
        env.step(actions)
        return env.tensors['reward'][0].item(), env.tensors['lap_completed'][0].item()

    assert reward_at(2*np.pi-.01)[1] == 0
    reward, lap = reward_at(2*np.pi+.01)
    assert lap == 1 and reward == pytest.approx(config.lap_bonus, abs=.5)
    # Still past the line, then rolled back and re-crossed: no second payment.
    assert reward_at(2*np.pi+.02)[1] == 0
    assert reward_at(2*np.pi-.5)[1] == 0
    reward, lap = reward_at(2*np.pi+.5)
    assert lap == 0 and abs(reward) < .5
    assert env.tensors['laps'][0] == 1
    # The next lap's line pays again.
    reward, lap = reward_at(4*np.pi+.01)
    assert lap == 1 and reward == pytest.approx(config.lap_bonus, abs=.5)
    assert env.tensors['laps'][0] == 2 and env.tensors['terminated'][0] == 0


@pytest.mark.parametrize('device', DEVICES)
def test_time_limit_ends_a_multi_lap_episode_and_clears_its_laps(device):
    env = RacingEnv(EpisodeConfig(num_envs=2, start_speed=0, max_steps=3), device=device)
    actions = torch.zeros(2, 2, device=env.torch_device)
    env.tensors['progress'][0] = 2*np.pi+.01
    env.step(actions)
    env.tensors['progress'][0] = 4*np.pi+.01
    env.step(actions)
    assert env.tensors['laps'].tolist() == [2, 0]
    _, _, terminated, truncated = env.step(actions)
    assert terminated.tolist() == [0, 0] and truncated.tolist() == [1, 1]
    assert env.tensors['reason'].tolist() == [3, 3]
    assert env.tensors['finished_laps'][0].item() == pytest.approx(2, abs=.01)
    assert env.tensors['laps'].tolist() == [0, 0] and env.tensors['progress'].tolist() == [0, 0]


@pytest.mark.parametrize('device', DEVICES)
def test_a_crash_on_the_lap_line_pays_no_bonus(device):
    config = EpisodeConfig(num_envs=1, start_speed=0)
    env = RacingEnv(config, device=device)
    env.tensors['progress'][0] = 2*np.pi+.01
    # Non-finite motion is a failure the environment detects on this same step.
    env.sim.lean_motion.assign(np.array([[np.nan, 0, 0, 0]], np.float32))
    env.step(torch.zeros(1, 2, device=env.torch_device))
    assert env.tensors['reward'][0].item() == -config.collision_penalty
    assert env.tensors['lap_completed'][0] == 0 and env.tensors['terminated'][0] == 1


@pytest.mark.parametrize('device', DEVICES)
def test_eager_graph_episode_and_seed_parity(device):
    config = EpisodeConfig(num_envs=8, max_steps=7, seed=9)
    a, b = [RacingEnv(config, device=device, backend=backend) for backend in ('eager', 'graph')]
    rng = np.random.default_rng(3)
    for _ in range(20):
        actions = torch.tensor(rng.uniform(-1,1,(8,2)),dtype=torch.float32,device=a.torch_device)
        x = tuple(v.clone() for v in a.step(actions)); y = b.step(actions)
        for xv, yv in zip(x,y): torch.testing.assert_close(xv,yv,atol=2e-5,rtol=2e-5)
    assert (a.tensors['episodes'] == 3).all()  # initial + two timeouts
    for env in (a,b):
        env.reset()
    torch.testing.assert_close(a.observation,b.observation)


@pytest.mark.skipif(not wp.is_cuda_available() or not torch.cuda.is_available(), reason='CUDA unavailable')
def test_nondefault_torch_stream_orders_actions_physics_and_observations():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        env = RacingEnv(EpisodeConfig(num_envs=4), device='cuda:0')
        actions = torch.zeros(4,2,device='cuda:0'); actions[:,1] = 1
        env.step(actions)
        copied = env.observation.clone()
    torch.cuda.current_stream().wait_stream(stream)
    assert (copied[:,108] > env.config.start_speed/env.config.max_speed).all()


@pytest.mark.parametrize('device', DEVICES)
def test_4096_car_episode_masks_and_buffer_shapes(device):
    env = RacingEnv(EpisodeConfig(num_envs=4096, max_steps=4), device=device)
    indices = torch.tensor([0,257,1023,4095], device=env.torch_device)
    env.tensors['lengths'][indices] = 3
    env.step(torch.zeros(4096,2,device=env.torch_device))
    assert env.observation.shape == (4096,116)
    assert env.tensors['truncated'].sum().item() == 4
    assert (env.tensors['episodes'][indices] == 2).all()
    assert env.tensors['terminated'].sum().item() == 0
    mask = torch.ones(4096,dtype=torch.bool,device=env.torch_device); mask[indices] = False
    torch.testing.assert_close(env.observation[mask],env.final_observation[mask])
    assert torch.isfinite(env.observation).all()


def test_nonfinite_motion_terminates_and_resets_without_nan_observations():
    env = RacingEnv(EpisodeConfig(num_envs=1),device='cpu')
    env.sim.lean_motion.assign(np.array([[float('nan'),0,0,0]],np.float32))
    _,reward,term,trunc = env.step(torch.zeros(1,2))
    assert term[0] == 1 and trunc[0] == 0 and env.tensors['reason'][0] == 5
    assert reward[0] == -env.config.collision_penalty
    assert torch.isfinite(env.observation).all() and torch.isfinite(env.final_observation).all()
    assert torch.isfinite(env.tensors['finished_laps']).all()
    assert np.isfinite(env.sim.state.body_q.numpy()).all()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backend', ['eager', 'graph'])
def test_recording_mode_retains_terminal_pose_and_scan_without_respawn(device, backend):
    env = RacingEnv(EpisodeConfig(num_envs=1, max_steps=1), device=device,
                    backend=backend, auto_reset=False)
    initial = env.sim.state.body_q.numpy().copy()
    env.step(torch.tensor([[0., 1.]], device=env.torch_device))
    assert env.tensors['truncated'][0] == 1
    assert env.tensors['episodes'][0] == 1 and env.tensors['lengths'][0] == 1
    assert env.tensors['progress'][0] > 0
    assert np.linalg.norm(env.sim.state.body_q.numpy()[0, :3] - initial[0, :3]) < .02
    torch.testing.assert_close(env.observation, env.final_observation)


def test_actions_move_setpoints_at_warporacer_rates_within_limits():
    env = RacingEnv(EpisodeConfig(num_envs=1), device='cpu')
    c = env.config
    commands = lambda: env.sim.device_commands.numpy()[0]
    assert tuple(commands()) == (0, 0, 0, c.start_speed)  # straight, at the spawn speed
    place(env, 0, speed=3.)
    env.sim.device_commands.assign(np.array([[0, 0, 0, 3.]], np.float32))
    env.step(torch.tensor([[1., 1.]]))
    # One 1/60 s transition at full rate; throttle and brake are left to the speed loop.
    np.testing.assert_allclose(commands(), [0, 0, c.steering_setpoint_rate / 60, 3 + c.speed_setpoint_rate / 60],
                               rtol=1e-5)
    obs = env.observation[0]
    assert obs[114].item() == pytest.approx(commands()[2] / env.sim.drive.max_steering, rel=1e-5)
    assert obs[115].item() == pytest.approx(commands()[3] / c.max_speed, rel=1e-5)
    held = commands().copy()
    env.step(torch.tensor([[float('nan'), 1.]]))
    np.testing.assert_allclose(commands()[2:], held[2:], rtol=1e-6)  # nonfinite actions hold the setpoints
    for _ in range(40):
        env.step(torch.tensor([[1., -1.]]))
    assert commands()[2] == pytest.approx(env.sim.drive.max_steering)  # steering saturates
    assert commands()[3] == pytest.approx(c.min_speed)  # the speed setpoint has a floor


def test_speed_setpoint_leads_actual_speed_by_at_most_speed_lead():
    env = RacingEnv(EpisodeConfig(num_envs=1), device='cpu')
    place(env, 0, speed=0.)
    env.sim.device_commands.assign(np.array([[0, 0, 0, 1.9]], np.float32))
    env.step(torch.tensor([[0., 1.]]))
    # The car barely moves in one step, so the setpoint stops near 0 + speed_lead.
    speed = env.sim.lean_motion.numpy()[0, 0]
    assert env.sim.device_commands.numpy()[0, 3] <= max(speed, 0) + env.config.speed_lead + 1e-6


def test_cars_pay_for_coming_within_the_wall_margin():
    rewards, gaps = [], []
    for offset in (0., .65):  # on the bridge's 2 m road: center, then about 11 cm from the wall
        env = RacingEnv(EpisodeConfig(num_envs=1), device='cpu')
        place(env, 0, offset=offset, speed=1.)
        env.sim.device_commands.assign(np.array([[0, 0, 0, 1.]], np.float32))
        env.step(torch.zeros(1, 2))  # the first step's progress jumps from the spawn to the placed pose
        env.step(torch.zeros(1, 2))
        rewards.append(env.tensors['reward'][0].item())
        gaps.append(env.tensors['wall_distance'][0].item())
    c = env.config
    assert gaps[0] > c.wall_margin and 0 < gaps[1] < c.wall_margin
    # Same progress at the same speed, so the difference is the wall penalty alone.
    expected = c.wall_penalty * ((c.wall_margin - gaps[1]) / c.wall_margin) ** 2
    assert rewards[0] - rewards[1] == pytest.approx(expected, rel=.05)
