"""Training recovery and policy replay at episode boundaries."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from warptracer.ppo import PPO, PPOConfig
from warptracer.rl_env import RacingEnv, EpisodeConfig
from warptracer.train import main, evaluate, save_checkpoint

torch.set_num_threads(2)


def test_evaluation_records_initial_and_terminal_state_for_one_step_episode(tmp_path):
    env = RacingEnv(EpisodeConfig(num_envs=1, max_steps=1), device="cpu")
    trainer = PPO(env, PPOConfig(rollout_steps=8, hidden=16))
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(trainer, checkpoint)
    output = tmp_path / "evaluation"
    evaluate([str(checkpoint), "--device", "cpu", "--output", str(output)])
    metrics = json.loads(output.with_suffix(".json").read_text())
    assert metrics["termination_reason"] == 3 and metrics["transitions"] == 1
    assert metrics["completed_laps"] == 0 and metrics["lap_times"] == [] and not metrics["successful_lap"]
    assert output.with_suffix(".npz").exists()
    with np.load(output.with_suffix(".npz")) as recording:
        np.testing.assert_allclose(recording["times"], [0, 1/60])
        assert recording["poses"].shape == (2, 7)
        assert np.linalg.norm(recording["poses"][1, :3] - recording["poses"][0, :3]) < .02


def test_interrupt_during_first_update_preserves_initial_checkpoint(tmp_path, monkeypatch):
    def interrupt(self):
        raise KeyboardInterrupt
    monkeypatch.setattr(PPO, "iterate", interrupt)
    main(["smoke", "--output", str(tmp_path)])
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert state["iteration"] == 0 and state["global_step"] == 0


def test_resume_removes_log_suffix_beyond_saved_update(tmp_path):
    main(["smoke", "--updates", "1", "--output", str(tmp_path)])
    log = tmp_path / "training.jsonl"
    with log.open("a") as stream:
        stream.write(json.dumps({"iteration": 2, "transitions": 512}) + "\n")
        stream.write('{"iteration":')  # an interrupted log write is also discarded
    main(["smoke", "--updates", "1", "--resume", str(tmp_path / "checkpoint.pt"), "--output", str(tmp_path)])
    assert [json.loads(line)["iteration"] for line in log.read_text().splitlines()] == [1, 2]


class _Terminal:
    def isatty(self):
        return True


def test_wandb_choice_asks_only_at_a_terminal(monkeypatch):
    from warptracer import train
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert train._wants_wandb(False) is False and train._wants_wandb(True) is True
    assert train._wants_wandb(None) is False  # pytest's stdin is not a terminal
    monkeypatch.setattr("sys.stdin", _Terminal())
    assert train._wants_wandb(None) is True
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert train._wants_wandb(None) is False


def test_wandb_run_gets_every_update_and_the_final_evaluation(tmp_path, monkeypatch):
    from warptracer import train

    class Run:
        def __init__(self, **settings):
            self.settings, self.logs, self.finished = settings, [], False

        def log(self, data, step):
            self.logs.append((step, data))

        def finish(self, exit_code=0):
            self.finished = True

    class FakeWandb:
        runs = []

        @classmethod
        def init(cls, **settings):
            cls.runs.append(Run(**settings))
            return cls.runs[-1]

        @staticmethod
        def Video(path, format):
            return ("video", path)

    def fake_evaluate(argv):
        output = tmp_path / "evaluation"
        assert argv[argv.index("--output") + 1] == str(output) and "--video" in argv
        output.with_suffix(".json").write_text(json.dumps(
            {"completed_laps": 2, "return": 5.0, "simulated_seconds": 60.0, "lap_times": [12.0, 10.5],
             "closest_wall_m": .12}))
        output.with_suffix(".mp4").write_bytes(b"")

    monkeypatch.setattr(train, "_wandb_login", lambda: FakeWandb)
    monkeypatch.setattr(train, "evaluate", fake_evaluate)
    main(["smoke", "--updates", "2", "--wandb", "--output", str(tmp_path)])
    run, = FakeWandb.runs
    assert run.settings["project"] == "warptracer" and run.settings["config"]["preset"] == "smoke"
    updates = [data for _, data in run.logs if "approx_kl" in data]
    assert [data["iteration"] for data in updates] == [1, 2]
    assert all(value is not None for data in updates for value in data.values())
    steps = [step for step, _ in run.logs]
    assert steps == sorted(steps)
    final = run.logs[-1][1]
    assert final["evaluation/completed_laps"] == 2 and final["evaluation/best_lap_seconds"] == 10.5 and final["evaluation/closest_wall_m"] == .12
    assert final["evaluation/video"] == ("video", str((tmp_path / "evaluation").with_suffix(".mp4")))
    assert run.finished
