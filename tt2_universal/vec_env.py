from __future__ import annotations

import multiprocessing as mp
import pickle
import traceback
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cloudpickle as _serializer
except ImportError:  # pragma: no cover - cloudpickle ships with gymnasium/sb3
    _serializer = pickle  # type: ignore[assignment]


_ERROR_TAG = "__tt2_worker_error__"


def _stack_obs(obs_list: Sequence[Any]) -> Any:
    first = obs_list[0]
    if isinstance(first, dict):
        return {key: np.stack([obs[key] for obs in obs_list], axis=0) for key in first}
    return np.stack(obs_list, axis=0)


def _unwrap_reply(reply: Any) -> Any:
    if isinstance(reply, tuple) and len(reply) == 2 and reply[0] == _ERROR_TAG:
        raise RuntimeError(f"TT2SubprocVecEnv worker failed:\n{reply[1]}")
    return reply


def _tt2_vec_worker(remote: Any, parent_remote: Any, env_fn_bytes: bytes) -> None:
    parent_remote.close()
    env = None
    pending_seed: int | None = None
    try:
        env_fn = _serializer.loads(env_fn_bytes)
        env = env_fn()
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                done = bool(terminated or truncated)
                step_info = dict(info) if info is not None else {}
                step_info["TimeLimit.truncated"] = bool(truncated and not terminated)
                reset_info: dict[str, Any] = {}
                if done:
                    step_info["terminal_observation"] = obs
                    obs, reset_info = env.reset()
                remote.send((obs, float(reward), done, step_info, reset_info))
            elif cmd == "seed":
                pending_seed = None if data is None else int(data)
                remote.send([pending_seed])
            elif cmd == "reset":
                reset_kwargs: dict[str, Any] = {}
                if isinstance(data, dict):
                    reset_kwargs.update(data)
                if "seed" not in reset_kwargs and pending_seed is not None:
                    reset_kwargs["seed"] = pending_seed
                    pending_seed = None
                obs, reset_info = env.reset(**reset_kwargs)
                remote.send((obs, reset_info))
            elif cmd == "close":
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "get_attr":
                value: Any = env
                for attr in str(data).split("."):
                    value = getattr(value, attr)
                remote.send(value)
            elif cmd == "set_attr":
                attr_name, attr_val = data
                setattr(env, str(attr_name), attr_val)
                remote.send(None)
            elif cmd == "env_method":
                method_name, method_args, method_kwargs = data
                method = getattr(env, str(method_name))
                remote.send(method(*method_args, **method_kwargs))
            else:
                raise NotImplementedError(f"Unsupported worker command: {cmd!r}")
    except EOFError:
        pass
    except Exception:
        try:
            remote.send((_ERROR_TAG, traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            remote.close()
        except Exception:
            pass


class TT2SubprocVecEnv:
    """Zero-torch multiprocessing vector environment for Windows/CUDA workloads.

    Avoids importing ``stable_baselines3`` or ``torch`` inside spawned worker
    processes so Windows does not duplicate multi-gigabyte CUDA DLL virtual memory
    commits across every environment subprocess.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], Any]],
        start_method: str | None = "spawn",
    ) -> None:
        if not env_fns:
            raise ValueError("env_fns must contain at least one environment factory.")

        self.num_envs = len(env_fns)
        self.closed = False
        self.waiting = False
        self.reset_infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]

        ctx = mp.get_context(start_method or "spawn")
        self.remotes: list[Any] = []
        self.work_remotes: list[Any] = []
        self.processes: list[Any] = []

        try:
            for env_fn in env_fns:
                parent_remote, work_remote = ctx.Pipe()
                payload = _serializer.dumps(env_fn)
                proc = ctx.Process(
                    target=_tt2_vec_worker,
                    args=(work_remote, parent_remote, payload),
                    daemon=True,
                )
                proc.start()
                work_remote.close()
                self.remotes.append(parent_remote)
                self.work_remotes.append(work_remote)
                self.processes.append(proc)

            self.remotes[0].send(("get_spaces", None))
            self.observation_space, self.action_space = _unwrap_reply(self.remotes[0].recv())
        except Exception:
            self.close()
            raise

    def seed(self, seed: int | None = None) -> list[list[int | None]]:
        if seed is None:
            seeds = [None for _ in range(self.num_envs)]
        else:
            seeds = [int(seed) + rank for rank in range(self.num_envs)]
        for remote, item_seed in zip(self.remotes, seeds):
            remote.send(("seed", item_seed))
        return [_unwrap_reply(remote.recv()) for remote in self.remotes]

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        if seed is not None:
            self.seed(seed)
        reset_data = {"options": options} if options is not None else None
        for remote in self.remotes:
            remote.send(("reset", reset_data))
        results = [_unwrap_reply(remote.recv()) for remote in self.remotes]
        obs_list, reset_infos = zip(*results)
        self.reset_infos = list(reset_infos)
        return _stack_obs(obs_list)

    def step_async(self, actions: Sequence[Any] | np.ndarray) -> None:
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}.")
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self) -> tuple[Any, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        results = [_unwrap_reply(remote.recv()) for remote in self.remotes]
        self.waiting = False
        obs_list, rewards, dones, infos, reset_infos = zip(*results)
        self.reset_infos = list(reset_infos)
        return (
            _stack_obs(obs_list),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            list(infos),
        )

    def step(self, actions: Sequence[Any] | np.ndarray) -> tuple[Any, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        self.step_async(actions)
        return self.step_wait()

    def get_attr(self, attr_name: str, indices: Sequence[int] | None = None) -> list[Any]:
        target_remotes = self._select_remotes(indices)
        for remote in target_remotes:
            remote.send(("get_attr", attr_name))
        return [_unwrap_reply(remote.recv()) for remote in target_remotes]

    def set_attr(self, attr_name: str, value: Any, indices: Sequence[int] | None = None) -> None:
        target_remotes = self._select_remotes(indices)
        for remote in target_remotes:
            remote.send(("set_attr", (attr_name, value)))
        for remote in target_remotes:
            _unwrap_reply(remote.recv())

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: Sequence[int] | None = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        target_remotes = self._select_remotes(indices)
        payload = (method_name, method_args, method_kwargs)
        for remote in target_remotes:
            remote.send(("env_method", payload))
        return [_unwrap_reply(remote.recv()) for remote in target_remotes]

    def _select_remotes(self, indices: Sequence[int] | None) -> list[Any]:
        if indices is None:
            return self.remotes
        return [self.remotes[idx] for idx in indices]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.waiting:
            for remote in self.remotes:
                try:
                    remote.recv()
                except Exception:
                    pass
            self.waiting = False
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self.processes:
            try:
                proc.join(timeout=5.0)
            except Exception:
                pass
        for proc in self.processes:
            if proc.is_alive():
                try:
                    proc.terminate()
                    proc.join(timeout=2.0)
                except Exception:
                    pass
        for remote in self.remotes:
            try:
                remote.close()
            except Exception:
                pass

    def __enter__(self) -> TT2SubprocVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
