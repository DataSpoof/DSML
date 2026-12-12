"""Gymnasium-style client for the DSML environment server (``dsml gym-serve``).

The server speaks the gym-http-api protocol. This client needs only the standard library
(numpy is used for observations when it is installed)::

    from dsml_gym import RemoteEnv, serve_local

    with serve_local() as url:                 # starts `dsml gym-serve --port 0`
        env = RemoteEnv(url, "CartPole-v1")
        obs, info = env.reset(seed=0)
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        env.close()

``RemoteEnv`` follows Gymnasium's API (``reset`` returns ``(obs, info)``; ``step`` returns a
5-tuple). The spaces are plain objects with ``sample()``, ``contains()``, ``shape``, ``n``,
``low`` and ``high``; they are not ``gymnasium.spaces`` instances.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import subprocess
import urllib.error
import urllib.request
from typing import Any, Iterator, Optional

try:  # optional
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


def _array(v):
    if _np is not None:
        return _np.asarray(v, dtype=_np.float32)
    return list(v)


class Discrete:
    def __init__(self, n: int, rng: random.Random):
        self.n = int(n)
        self.shape = ()
        self._rng = rng

    def sample(self) -> int:
        return self._rng.randrange(self.n)

    def contains(self, x) -> bool:
        return isinstance(x, int) and 0 <= x < self.n

    def __repr__(self):
        return "Discrete(%d)" % self.n


class Box:
    def __init__(self, low, high, rng: random.Random):
        self.low = _array(low)
        self.high = _array(high)
        self.shape = (len(low),)
        self._lo = [float(v) for v in low]
        self._hi = [float(v) for v in high]
        self._rng = rng

    def sample(self):
        out = []
        for lo, hi in zip(self._lo, self._hi):
            lo, hi = max(lo, -1e6), min(hi, 1e6)
            out.append(self._rng.uniform(lo, hi))
        return _array(out)

    def contains(self, x) -> bool:
        xs = [float(v) for v in x]
        return len(xs) == len(self._lo) and all(lo <= v <= hi for v, lo, hi in zip(xs, self._lo, self._hi))

    def __repr__(self):
        return "Box(shape=%s)" % (self.shape,)


def _space(info: dict, rng: random.Random):
    if info["name"] == "Discrete":
        return Discrete(info["n"], rng)
    if info["name"] == "Box":
        return Box(info["low"], info["high"], rng)
    raise ValueError("unsupported space %r" % info["name"])


class RemoteEnv:
    """One environment instance on a DSML environment server."""

    def __init__(self, url: str, env_id: str, token: Optional[str] = None, timeout: float = 30.0):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._rng = random.Random()
        self.instance_id = self._call("POST", "/v1/envs/", {"env_id": env_id})["instance_id"]
        self.env_id = env_id
        self.action_space = _space(self._call("GET", "/v1/envs/%s/action_space/" % self.instance_id)["info"], self._rng)
        self.observation_space = _space(
            self._call("GET", "/v1/envs/%s/observation_space/" % self.instance_id)["info"], self._rng
        )

    def _call(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        data = json.dumps(body or {}).encode()
        req = urllib.request.Request(self.url + path, data=data if method == "POST" else None, method=method)
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            try:
                msg = json.loads(msg).get("message", msg)
            except ValueError:
                pass
            raise RuntimeError("%s %s -> HTTP %d: %s" % (method, path, e.code, msg)) from None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng.seed(seed)
        body = {} if seed is None else {"seed": int(seed)}
        r = self._call("POST", "/v1/envs/%s/reset/" % self.instance_id, body)
        return _array(r["observation"]), r.get("info", {})

    def step(self, action: Any):
        if isinstance(self.action_space, Discrete):
            a: Any = int(action)
        else:
            a = [float(v) for v in (action if hasattr(action, "__iter__") else [action])]
        r = self._call("POST", "/v1/envs/%s/step/" % self.instance_id, {"action": a})
        return _array(r["observation"]), float(r["reward"]), bool(r["terminated"]), bool(r["truncated"]), r.get("info", {})

    def close(self):
        with contextlib.suppress(Exception):
            self._call("POST", "/v1/envs/%s/close/" % self.instance_id)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@contextlib.contextmanager
def serve_local(dsml_bin: Optional[str] = None, token_env: Optional[str] = None) -> Iterator[str]:
    """Start ``dsml gym-serve`` on a free localhost port; yields the base URL; stops it on exit."""
    if dsml_bin is None:
        from dsml_mlpilot.backends import find_dsml_cli

        dsml_bin = find_dsml_cli()
        if dsml_bin is None:
            raise RuntimeError("dsml CLI not found (cargo build --release -p dsml, or set DSML_BIN)")
    args = [dsml_bin, "gym-serve", "--port", "0"]
    if token_env:
        args += ["--token-env", token_env]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=os.environ.copy())
    try:
        line = proc.stdout.readline().decode()
        info = json.loads(line)
        if not info.get("ok"):
            raise RuntimeError("gym-serve failed: %s" % info.get("error"))
        url = "http://" + info["listening"]
        yield url
        with contextlib.suppress(Exception):
            req = urllib.request.Request(url + "/v1/shutdown/", data=b"{}", method="POST")
            if token_env:
                req.add_header("Authorization", "Bearer " + os.environ[token_env])
            urllib.request.urlopen(req, timeout=5).read()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.stderr.close()
