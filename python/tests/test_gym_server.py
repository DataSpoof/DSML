"""End-to-end test of `dsml gym-serve` with the Gymnasium-style Python client."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dsml_gym import Box, Discrete, RemoteEnv, serve_local  # noqa: E402
from dsml_mlpilot.backends import find_dsml_cli  # noqa: E402


@unittest.skipIf(find_dsml_cli() is None, "dsml CLI not built")
class GymServerTest(unittest.TestCase):
    def test_cartpole_and_pendulum_episodes(self):
        with serve_local() as url:
            env = RemoteEnv(url, "CartPole-v1")
            self.assertIsInstance(env.action_space, Discrete)
            self.assertEqual(env.action_space.n, 2)
            self.assertIsInstance(env.observation_space, Box)
            self.assertEqual(env.observation_space.shape, (4,))
            o1, _ = env.reset(seed=3)
            o2, _ = env.reset(seed=3)
            self.assertEqual(list(o1), list(o2))
            total, steps = 0.0, 0
            while True:
                obs, r, term, trunc, info = env.step(env.action_space.sample())
                total += r
                steps += 1
                self.assertTrue(env.observation_space.contains(obs) or term)
                if term or trunc:
                    break
            self.assertEqual(total, float(steps))
            with self.assertRaises(RuntimeError):
                env.step(0)  # episode over: reset first
            env.close()

            with RemoteEnv(url, "Pendulum-v1") as pend:
                pend.reset(seed=0)
                n = 0
                while True:
                    _, r, term, trunc, _ = pend.step([0.0])
                    self.assertLessEqual(r, 0.0)
                    n += 1
                    if term or trunc:
                        break
                self.assertTrue(trunc)
                self.assertEqual(n, 200)
            with self.assertRaises(RuntimeError):
                RemoteEnv(url, "NoSuchEnv-v0")

    def test_token_is_required_when_configured(self):
        os.environ["DSML_GYM_TEST_TOKEN"] = "a-long-test-token-123"
        try:
            with serve_local(token_env="DSML_GYM_TEST_TOKEN") as url:
                with self.assertRaises(RuntimeError):
                    RemoteEnv(url, "PointMass-v0")
                env = RemoteEnv(url, "PointMass-v0", token="a-long-test-token-123")
                obs, _ = env.reset(seed=1)
                obs2, r, term, trunc, _ = env.step([1.0])
                self.assertAlmostEqual(float(obs2[0]), min(1.0, float(obs[0]) + 0.2), places=5)
                env.close()
        finally:
            del os.environ["DSML_GYM_TEST_TOKEN"]


if __name__ == "__main__":
    unittest.main()
