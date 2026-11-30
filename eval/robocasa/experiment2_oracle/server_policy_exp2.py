"""Experiment 2 for LDA-1B, recomputed (2026-12-01). Replaces
server_policy_oracle_probe.py, whose L1 averaged over 138 output dimensions
(109 padding noise) and used a new noise draw for every call.

The robot is driven by the DEPLOYED policy (world model off, seeded noise, as
decision k of scene g: action seed A(g, k) of Experiments 6-7). At every real
decision, on the same observation and with the SAME action noise, the action is
also computed with the next-observation slot filled with:
    wm_on       the model's own video_gen() forecast (seed F)
    wm_on2      a second forecast (seed F + 1): forecast-sampling floor
    oracle      the real frame 16 control steps ahead (the trained horizon),
                taken from an exact simulated copy of the environment driven
                by the deployed policy itself (Exp 6-7 lookahead, role
                "lookahead" answers with the deployed policy)
    real0       the current frame (no future): control for "oracle"
    oracle_oth  the real +16 frame of the previous episode at the same k
                (content control; other scene, none in a job's first episode)
    policy2     the deployed policy with another noise seed: noise floor
(no future / +16 of the own, no prediction for `policy`). Executed: policy.
Saved per decision: the 12 x 29 executed action chunk of every condition
(float32) and `fallback` (1: episode ended before t+16, last frame used).
"""
import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment6_7_swap"))
import server_policy_swap as S  # noqa: E402


class Exp2Policy(S.SwapPolicy):
    H = "16"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prev_ep_frames, self.ep_frames = [], []

    def _policy(self, examples, seed):
        torch.manual_seed(seed)
        return self.vla.predict_action(examples)

    @torch.inference_mode()
    def predict_action(self, examples, swap=None, **kwargs):
        if not isinstance(examples, list):
            examples = [examples]
        role = (swap or {}).get("role", "main")
        if role == "lookahead":
            return self._policy(examples, self.a_seed(self.k + int(swap["j"])))
        if role == "skip":
            return self._policy(examples, self.a_seed(self.k))
        k = self.k
        g = lambda o: o["normalized_actions"][0][:S.EXEC, :S.ACT_DIM].astype(np.float32)
        out = self._policy(examples, self.a_seed(k))
        rec = {"k": k, "policy": g(out), "policy2": g(self._policy(examples, self.a_seed(k) + 500_000_000))}
        fA, fA2 = self.forecast(examples, self.f_seed(k)), self.forecast(examples, self.f_seed(k) + 1)
        rec["wm_on"], rec["wm_on2"] = g(self.act(examples, self.a_seed(k), fc=fA)), g(self.act(examples, self.a_seed(k), fc=fA2))
        fut = (swap or {}).get("future", {})
        frame = np.asarray(fut[self.H]) if self.H in fut else (np.asarray(fut["last"]) if "last" in fut else None)
        rec["fallback"] = int(self.H not in fut)
        now = np.asarray(examples[0]["image"])[-1]
        if frame is not None:
            rec["oracle"] = g(self.act(examples, self.a_seed(k), frame=frame))
        rec["real0"] = g(self.act(examples, self.a_seed(k), frame=now))
        if k < len(self.prev_ep_frames) and self.prev_ep_frames[k] is not None:
            rec["oracle_oth"] = g(self.act(examples, self.a_seed(k), frame=self.prev_ep_frames[k]))
        self.ep_frames.append(frame)
        self.recs.append(rec)
        self.k += 1
        return out

    def _probe_on_episode_end(self, success):
        self.prev_ep_frames, self.ep_frames = self.ep_frames, []
        super()._probe_on_episode_end(success)


S.SwapPolicy = Exp2Policy
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, force=True)
    S.main(S.build_argparser().parse_args())
