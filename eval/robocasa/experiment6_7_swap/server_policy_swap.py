"""Experiments 6-7 (graded and horizon-shifted forecast replacement,
advisor's points 1 and 6) for LDA-1B on RoboCasa. Same design as F1-VLA's
eval/bridge/experiment6_7_swap; README.md beside this file.

Mode: world model on, as in Experiments 1, 8 and 9 -- video_gen() forecasts
the latent next observation (DINOv3 tokens, trained horizon +16 control
steps) and the inverse-dynamics task predicts the action from it
(predict_action(..., inverse_dynamics_next_obs_tokens=...)). The deployed
policy (world model off) never reads a forecast, so replacing one cannot
change it; this experiment is about the forecast-driven mode.

Each main decision k of episode e:
    fA   = own forecast, seed F(e, k)
    fA2  = own forecast, seed F(e, k) + 1           (noise floor)
    own  = action from fA,  action noise seed A(e, k)
    own2 = action from fA2, same action noise
    don  = action from the donor (below), same action noise  -> executed
The donor of each --swap:
    control            fA itself (must reproduce `own` exactly)
    own:-d             this episode's own forecast d decisions earlier
    own:+d             the forecast the normal policy makes d decisions later
                       (client lookahead, role "lookahead")
    bank:same_task     the control run's own forecast in the next scene of
                       the set (scene seed g+1), same k
    bank:other_scene   the own forecast of a run on another RoboCasa task
                       (PnPMilkToMicrowaveClose: other object, microwave
                       instead of drawer), same scene seed g, same k
    real:-12           the camera frame of the previous decision (t-12)
    real:0             the current camera frame
    real:+h            the real frame h control steps ahead (client lookahead)
Real frames go through the oracle path of Experiment 2
(predict_action(oracle_future_imgs=...)), i.e. encoded by the action head's
own DINOv3 exactly as a current frame.

Seeds F(e, k) = 100000 + 2 (1000 g + k), A(e, k) = 200000 + 1000 g + k with
g = SEED_BASE + e: a lookahead call for decision k + j uses the seeds of
decision k + j, so the simulated future is the one the control policy would
produce there.

Messages from run_client_swap.py carry `swap={"role": ...}`:
    "main"       (plus "future": {"<h>": frame}) a real decision
    "lookahead"  (plus "j") the normal policy inside the simulated future
    "skip"       the vector env's autoreset call on a terminal observation
                 (gymnasium 1.x); answered with the own action, not counted
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import socket
import time

import numpy as np
import torch
from einops import rearrange

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from lda.model.framework.base_framework import baseframework

N_SCENES = 50  # scene seeds per set: 1000-1049, 2000-2049, 3000-3049
EXEC, ACT_DIM = 12, 29  # n_action_steps of the client; PolicyWarper.action_dim
LOOKAHEAD_STEPS = {"own:+1": 12, "own:+2": 24, "real:+4": 4, "real:+16": 16, "real:+48": 48, "real:+96": 96}
SWAPS = ("control", "own:-2", "own:-1", "own:+1", "own:+2", "bank:same_task", "bank:other_scene",
         "real:-12", "real:0", "real:+4", "real:+16", "real:+48", "real:+96")


def _dist(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean())


def _rel(x, ref):
    return float(np.linalg.norm(x - ref) / (np.linalg.norm(ref) + 1e-8))


class SwapPolicy:
    def __init__(self, vla, swap, seed_base, records, bank_store, bank_same, bank_other):
        assert swap in SWAPS or re.fullmatch(r"stale:[1-9]\d*:[1-9]\d*", swap), f"unknown swap {swap}"
        self.vla, self.swap, self.seed_base = vla, swap, seed_base
        self.records, self.bank_store = records, bank_store
        os.makedirs(records, exist_ok=True)
        if bank_store:
            os.makedirs(bank_store, exist_ok=True)
        self.bank = None
        if swap == "bank:same_task":
            self.bank = self._load_bank(bank_same)
        elif swap == "bank:other_scene":
            self.bank = self._load_bank(bank_other)
        self.e = 0
        self._new_episode()

    @staticmethod
    def _load_bank(path):
        # keyed by scene seed g (file episode_<g>.npz), so a job may cover any part of a scene set
        bank = {int(f[8:-4]): np.load(os.path.join(path, f))["forecast"]
                for f in sorted(os.listdir(path)) if f.startswith("episode_")}
        logging.info("bank %s: %d episodes", path, len(bank))
        return bank

    def _new_episode(self):
        self.k, self.fc_hist, self.frame_hist, self.la_fc, self.recs = 0, [], [], {}, []

    # --- seeds ---
    def _g(self):
        return self.seed_base + self.e

    def f_seed(self, k):
        return 100_000 + 2 * (1000 * self._g() + k)

    def a_seed(self, k):
        return 200_000 + 1000 * self._g() + k

    # --- model calls ---
    def forecast(self, examples, seed):
        torch.manual_seed(seed)
        return self.vla.video_gen(examples)["normalized_obs"]

    def act(self, examples, seed, fc=None, frame=None):
        torch.manual_seed(seed)
        if frame is not None:
            out = self.vla.predict_action(examples, oracle_future_imgs=frame[None, None])
        else:
            out = self.vla.predict_action(examples, inverse_dynamics_next_obs_tokens=torch.from_numpy(fc))
        return out

    @torch.inference_mode()
    def encode_frame(self, frame):
        """DINOv3 tokens of a frame as the oracle path encodes it (for the
        relative-change statistic only; the action uses the oracle path)."""
        am = self.vla.action_model
        x = torch.from_numpy(frame[None, None].transpose(0, 1, 4, 2, 3)).to("cuda", dtype=torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.float32):
            x = rearrange(x, "b (v t) c h w -> b v t c h w", v=am.num_views)
            x = am.transform_obs(x, 1, am.num_views, 1)
            x = am.encode_future_img(x)
            x = rearrange(x, "(b v t) n c -> b (v n) (c t)", b=1, v=am.num_views)
        return x.float().cpu().numpy()

    # --- donor ---
    def donor(self, examples, fA, swap_msg):
        """(kind, value, flag): kind 'fc' (tokens) or 'frame' (raw frame);
        flag 1 when the exact donor did not exist and a fallback was used."""
        s, k = self.swap, self.k
        if s == "control":
            return "fc", fA, 0
        if s.startswith("stale:"):  # Experiment 10 (displacement after decision k_D - 1)
            kd, n = (int(x) for x in s.split(":")[1:])
            if kd <= k < kd + n and kd >= 1 and len(self.fc_hist) >= kd:
                return "fc", self.fc_hist[kd - 1], 0
            return "fc", fA, 0
        if s.startswith("own:-"):
            d = int(s[5:])
            return ("fc", self.fc_hist[k - d], 0) if k >= d else ("fc", self.fc_hist[0] if self.fc_hist else fA, 1)
        if s.startswith("own:+"):
            d = int(s[5:])
            if d in self.la_fc:
                return "fc", self.la_fc[d], 0
            have = [j for j in self.la_fc if j > 0]
            return "fc", (self.la_fc[max(have)] if have else fA), 1
        if s.startswith("bank:"):
            g = self._g()
            if s == "bank:same_task":  # next scene of the same set of 50 (1000..1049 -> 1001.., 1049 -> 1000)
                g = g + 1 if (g + 1) % 1000 < N_SCENES else g - g % 1000
            miss = g not in self.bank  # only in short smoke banks
            if miss:
                g = min(self.bank, key=lambda x: abs(x - g))
            b = self.bank[g]
            return "fc", b[min(k, len(b) - 1)].astype(np.float32), int(miss or k >= len(b))
        now = np.asarray(examples[0]["image"])[-1]
        if s == "real:0":
            return "frame", now, 0
        if s == "real:-12":
            return ("frame", self.frame_hist[k - 1], 0) if k >= 1 else ("frame", now, 1)
        h = s[6:]  # "real:+16" -> "16", the key run_client_swap.py sends
        fut = (swap_msg or {}).get("future", {})
        if h in fut:
            return "frame", np.asarray(fut[h]), 0
        # the simulated episode ended before t+h: its last frame
        return "frame", np.asarray(fut["last"]) if "last" in fut else now, 1

    # --- entry point ---
    def predict_action(self, examples, swap=None, **kwargs):
        if not isinstance(examples, list):
            examples = [examples]
        role = (swap or {}).get("role", "main")
        if role == "lookahead":
            j = int(swap["j"])
            fc = self.forecast(examples, self.f_seed(self.k + j))
            self.la_fc[j] = fc
            return self.act(examples, self.a_seed(self.k + j), fc=fc)
        if role == "skip":
            fc = self.forecast(examples, self.f_seed(self.k))
            return self.act(examples, self.a_seed(self.k), fc=fc)

        t0 = time.time()
        k = self.k
        fA = self.forecast(examples, self.f_seed(k))
        fA2 = self.forecast(examples, self.f_seed(k) + 1)
        own = self.act(examples, self.a_seed(k), fc=fA)
        own2 = self.act(examples, self.a_seed(k), fc=fA2)
        kind, val, flag = self.donor(examples, fA, swap)
        if kind == "fc":
            out = self.act(examples, self.a_seed(k), fc=val)
            fc_rel = _rel(val, fA)
        else:
            out = self.act(examples, self.a_seed(k), frame=val)
            fc_rel = _rel(self.encode_frame(val), fA)
        # the client executes the first EXEC steps of the chunk and uses the first ACT_DIM dimensions
        a_own, a_own2, a_don = (o["normalized_actions"][0][:EXEC, :ACT_DIM].astype(np.float32) for o in (own, own2, out))
        self.recs.append({
            "k": k, "action_own": a_own, "action_own2": a_own2, "action_donor": a_don,
            "d_donor": _dist(a_don, a_own), "d_floor": _dist(a_own2, a_own),
            "fc_rel_donor": fc_rel, "fc_rel_seed": _rel(fA2, fA), "fallback": flag,
            "lookahead_steps": int((swap or {}).get("steps", 0)), "seconds": time.time() - t0,
        })
        if k < 2:
            logging.info("swap=%s e=%d k=%d d_donor=%.5f d_floor=%.5f fc_rel=%.3f fallback=%d",
                         self.swap, self.e, k, self.recs[-1]["d_donor"], self.recs[-1]["d_floor"], fc_rel, flag)
        self.fc_hist.append(fA)
        self.frame_hist.append(np.asarray(examples[0]["image"])[-1])
        self.la_fc = {}
        self.k += 1
        return out

    def _probe_on_episode_end(self, success):
        tag = f"episode_{self._g():05d}"
        np.savez_compressed(os.path.join(self.records, tag + ".npz"),
                            records=np.array(self.recs, dtype=object), success=bool(success))
        if self.bank_store:
            np.savez_compressed(os.path.join(self.bank_store, tag + ".npz"),
                                forecast=np.stack([f.astype(np.float16) for f in self.fc_hist]))
        logging.info("episode %d (scene %d) done: %d decisions, success=%s", self.e, self._g(), self.k, success)
        self.e += 1
        self._new_episode()


def main(args) -> None:
    vla = baseframework.from_pretrained(args.ckpt_path).to("cuda").eval()
    pol = SwapPolicy(vla, args.swap, args.seed_base, args.records, args.bank_store, args.bank_same, args.bank_other)
    # the websocket server calls policy.predict_action(**msg) and policy._probe_on_episode_end
    logging.info("Creating server (host: %s) swap=%s", socket.gethostname(), args.swap)
    server = WebsocketPolicyServer(policy=pol, host="0.0.0.0", port=args.port, idle_timeout=args.idle_timeout,
                                   metadata={"env": "simpler_env"})
    logging.info("server running ...")
    server.serve_forever()


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--port", type=int, default=10093)
    p.add_argument("--idle_timeout", type=int, default=1800)
    p.add_argument("--swap", required=True,
                   help=f"one of {SWAPS}, or stale:<k_D>:<n> (Experiment 10: decisions k_D..k_D+n-1 get "
                        "the own forecast of decision k_D-1, all others their own)")
    p.add_argument("--seed_base", type=int, required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--bank_store", default=None, help="save own forecasts per episode (control run -> banks)")
    p.add_argument("--bank_same", default=None)
    p.add_argument("--bank_other", default=None)
    return p


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
