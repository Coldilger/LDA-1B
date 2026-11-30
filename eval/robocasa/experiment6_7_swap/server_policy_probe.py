"""Diagnostic server for Experiments 6-7 (why do real frames without a future
hurt?). Same model calls, seeds and records as server_policy_swap.py, plus:

PROBE_MIX=hand|arm  the executed action takes the hand dims (14-25) from the
                    donor and the rest from the own action, or the reverse
                    (arm = dims 0-13 and 26-28 from the donor). Closed loop,
                    tells which part of the action carries the effect.
PROBE_PANEL=1       extra actions on the same state and noise, nothing
                    executed (swap=control recommended); saved to
                    <records>/panel_<g>.npz:
    tok0    current frame as ENCODED TOKENS through the token route
    frm0    current frame through the oracle route (tok0 == frm0 iff the
            route is irrelevant)
    fcChw   forecast with video_gen's images in channels-first order
            (authors' video_gen omits the transpose predict_action does);
            fcHwc is the own forecast as used; rel_forecast compares tokens
"""
import os
import sys
import pathlib
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import server_policy_swap as S  # noqa: E402

HAND = slice(14, 26)
MIX = os.environ.get("PROBE_MIX", "")
PANEL = os.environ.get("PROBE_PANEL", "0") == "1"


class ProbePolicy(S.SwapPolicy):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._panel = []
        am = self.vla.action_model
        self._orig_vg = am.video_gen

    def chw_video_gen(self, *args):
        args = list(args)
        x = args[3]  # curr_imgs
        if x.shape[-1] in (1, 3) and x.shape[-3] not in (1, 3):
            x = x.permute(0, 1, 4, 2, 3)
        args[3] = x
        return self._orig_vg(*args)

    def predict_action(self, examples, swap=None, **kwargs):
        ex = examples if isinstance(examples, list) else [examples]
        role = (swap or {}).get("role", "main")
        if role != "main" or not (MIX or PANEL):
            return super().predict_action(examples, swap, **kwargs)
        k = self.k
        out = super().predict_action(examples, swap, **kwargs)
        rec = self.recs[-1]
        if MIX:
            a = out["normalized_actions"].copy()
            own = np.zeros_like(a)  # rebuild own chunk: same seeds
            torch.manual_seed(self.f_seed(k)); fA = self.vla.video_gen(ex)["normalized_obs"]
            o = self.act(ex, self.a_seed(k), fc=fA)["normalized_actions"]
            own[:] = o
            # the rebuilt own chunk must be the recorded one (else the mix would compare different things)
            assert np.abs(o[0][:S.EXEC, :S.ACT_DIM] - rec["action_own"]).max() < 1e-5
            m = own.copy()
            if MIX == "hand":
                m[..., HAND] = a[..., HAND]
            else:
                keep = np.ones(a.shape[-1], bool); keep[HAND] = False
                m[..., keep] = a[..., keep]
            out = {**out, "normalized_actions": m}
            rec["mix"] = MIX
        if PANEL:
            frame = np.asarray(ex[0]["image"])[-1]
            tok = self.encode_frame(frame)
            o_tok = self.act(ex, self.a_seed(k), fc=tok)["normalized_actions"][0]
            o_frm = self.act(ex, self.a_seed(k), frame=frame)["normalized_actions"][0]
            torch.manual_seed(self.f_seed(k)); hwc = self.vla.video_gen(ex)["normalized_obs"]
            self.vla.action_model.video_gen = self.chw_video_gen
            try:
                torch.manual_seed(self.f_seed(k)); chw = self.vla.video_gen(ex)["normalized_obs"]
            finally:
                self.vla.action_model.video_gen = self._orig_vg
            o_chw = self.act(ex, self.a_seed(k), fc=chw)["normalized_actions"][0]
            cur = self.encode_frame(frame)
            self._panel.append({"k": k, "own": rec["action_own"], "tok0": o_tok[:12, :29], "frm0": o_frm[:12, :29],
                                "fc_chw_act": o_chw[:12, :29], "rel_forecast_chw_vs_hwc": S._rel(chw, hwc),
                                "cos_hwc_vs_cur": self._cos(hwc, cur), "cos_chw_vs_cur": self._cos(chw, cur)})
        return out

    @staticmethod
    def _cos(a, b):
        a, b = a.reshape(-1), b.reshape(-1)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def _probe_on_episode_end(self, success):
        if self._panel:
            np.savez_compressed(os.path.join(self.records, f"panel_{self._g():05d}.npz"), panel=np.array(self._panel, dtype=object))
        self._panel = []
        super()._probe_on_episode_end(success)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, force=True)
    S.SwapPolicy = ProbePolicy
    S.main(S.build_argparser().parse_args())
