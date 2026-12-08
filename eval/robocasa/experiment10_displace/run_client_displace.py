#!/usr/bin/env python3
"""Client for Experiment 10 (LDA-1B, RoboCasa) with the normal servers
(forecast off: the authors' server; forecast on: server_policy_worldmodel_on.py):
the authors' client (examples/Robocasa_tabletop/eval_files/simulation_env.py,
unmodified) with the cup displacement of displace_rc.py installed. Same
launcher fixes as ../launcher/run_client.py; started with tyro on the
imported module (not runpy), so the patched env factory is the one used."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "launcher"))
sys.path.insert(0, HERE)

from lda.training.trainer_utils.overwatch import PureOverwatch  # noqa: E402

if not hasattr(PureOverwatch, "log"):
    PureOverwatch.log = lambda self, msg, *args, **kwargs: self.info(msg)

import seeded_episodes  # noqa: E402

seeded_episodes.install()

import tyro  # noqa: E402

import displace_rc  # noqa: E402
from examples.Robocasa_tabletop.eval_files import simulation_env as SE  # noqa: E402

print("[exp10] displacement step=%d dist=%.3f" % displace_rc.install(SE), flush=True)

if __name__ == "__main__":
    tyro.cli(SE.eval_gr1_unified)
