"""Closed-loop hand/arm test (server_policy_probe.py, PROBE_MIX, donor
real:0): paired with control and with the full real:0 run; Holm over the
four comparisons. Writes mix_summary.json.    python analyze_mix.py"""
import json, pathlib
import analyze_exp67 as A
C, R = A.outcomes("exp67_control"), A.outcomes("exp67_real_0")
rows = {(m, b): A.paired(base, A.outcomes(f"exp67mix_{m}")) for m in ("hand", "arm") for b, base in (("control", C), ("real_0", R))}
rows = {k: v for k, v in rows.items() if v}
adj = A.holm({k: v["p"] for k, v in rows.items()})
print("| executed from real:0 | paired with | n | base | condition | diff [95% CI] | p | Holm p | lost / gained |\n|---|---|---|---|---|---|---|---|---|")
for (m, b), v in rows.items():
    print(f"| {m} dims | {b} | {v['n']} | {v['base']} | {v['cond']} | {100*v['diff']:+.1f} pp [{100*v['ci'][0]:+.1f}, "
          f"{100*v['ci'][1]:+.1f}] | {v['p']:.3g} | {adj[(m, b)]:.3g} | {v['lost']} / {v['gained']} |")
out = pathlib.Path(__file__).resolve().parent / "mix_summary.json"
out.write_text(json.dumps({f"{m}|{b}": v | {"holm_p": adj[(m, b)]} for (m, b), v in rows.items()}, indent=1, default=str))
