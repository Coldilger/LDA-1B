import numpy as np, glob, os
R=os.path.expanduser('~/LDA-1B/outputs/exp67/records/')
P=[p for f in sorted(glob.glob(R+'exp67probe_panel_1000/panel_*.npz')) for p in np.load(f,allow_pickle=True)['panel']]
d=lambda a,b: float(np.linalg.norm(a-b,axis=-1).mean())
print('decisions',len(P))
m=lambda f: np.mean([f(p) for p in P])
print('tok0 vs frm0 (route): mean',m(lambda p:d(p['tok0'],p['frm0'])),'max',max(np.abs(p['tok0']-p['frm0']).max() for p in P))
print('own vs frm0',m(lambda p:d(p['own'],p['frm0'])))
print('forecast CHW vs HWC tokens, rel L2: mean',m(lambda p:p['rel_forecast_chw_vs_hwc']),'max',max(p['rel_forecast_chw_vs_hwc'] for p in P))
print('own vs action from CHW forecast',m(lambda p:d(p['own'],p['fc_chw_act'])),'max',max(d(p['own'],p['fc_chw_act']) for p in P))
print('cos forecast-current: HWC',m(lambda p:p['cos_hwc_vs_cur']),'CHW',m(lambda p:p['cos_chw_vs_cur']))
