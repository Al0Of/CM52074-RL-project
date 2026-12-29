"""Paired synthetic price gaps through the shared Env2 preprocessor."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.Env2 import Enviroment

SOURCE = ROOT/'experiments/results/Env2-negative-cash/generated.csv'
ASSETS = [f'SIM{i:02}' for i in range(10)]
FIELDS = ['Open', 'High', 'Low', 'Close']
LENGTHS = [1, 3, 5, 10, 20, 40]
START = 20


def prepare(df, threshold):
    return Enviroment(fractions=[.6,.4], coverage_threshold=threshold,
                       markup=0.).prepare_data(raw=df)


def build(base, scenario):
    frame = base.copy()
    t = np.maximum(0, np.arange(80)-START+1)
    factor = {'rise':1.005**t, 'fall':.995**t, 'flat':np.ones(80),
              'cycle':1-.12*np.sin(np.pi*t/10)**2}[scenario]
    for field in FIELDS:
        frame.loc[frame.index[120:],pd.IndexSlice[field,ASSETS]] = np.tile(100*factor[:,None],(1,10))
    return frame


def mask(frame, n, count, close_only=False):
    x = frame.copy()
    fields = ['Close'] if close_only else FIELDS+['Volume']
    x.loc[x.index[120+START:120+START+n],pd.IndexSlice[fields,ASSETS[:count]]] = np.nan
    return x


def metrics(values):
    r = np.diff(np.log(values))
    dd = 1-values/np.maximum.accumulate(values)
    return float(dd.max()*100), float(r.std(ddof=1)*100)


def study(out):
    base = pd.read_csv(SOURCE, header=[0,1], index_col=0, parse_dates=[0])
    assert len(base)==200
    rows, paths, selection = [], [], []
    for scenario in ['flat','rise','fall','cycle']:
        data = build(base,scenario)
        ref = prepare(data,0.)
        truth = ref.Y_splits[1][ASSETS].mean(axis=1).to_numpy()
        np.testing.assert_allclose(truth,data.Close[ASSETS].iloc[120:].mean(axis=1))
        for count in (1,3,8):
            for n in LENGTHS:
                changed = mask(data,n,count)
                m = prepare(changed,0.)
                pd.testing.assert_frame_equal(ref.X_splits[0],m.X_splits[0])
                pd.testing.assert_frame_equal(ref.Y_splits[0],m.Y_splits[0])
                obs = m.Y_splits[1][ASSETS].mean(axis=1).to_numpy()
                end = START+n
                expected = truth.copy()
                expected[START:end] += count/10*(truth[START-1]-truth[START:end])
                np.testing.assert_allclose(obs,expected,rtol=0,atol=1e-10)
                err = (obs/truth-1)*100
                dd,vol = metrics(truth)
                dd2,vol2 = metrics(obs)
                rows.append(dict(path=scenario, assets=count, gap=n,
                    peak_abs_error_pct=max(abs(err)), last_missing_error_pct=err[end-1],
                    gap_dd_true_pct=metrics(truth[:end])[0], gap_dd_filled_pct=metrics(obs[:end])[0],
                    reference_dd_pct=dd, observed_dd_pct=dd2,
                    reference_sd_pct=vol, observed_sd_pct=vol2,
                    reference_return_pct=100*(truth[end]/truth[end-1]-1),
                    reopening_return_pct=100*(obs[end]/obs[end-1]-1)))
                if n==40 and count==8:
                    for i,(a,b) in enumerate(zip(truth,obs)):
                        paths.append(dict(path=scenario,offset=i-START,complete=a,filled=b))
    for n in sorted(set(LENGTHS+[9,11])):
        for close_only in [False,True]:
            for threshold in [0.,.90,.95,1.]:
                m = prepare(mask(base,n,1,close_only),threshold)
                kept = ASSETS[0] in m.tickers
                assert kept == (close_only or (200-n)/200>=threshold)
                selection.append(dict(gap=n,missing='close' if close_only else 'all',
                    threshold=threshold,train_retains_SIM00=kept))
    out.mkdir(parents=True,exist_ok=True)
    for name,records in [('sensitivity',rows),('paths',paths),('selection',selection)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    print(len(rows),'paired valuations and',len(selection),'selection checks completed')


if __name__=='__main__':
    study(Path(sys.argv[1]))
