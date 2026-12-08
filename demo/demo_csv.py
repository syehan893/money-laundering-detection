import sys
import pandas as pd
import networkx as nx

ROOT = sys.argv[1]
OUT = sys.argv[2]
df = pd.read_csv(f"{ROOT}/data/raw/test_v4.csv")
df["dt"] = pd.to_datetime(df.Date + " " + df.Time)

day = df[(df.dt >= "2022-11-04 00:00") & (df.dt < "2022-11-05 00:00")]
laund = day[day.Is_laundering == 1]

targets = {"Fan_Out": (8, 14), "Fan_In": (8, 14), "Scatter_Gather": (8, 16),
           "Gather_Scatter": (8, 16), "Simple_Cycle": (3, 8)}
picked = []
for typ, (lo, hi) in targets.items():
    s = laund[laund.Laundering_type == typ]
    g = nx.MultiGraph()
    for i, r in s.iterrows():
        g.add_edge(r.Sender_account, r.Receiver_account, key=i)
    best = None
    for comp in nx.connected_components(g):
        idx = [k for _, _, k in g.subgraph(comp).edges(keys=True)]
        if lo <= len(idx) <= hi:
            span = (s.loc[idx, "dt"].max() - s.loc[idx, "dt"].min()).total_seconds()
            if best is None or span < best[0]:
                best = (span, idx)
    if best is None:
        comps = sorted(([k for _, _, k in g.subgraph(c).edges(keys=True)] for c in nx.connected_components(g)), key=len)
        best = (0, next(c for c in comps if len(c) >= lo)[:hi])
    if typ == "Gather_Scatter":
        hub = 5665347021
        w = df[(df.Laundering_type == typ) & ((df.Sender_account == hub) | (df.Receiver_account == hub))
               & (df.dt >= "2022-11-04 21:00") & (df.dt < "2022-11-05 03:00")]
        best = (0, list(w.index))
    print(typ, len(best[1]), "edge")
    picked += best[1]

normal = day[day.Is_laundering == 0].sample(n=130, random_state=11)
out = pd.concat([df.loc[picked], normal]).sort_values("dt", kind="mergesort").drop(columns="dt")
out.to_csv(OUT, index=False)
print("total", len(out), "laundering", int(out.Is_laundering.sum()))
print(out.Laundering_type.value_counts())
