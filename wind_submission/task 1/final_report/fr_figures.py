"""Final report (wind) figures, group colours (HKO #2563B8, JMA #D45A13, GFS #0E9AA0). Run after fr_tables.py."""
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
INK, GREY = "#1f2937", "#6b7280"
C = {"hko": "#2563B8", "jma": "#D45A13", "gfs": "#0E9AA0"}
EXPC = {"Exposed": "#1f3a5f", "Semi-open": "#5b7fa6", "Sheltered": "#a9bdd4"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#b8bcc4", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold"})
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eceef1"); ax.set_axisbelow(True)
M = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

# W1 EDA: HKO band vs monthly mean wind at three stations
t = pd.read_csv("../eda_pm2/tables/t14_monthly_band_vs_station_wind.csv")
fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.fill_between(t.month, t.band_lo, t.band_hi, color="#dbe5f3", label="HKO forecast band (monthly average)")
for col, lab, c, ls in [("obs_WGL", "Waglan Island (exposed)", "#1f3a5f", "-"), ("obs_HKA", "Airport (semi-open)", "#5b7fa6", "--"), ("obs_KP", "King's Park (sheltered)", "#8a99ad", ":")]:
    ax.plot(t.month, t[col], ls, color=c, lw=2.2, marker="o", ms=3.5, label=lab)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(M); ax.set_ylabel("Daily mean wind (km/h)"); ax.set_ylim(0, 40)
ax.legend(frameon=False, fontsize=8.8, loc="upper center", ncol=2); clean(ax)
plt.tight_layout(); fig.savefig("figures/W1_band_vs_station_wind.png", dpi=250); plt.close(fig)

# W2 reliability
rel = pd.read_csv("../reliability/reliability_by_lead.csv"); rv = pd.read_csv("tables/t_revisions.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"wspace": 0.38, "width_ratios": [1, 1.15]})
a.plot(rel.lead_time_days, rel.weighted_kappa, "-o", color=C["hko"], lw=2, ms=4)
for L in (1, 9): a.annotate(f"{rel.weighted_kappa[rel.lead_time_days == L].iloc[0]:.2f}", (L, rel.weighted_kappa[rel.lead_time_days == L].iloc[0]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9.5, weight="bold")
a.set_ylim(0.3, 1.0); a.set_xticks(range(1, 10)); a.set_xlabel("Days ahead"); a.set_ylabel("Weighted kappa"); a.set_title("(a) Weighted kappa", loc="left", fontsize=10); clean(a)
b.bar(range(len(rv)), rv.pct_changed, color=C["hko"], width=0.65)
b.set_xticks(range(len(rv))); b.set_xticklabels(rv.step.str.replace("->", "→"), fontsize=8.5, rotation=0)
b.set_ylabel("Updates changing force (%)"); b.set_ylim(0, 40); b.set_xlabel("Update (days ahead)"); b.set_title("(b) Share of updates that change", loc="left", fontsize=10); clean(b)
plt.subplots_adjust(left=0.09, right=0.99, top=0.89, bottom=0.2); fig.savefig("figures/W2_reliability.png", dpi=250); plt.close(fig)

# W3 validity
st = pd.read_csv("../eda_pm2/tables/t1_station_summary.csv").sort_values("hit_pct")
v = pd.read_csv("tables/t_validity_by_lead.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.5})
a.barh(range(len(st)), st.hit_pct, color=[EXPC[e] for e in st.exposure], height=0.7)
for i, h in enumerate(st.hit_pct): a.text(h + 1, i, f"{h:.0f}", va="center", fontsize=8)
a.set_yticks(range(len(st))); a.set_yticklabels(st.name, fontsize=8.3); a.set_xlim(0, 80); a.set_xlabel("Hit rate (%)")
a.legend(handles=[Patch(color=EXPC[k], label=k) for k in EXPC], frameon=False, fontsize=8, loc="lower right")
a.set_title("(a) Hit rate by station", loc="left", fontsize=10); clean(a); a.grid(axis="y", visible=False)
for col, lab, c, ls in [("is_hko", "HKO\npublished", C["hko"], "-"), ("is_per", "Same as\nyesterday", GREY, ":"), ("is_clim", "Normal for\nthe date", GREY, "--"), ("is_cor", "HKO\ncorrected", "#173f7a", "-")]:
    b.plot(v.lead, v[col], ls, color=c, lw=2.6 if col == "is_cor" else 2, marker="o" if col in ("is_hko", "is_cor") else None, ms=3.5)
    yy = v[col].iloc[-1] + {"is_clim": 5.5, "is_cor": -6.5, "is_hko": -1}.get(col, 0)
    b.text(8.3, yy, lab, va="center", fontsize=8, color=c, weight="bold" if col == "is_cor" else None)
b.set_xlim(0.7, 11.6); b.set_xticks(range(1, 9)); b.set_ylim(0, 75); b.set_xlabel("Days ahead"); b.set_ylabel("Interval score (lower = better)")
b.set_title("(b) Interval score", loc="left", fontsize=10); clean(b)
plt.subplots_adjust(left=0.2, right=0.995, top=0.9, bottom=0.15); fig.savefig("figures/W3_validity.png", dpi=250); plt.close(fig)

# W4 factors (group test, one value per day)
g = pd.read_csv("tables/t_factor_checks_spring_marapr.csv")
lab = {"H1 Lead time": "Lead time\n(7 vs 1 day)", "H2 Sheltered site": "Sheltered\nsite", "H3 Strong forecast": "Strong forecast\n(force 5+)",
       "Spring": "Spring", "Northeast wind": "Northeast\nwind", "3+ revisions": "3+ revisions"}
fig, ax = plt.subplots(figsize=(6.6, 2.9)); xs = np.arange(len(g))
ax.bar(xs - 0.19, g.other_days, 0.36, color="#c9d3e0", label="Other days")
ax.bar(xs + 0.19, g.problem_days, 0.36, color=[C["hko"] if c >= 4 else "#9aa3ae" for c in g.checks_passed], label="Problem days")
for i, r in g.iterrows():
    ax.text(i, max(r.other_days, r.problem_days) + 0.35, f"{r.checks_passed}/5", ha="center", fontsize=9, weight="bold" if r.checks_passed >= 4 else None, color=INK if r.checks_passed >= 4 else GREY)
ax.set_xticks(xs); ax.set_xticklabels([lab[f] for f in g.factor], fontsize=8.6); ax.set_ylabel("Average miss (km/h)"); ax.set_ylim(0, 10.5)
ax.legend(handles=[Patch(color="#c9d3e0", label="Other days"), Patch(color=C["hko"], label="Problem days (accepted)"), Patch(color="#9aa3ae", label="Problem days (not accepted)")], frameon=False, fontsize=8.3, loc="upper right")
clean(ax); plt.tight_layout(); fig.savefig("figures/W4_factors.png", dpi=250); plt.close(fig)

# W5 benchmark
L = pd.read_csv("../../task2/wind_benchmark/tables/t2_3_by_lead.csv")
mo = pd.read_csv("../../task2/pm4_v6/tables/t2_wind_patterns_by_time.csv"); mo = mo[mo.dimension == "month"].copy(); mo["m"] = mo.group.astype(int); mo = mo.sort_values("m")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"wspace": 0.32})
for s, lab in [("jma", "JMA"), ("gfs", "GFS"), ("hko", "HKO")]:
    a.plot(L.lead, L[f"cal_{s}_is"], "-o", color=C[s], lw=2.4 if s == "hko" else 1.8, ms=3.5, label=lab)
    b.plot(mo.m, mo[f"score_{s}"], "-o", color=C[s], lw=2.4 if s == "hko" else 1.8, ms=3.5, label=lab)
a.plot(L.lead, L.cal_clim_is, "--", color=GREY, lw=1.5, label="Normal for the month")
a.set_xticks(range(1, 8)); a.set_xlabel("Days ahead"); a.set_ylabel("Interval score after correction"); a.set_ylim(12, 21.3)
a.set_title("(a) By lead time", loc="left", fontsize=10); a.legend(frameon=False, fontsize=8, loc="upper left", ncol=2); clean(a)
b.set_xticks(range(1, 13)); b.set_xticklabels(M); b.set_xlabel("Month (2024 and 2025 pooled)"); b.set_ylim(12, 22.5)
b.set_title("(b) By month, days 1–7", loc="left", fontsize=10); clean(b)
plt.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.17); fig.savefig("figures/W5_benchmark.png", dpi=250); plt.close(fig)
print("ok")
