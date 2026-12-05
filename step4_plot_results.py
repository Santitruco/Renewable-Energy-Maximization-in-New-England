"""STEP 4 -- Plot the main result: budget shadow price (C1 dual) and delivered RE vs budget."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

s = pd.read_csv("results_sweep.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for cf, lab, col in [("obs", "Observed CF", "#c05621"), ("atb", "ATB CF", "#2b6cb0")]:
    d = s[s.cf == cf]
    ax[0].plot(d["B_$bn"], d["shadow_MWh_per_$M"], "o-", ms=4, color=col, label=lab)
    ax[1].plot(d["B_$bn"], d["RE_delivered_TWh"], "o-", ms=4, color=col, label=lab)
for x, t in [(0.248, "wind cap\nbinds"), (0.94, "solar cap\nbinds;\nbattery next"), (1.13, "all caps\nbind")]:
    ax[0].axvline(x, color="grey", ls=":", lw=1); ax[0].text(x + 0.01, 24000, t, fontsize=8, va="top")
ax[0].set(xlabel="Annual budget B ($bn/yr)", ylabel="Shadow price of budget (MWh per extra $1M/yr)",
          title="C1 dual: marginal renewable MWh per dollar")
ax[1].set(xlabel="Annual budget B ($bn/yr)", ylabel="Renewable energy delivered, Z (TWh/yr)",
          title="Objective vs budget")
for a in ax: a.grid(alpha=.3); a.legend()
fig.suptitle("Us = 6,708 MW, Uw = 1,735 MW, θ = 1,399 MW  (HiGHS dual simplex, 8,760 h)", fontsize=10)
fig.tight_layout(); fig.savefig("shadow_price_vs_budget.png", dpi=150)
print("saved")
