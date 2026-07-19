"""Spoilage-aware Monte Carlo cold-chain simulation.

For each commodity, simulates a distribution-center perishable inventory
over the 28-day holdout under three stochastic drivers:

  demand     LightGBM forecast + bootstrapped model residuals
  lead time  Triangular(min, mode, max) days, origin -> DC reefer transit
  shelf life age-tracked FIFO inventory; units older than the commodity's
             shelf life are written off at salvage value

Policy: periodic-review order-up-to S = mu_LT+R + z * sigma * sqrt(LT+R).
Sweeping z exposes the perishables tradeoff a grocery/CPG planner lives
with: service level rises with safety stock, but so does spoilage waste.

KPIs per (commodity, z): fill rate, stockout days, waste fraction,
holding / stockout / spoilage / ordering cost, total cost.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve  # noqa: E402

RNG = np.random.default_rng(42)


def simulate(demand, yhat, z, sigma, shelf, lt_cfg, cost, unit_value):
    """Vectorized across runs; inventory tracked by age bucket (FIFO)."""
    n_runs, horizon = demand.shape
    lt_mean = (lt_cfg["min"] + lt_cfg["mode"] + lt_cfg["max"]) / 3
    mu = yhat.mean()
    # coverage: mean transit + review cycle; z buys protection for the rest
    review = 3                                  # order every 3 days (per-lane reality)
    cover = lt_mean + review
    S = mu * cover + z * sigma * np.sqrt(cover)

    inv = np.zeros((n_runs, shelf))            # age buckets, 0 = freshest
    # steady-state opening position: S on hand, spread over youngest ages
    fill_ages = max(1, min(shelf - 1, 4))
    inv[:, :fill_ages] = S / fill_ages
    pipeline = np.zeros((n_runs, horizon + lt_cfg["max"] + 2))
    filled = np.zeros(n_runs); stockout_days = np.zeros(n_runs)
    waste = np.zeros(n_runs); on_hand_sum = np.zeros(n_runs)
    orders = np.zeros(n_runs); outstanding = np.zeros(n_runs)

    for t in range(horizon):
        inv[:, 0] += pipeline[:, t]            # arrivals are fresh
        outstanding -= pipeline[:, t]
        pipeline[:, t] = 0.0

        d = demand[:, t]
        # FIFO: consume oldest first
        remaining = d.copy()
        for age in range(shelf - 1, -1, -1):
            take = np.minimum(inv[:, age], remaining)
            inv[:, age] -= take
            remaining -= take
        served = d - remaining
        filled += served
        stockout_days += (remaining > 0).astype(float)

        # age the stock; expiring bucket -> waste
        waste += inv[:, shelf - 1]
        inv[:, 1:] = inv[:, :-1]
        inv[:, 0] = 0.0
        oh = inv.sum(axis=1)
        on_hand_sum += oh

        # periodic review, order up to S
        if t % review:
            continue
        position = oh + outstanding
        qty = np.maximum(S - position, 0.0)
        place = qty > mu * 0.25                # min dispatch quantity
        if place.any():
            lts = np.round(RNG.triangular(lt_cfg["min"], lt_cfg["mode"],
                                          lt_cfg["max"], size=n_runs)).astype(int)
            arrive = t + np.maximum(lts, 1)
            idx = np.flatnonzero(place)
            pipeline[idx, arrive[idx]] += qty[idx]
            outstanding[idx] += qty[idx]
            orders[idx] += 1

    tot_d = demand.sum(axis=1)
    fill = np.divide(filled, tot_d, out=np.ones_like(filled), where=tot_d > 0)
    holding = on_hand_sum * cost["holding_per_unit_day"] * unit_value
    lost = (tot_d - filled) * cost["stockout_per_unit"] * unit_value
    spoil = waste * unit_value * (1 - cost["spoilage_salvage"])
    ordering = orders * cost["order_fixed"]
    total = holding + lost + spoil + ordering
    received = filled + waste + inv.sum(axis=1)
    return {
        "fill_rate": fill.mean(),
        "stockout_days": stockout_days.mean(),
        "waste_frac": float((waste / np.maximum(received, 1)).mean()),
        "avg_on_hand": (on_hand_sum / horizon).mean(),
        "holding_cost": holding.mean(), "stockout_cost": lost.mean(),
        "spoilage_cost": spoil.mean(), "ordering_cost": ordering.mean(),
        "total_cost": total.mean(),
        "total_cost_p95": float(np.percentile(total, 95)),
        "order_up_to": float(S),
    }


def main() -> None:
    cfg = load_config()
    sim = cfg["simulation"]
    res = resolve(cfg["data"]["results_dir"])
    figs = resolve(cfg["data"]["figures_dir"]); figs.mkdir(parents=True, exist_ok=True)

    fc = pd.read_csv(res / "lgbm_forecasts.csv", parse_dates=["date"])
    rs = pd.read_csv(res / "lgbm_residuals.csv")

    rows = []
    for comm, g in fc.groupby("commodity"):
        g = g.sort_values("date")
        pool = rs.loc[rs["commodity"] == comm, "residual"].to_numpy()
        if len(pool) < 5:
            continue
        sigma = float(pool.std(ddof=1)) or 1.0
        yhat = g["yhat"].to_numpy()
        demand = np.clip(yhat[None, :] +
                         RNG.choice(pool, size=(sim["n_runs"], len(yhat))), 0, None)
        shelf = int(cfg["shelf_life"].get(comm, 14))
        # unit value proxy: $ per 10k-lb unit from wholesale price if
        # available, else flat $1,500 (typical mixed-produce value)
        unit_value = 1500.0
        for z in sim["service_z_grid"]:
            k = simulate(demand, yhat, z, sigma, shelf,
                         sim["lead_time_days"], sim["cost"], unit_value)
            k.update(commodity=comm, z=z, shelf_life=shelf)
            rows.append(k)
        print(f"  {comm}: {sim['n_runs']} runs x {len(sim['service_z_grid'])} policies "
              f"(shelf {shelf}d)")

    results = pd.DataFrame(rows)
    results.to_csv(res / "simulation_results.csv", index=False)
    opt = (results.sort_values("total_cost")
                  .groupby("commodity").first().reset_index())
    opt.to_csv(res / "simulation_optimal.csv", index=False)

    # service vs waste frontier
    agg = results.groupby("z").agg(fill=("fill_rate", "mean"),
                                   waste=("waste_frac", "mean"),
                                   cost=("total_cost", "sum")).reset_index()
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(agg["z"], agg["fill"] * 100, "o-", color="tab:blue", label="fill rate %")
    ax1.plot(agg["z"], agg["waste"] * 100, "^-", color="tab:green", label="waste %")
    ax1.set_xlabel("safety stock z"); ax1.set_ylabel("percent")
    ax1.legend(loc="center left")
    ax2 = ax1.twinx()
    ax2.plot(agg["z"], agg["cost"], "s--", color="tab:red")
    ax2.set_ylabel("28-day total cost ($)", color="tab:red")
    plt.title("Perishables tradeoff: service vs spoilage vs cost")
    plt.tight_layout()
    plt.savefig(figs / "sim_service_waste_frontier.png", dpi=150); plt.close()

    print(results.groupby("z")[["fill_rate", "waste_frac", "total_cost"]]
                 .mean().round(3).to_string())


if __name__ == "__main__":
    main()
