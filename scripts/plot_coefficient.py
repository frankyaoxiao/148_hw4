"""
scripts/plot_coefficient.py  —  Part 1.8
=========================================
Plot the DDPM loss coefficient
    β_t² / (2 σ_t² α_t (1 - ᾱ_t))
vs. t on a log-scale y-axis.

Usage::
    python scripts/plot_coefficient.py --T 1000 --beta_start 1e-4 --beta_end 0.02
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np


def linear_schedule(T: int, beta_start: float, beta_end: float):
    return np.linspace(beta_start, beta_end, T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--T",          type=int,   default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end",   type=float, default=0.02)
    parser.add_argument("--out",        type=str,   default="coefficient_plot.png")
    args = parser.parse_args()

    # DDPM linear schedule and the derived quantities.
    betas = linear_schedule(args.T, args.beta_start, args.beta_end)  # β_t,   t = 1..T
    alphas = 1.0 - betas                                            # α_t = 1 - β_t
    alpha_bars = np.cumprod(alphas)                                 # ᾱ_t = ∏_{s≤t} α_s
    sigma2 = betas                                                  # σ_t² = β_t   (Eq. 7)

    # Loss coefficient  β_t² / (2 σ_t² α_t (1 - ᾱ_t))   (Problem 1.7 / Eq. 12).
    coefficient = betas**2 / (2.0 * sigma2 * alphas * (1.0 - alpha_bars))

    t = np.arange(1, args.T + 1)
    plt.figure(figsize=(7, 4.5))
    plt.semilogy(t, coefficient, color="#B17039")
    plt.xlabel("timestep  t")
    plt.ylabel(r"$\beta_t^2 \,/\, (2\,\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t))$")
    plt.title(
        f"DDPM loss coefficient vs. t  "
        f"(T={args.T}, β: {args.beta_start:g}→{args.beta_end:g})"
    )
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close()
    print(f"Saved: {args.out}")
    print(
        f"Coefficient range: max={coefficient.max():.4g} (near t=1), "
        f"min={coefficient.min():.4g} (near t=T) — smaller for large t."
    )


if __name__ == "__main__":
    main()
