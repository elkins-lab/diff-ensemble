"""Render the DiffEnsemble README hero figure."""

import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

from diff_ensemble import EnsembleVAE
from diff_ensemble.model import build_backbone_coords

# --- design tokens (validated palette, light surface) ---------------------
SURFACE = "#ffffff"
TEXT_1 = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"

mpl.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "text.color": TEXT_1,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10.5,
    }
)


def recessive(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)


def build_uniform(phi_deg, psi_deg, n_res):
    t = np.tile([[np.radians(phi_deg), np.radians(psi_deg)]], (n_res, 1))
    return np.asarray(build_backbone_coords(jnp.array(t)[None]))[0]


def principal_plane(xyz):
    """Project onto the two dominant principal axes, for a clean side view."""
    c = xyz - xyz.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return c @ vt[:2].T


def rms_rg_of(coords):
    """Ensemble root-mean-square Rg, sqrt(<Rg^2>) - the SAXS-comparable average."""
    centre = coords.mean(axis=1, keepdims=True)
    rg_sq = np.mean(np.sum((coords - centre) ** 2, axis=-1), axis=1)
    return float(np.sqrt(np.mean(rg_sq)))


fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
fig.subplots_adjust(left=0.045, right=0.985, top=0.80, bottom=0.12, wspace=0.22)

TITLE_Y, SUB_Y = 0.955, 0.905


def panel_heading(ax, title, subtitle):
    """Column heading placed in figure space so it cannot collide with the axes."""
    x = ax.get_position().x0
    fig.text(x, TITLE_Y, title, fontsize=10.5, color=TEXT_1, va="bottom", ha="left")
    fig.text(x, SUB_Y, subtitle, fontsize=8.5, color=TEXT_2, va="bottom", ha="left")


# --- Panel A: canonical secondary structure, built from torsions ----------
ax = axes[0]
specs = [
    ("\u03b1-helix", -57.0, -47.0, S1),
    ("\u03b2-strand", -139.0, 135.0, S2),
    ("PPII", -75.0, 145.0, S3),
]
traces = []
for label, phi, psi, colour in specs:
    ca = build_uniform(phi, psi, 18)[1::3]
    p = principal_plane(ca)
    traces.append((label, colour, p[:, 1], p[:, 0]))  # long axis vertical

y_floor = min(ys.min() for _, _, _, ys in traces)
for i, (label, colour, xs, ys) in enumerate(traces):
    x_off = i * 22.0
    ax.plot(xs + x_off, ys, color=colour, linewidth=2.0, solid_capstyle="round", zorder=3)
    ax.scatter(xs + x_off, ys, s=11, color=colour, zorder=4, linewidths=0)
    ax.text(
        x_off,
        y_floor - 4.0,
        label,
        ha="center",
        va="top",
        fontsize=9.5,
        color=TEXT_1,
        fontweight="bold",
    )

ax.set_aspect("equal")
ax.axis("off")
ax.set_ylim(y_floor - 13.0, max(ys.max() for _, _, _, ys in traces) + 3.0)
ax.set_xlim(-14.0, 2 * 22.0 + 14.0)
panel_heading(
    ax,
    "Canonical backbones, built from (\u03c6, \u03c8)",
    "C\u03b1 trace \u00b7 rise/residue 1.5 / 3.4 / 3.1 \u00c5",
)

# --- Panel B: generated ensemble overlay ----------------------------------
ax = axes[1]
SEQ_LEN, M = 60, 120
model = EnsembleVAE(seq_len=SEQ_LEN, latent_dim=32, ensemble_size=M)
rng = jax.random.PRNGKey(3)
params = model.init(rng, jnp.ones((1, SEQ_LEN, 4)), rng)["params"]
torsions, _, _ = model.apply({"params": params}, jnp.ones((1, SEQ_LEN, 4)), rng)
coords = np.asarray(model.generate_coordinates(torsions))
ca_ens = coords[:, 1::3, :]

for i in range(M):
    p = principal_plane(ca_ens[i])
    ax.plot(p[:, 0], p[:, 1], color=S1, linewidth=0.9, alpha=0.13, solid_capstyle="round")
p0 = principal_plane(ca_ens[0])
ax.plot(p0[:, 0], p0[:, 1], color=S1, linewidth=2.0, solid_capstyle="round", zorder=5)
ax.set_aspect("equal")
ax.axis("off")
panel_heading(
    ax,
    "Sampled ensemble \u2014 120 conformers, 60 residues",
    "One forward pass of the VAE prior (untrained), vmapped on one device",
)

# --- Panel C: Flory scaling ------------------------------------------------
ax = axes[2]
lengths = [20, 30, 50, 75, 100, 150]
rgs = []
for n in lengths:
    m = EnsembleVAE(seq_len=n, latent_dim=16, ensemble_size=60)
    r = jax.random.PRNGKey(42)
    p = m.init(r, jnp.ones((1, n, 4)), r)["params"]
    t, _, _ = m.apply({"params": p}, jnp.ones((1, n, 4)), r)
    rgs.append(rms_rg_of(np.asarray(m.generate_coordinates(t))))
rgs = np.array(rgs)

nu, logk = np.polyfit(np.log(lengths), np.log(rgs), 1)
fit_x = np.linspace(min(lengths) * 0.92, max(lengths) * 1.08, 100)
ax.plot(
    fit_x,
    np.exp(logk) * fit_x**nu,
    color=TEXT_2,
    linewidth=1.4,
    linestyle="--",
    zorder=2,
    dashes=(4, 3),
)
ax.scatter(lengths, rgs, s=46, color=S1, zorder=4, linewidths=1.6, edgecolors=SURFACE)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Chain length N (residues)")
ax.set_ylabel("$\\sqrt{\\langle R_g^2 \\rangle}$  (\u00c5)")
recessive(ax, grid_axis="both")
ax.set_xticks(lengths)
ax.set_xticklabels([str(n) for n in lengths])
ax.set_yticks([8, 10, 15, 20, 25])
ax.set_yticklabels(["8", "10", "15", "20", "25"])
ax.minorticks_off()
ax.text(
    0.045,
    0.90,
    f"$R_g \\propto N^{{{nu:.2f}}}$",
    transform=ax.transAxes,
    fontsize=13,
    color=S1,
    fontweight="semibold",
    va="top",
)
ax.text(
    0.045,
    0.80,
    "Flory good solvent: 0.588",
    transform=ax.transAxes,
    fontsize=8.5,
    color=TEXT_2,
    va="top",
)
panel_heading(
    ax,
    "Polymer scaling of the generated prior",
    "Root-mean-square radius of gyration vs chain length",
)

out = "docs/assets/hero.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
print("wrote", out)
print("lengths:", lengths)
print("Rg:", [round(float(v), 2) for v in rgs])
print("nu =", round(float(nu), 3))
