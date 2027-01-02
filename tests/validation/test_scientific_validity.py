"""Scientific validation tests for DiffEnsemble.

These tests exercise physical self-consistency of the generative model
(Flory scaling, Sic1 Rg) using the reference SAXS data shipped with the
package.  They do **not** require a trained model — they validate that the
random-initialised model produces physically reasonable geometry.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_ensemble import load_saxs
from diff_ensemble.model import EnsembleVAE

# Path to reference experimental data
_DATA_DIR = Path(__file__).parent.parent / "data"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_sic1_saxs() -> tuple:
    """Load Sic1 SAXS data from the bundled .dat file.

    Returns:
        ``(q_values, intensities)`` as NumPy arrays.
    """
    dat_path = _DATA_DIR / "sic1_saxs.dat"
    q_values, intensities, _ = load_saxs(str(dat_path), q_unit="1/A")
    return q_values, intensities


def _compute_rg(coords: jnp.ndarray) -> float:
    """Return the ensemble root-mean-square Rg (Å) for ``(M, N, 3)`` coords.

    This is sqrt(<Rg²>), the quantity a Guinier fit of the ensemble-averaged
    SAXS intensity recovers — not the mean of the per-model Rg.
    """
    center = jnp.mean(coords, axis=1, keepdims=True)
    sq_dist = jnp.sum((coords - center) ** 2, axis=-1)
    rg_sq_per_model = jnp.mean(sq_dist, axis=1)
    return float(jnp.sqrt(jnp.mean(rg_sq_per_model)))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_polymer_scaling():
    """Validate Flory's scaling law: Rg ∝ N^ν with ν ≈ 0.588.

    A randomly initialised VAE should still produce backbone geometries that
    fall within the physical scaling range 0.35 < ν < 0.75.
    """
    seq_lengths = [20, 50, 100, 150]
    latent_dim = 16
    ensemble_size = 50
    rng = jax.random.PRNGKey(42)

    rgs = []
    for N in seq_lengths:
        model = EnsembleVAE(seq_len=N, latent_dim=latent_dim, ensemble_size=ensemble_size)
        params = model.init(rng, jnp.ones((1, N, 4)), rng)["params"]  # type: ignore[index]
        torsions, _, _ = model.apply({"params": params}, jnp.ones((1, N, 4)), rng)  # type: ignore[misc]
        coords = model.generate_coordinates(torsions)
        rgs.append(_compute_rg(coords))

    log_N = np.log(seq_lengths)
    log_Rg = np.log(rgs)
    slope, _ = np.polyfit(log_N, log_Rg, 1)

    print(f"Calculated Flory Exponent: {slope:.3f}")
    assert 0.35 < slope < 0.75, f"Flory exponent {slope:.3f} outside physical range [0.35, 0.75]"


def test_sic1_reference_data_integrity():
    """The bundled Sic1 SAXS reference profile is loadable and well-formed.

    Reference: Gomes et al., JACS 2020.
    """
    q_values, intensities = _load_sic1_saxs()
    assert len(q_values) > 0, "sic1_saxs.dat must be non-empty"
    assert q_values[0] < 0.05, "Data should start in the Guinier region (q < 0.05 Å⁻¹)"
    assert q_values[-1] >= 0.15, "Data should extend into the intermediate q range"
    # The profile should be monotonically decreasing (for a disordered protein)
    assert np.all(np.diff(intensities) < 0), "SAXS profile should be monotonically decreasing"


def test_untrained_sic1_ensemble_is_well_formed():
    """An untrained 90-residue ensemble yields finite, non-degenerate geometry.

    This is a smoke test of the generative path at Sic1's chain length.  It
    deliberately makes no claim about agreement with experiment — see
    :func:`test_sic1_rg_matches_experiment` for that.
    """
    seq_len = 90
    model = EnsembleVAE(seq_len=seq_len, latent_dim=32, ensemble_size=100)
    rng = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    assert np.all(np.isfinite(np.asarray(coords))), "Coordinates must be finite"
    avg_rg = _compute_rg(coords)
    assert avg_rg > 0.0
    # The ensemble must actually be an ensemble, not 100 copies of one structure.
    center = jnp.mean(coords, axis=1, keepdims=True)
    rg_per_model = jnp.sqrt(jnp.mean(jnp.sum((coords - center) ** 2, axis=-1), axis=1))
    assert float(jnp.std(rg_per_model)) > 0.1, "Ensemble shows no conformational spread"


@pytest.mark.xfail(
    strict=False,
    reason=(
        "Reproducing the experimental Sic1 Rg requires a model trained against the "
        "reference SAXS data. The untrained prior is more compact (~19.7 Å) than the "
        "experimental ensemble because it samples phi/psi broadly around zero with no "
        "excluded-volume term. Tracks the real target rather than asserting a range "
        "the untrained prior happens to fall in."
    ),
)
def test_sic1_rg_matches_experiment():
    """Benchmark: predicted Sic1 Rg should match the published ~30.5 Å.

    Reference: Gomes et al., JACS 2020. Sic1 is 90 residues; experimental
    Rg ≈ 30.5 Å from SAXS.
    """
    seq_len = 90
    model = EnsembleVAE(seq_len=seq_len, latent_dim=32, ensemble_size=100)
    rng = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    avg_rg = _compute_rg(coords)
    print(f"Predicted Sic1 Rg: {avg_rg:.2f} Å  (experimental: ~30.5 Å)")
    assert 28.0 < avg_rg < 33.0, f"Predicted Rg {avg_rg:.1f} Å does not match experiment (~30.5 Å)"


def test_guinier_consistency():
    """Verify that the predicted Rg matches the Rg derived from Guinier analysis.

    For small q (q*Rg < 1.3), the SAXS profile follows I(q) ≈ I(0) * exp(-q^2 * Rg^2 / 3).
    This test ensures that our SAXS kernel and Rg calculation are self-consistent.
    """
    from scipy.stats import linregress

    from diff_ensemble.observables import get_ensemble_saxs

    seq_len = 50
    model = EnsembleVAE(seq_len=seq_len, latent_dim=16, ensemble_size=50)
    rng = jax.random.PRNGKey(42)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    # 1. Calculate Rg directly from coordinates
    direct_rg = _compute_rg(coords)

    # 2. Calculate SAXS profile in the Guinier region
    q_values = jnp.linspace(0.001, 0.05, 30)
    # Dummy form factors (all ones for simplicity in consistency check)
    form_factors = jnp.ones((seq_len * 3, len(q_values)))
    intensities = get_ensemble_saxs(coords, q_values, form_factors)

    # 3. Guinier fit: ln(I) vs q^2
    x = np.square(q_values)
    y = np.log(intensities)

    # Only use points where q*Rg < 1.3
    mask = q_values * direct_rg < 1.3
    slope, _, _, _, _ = linregress(x[mask], y[mask])

    # Rg = sqrt(-3 * slope)
    guinier_rg = np.sqrt(-3 * slope)

    print(f"Direct Rg: {direct_rg:.3f} Å, Guinier Rg: {guinier_rg:.3f} Å")
    # They should match within a few percent. Exact agreement is not expected at
    # finite q: for a polydisperse ensemble ln<exp(-q²Rg²/3)> carries a positive
    # q⁴ curvature term, which biases the fitted slope low over any finite
    # window. See test_guinier_converges_to_rms_rg for the q → 0 limit.
    assert np.isclose(direct_rg, guinier_rg, rtol=0.05)


def test_guinier_converges_to_rms_rg():
    r"""The q → 0 Guinier limit recovers sqrt(<Rg²>), not <Rg>.

    This is why :meth:`EnsemblePredictor.compute_rg` returns the
    root-mean-square Rg. The ensemble intensity is the population-weighted sum
    of per-conformer intensities, and the Guinier expansion is linear in
    :math:`R_g^2`, so the slope measures :math:`\langle R_g^2 \rangle`.

    Over a wide window the fitted value sits *below* sqrt(<Rg²>) and can land
    near <Rg> by coincidence; the two are told apart only by shrinking the fit
    window, where the fit converges on sqrt(<Rg²>) and away from <Rg>.
    """
    from scipy.stats import linregress

    from diff_ensemble.observables import get_ensemble_saxs

    seq_len = 100
    model = EnsembleVAE(seq_len=seq_len, latent_dim=16, ensemble_size=50)
    rng = jax.random.PRNGKey(7)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    center = jnp.mean(coords, axis=1, keepdims=True)
    rg_sq = jnp.mean(jnp.sum((coords - center) ** 2, axis=-1), axis=1)
    rms_rg = float(jnp.sqrt(jnp.mean(rg_sq)))
    mean_rg = float(jnp.mean(jnp.sqrt(rg_sq)))

    # The two definitions must actually differ, or the test proves nothing.
    assert rms_rg > mean_rg, "Ensemble is monodisperse; cannot distinguish the definitions"

    def guinier_rg(q_rg_limit: float) -> float:
        q = jnp.linspace(1e-4, q_rg_limit / rms_rg, 60)
        intensities = get_ensemble_saxs(coords, q, jnp.ones((seq_len * 3, len(q))))
        slope = linregress(np.square(q), np.log(intensities)).slope
        return float(np.sqrt(-3 * slope))

    wide, narrow = guinier_rg(1.0), guinier_rg(0.3)
    print(f"<Rg>={mean_rg:.3f}  sqrt(<Rg²>)={rms_rg:.3f}  Guinier: {wide:.3f} → {narrow:.3f}")

    # Narrowing the window must move the fit toward sqrt(<Rg²>)...
    assert abs(narrow - rms_rg) < abs(wide - rms_rg)
    # ...converge on it...
    assert narrow == pytest.approx(rms_rg, rel=0.02)
    # ...and land closer to it than to the plain mean.
    assert abs(narrow - rms_rg) < abs(narrow - mean_rg)


def test_kratky_disorder_signature():
    """Validate that the ensemble produces a Kratky plot characteristic of an IDP.

    A Kratky plot (q^2 * I(q) vs q) for a folded protein shows a bell-shaped peak,
    while for an IDP it shows a plateau or monotonic increase at high q.
    """
    from diff_ensemble.observables import get_ensemble_saxs

    seq_len = 100
    model = EnsembleVAE(seq_len=seq_len, latent_dim=32, ensemble_size=50)
    rng = jax.random.PRNGKey(123)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    q_values = jnp.linspace(0.01, 0.5, 100)
    form_factors = jnp.ones((seq_len * 3, len(q_values)))
    intensities = get_ensemble_saxs(coords, q_values, form_factors)

    kratky = np.square(q_values) * intensities

    # For an IDP, the Kratky plot should not return to zero at high q.
    # We check that the value at q=0.4 is at least 50% of the maximum value.
    max_k = np.max(kratky)
    high_q_k = kratky[np.argmin(np.abs(q_values - 0.4))]

    print(f"Kratky max: {max_k:.3f}, high-q (0.4) value: {high_q_k:.3f}")
    assert high_q_k > 0.5 * max_k, "Kratky plot should not drop sharply for a disordered ensemble"


def test_ramachandran_physically_allowed():
    """Validate that predicted torsion angles are within physically plausible ranges.

    While we don't enforce a specific force field, the tanh activation and
    initialization should generally produce torsions that are not all clustered
    at zero or extreme values.
    """
    seq_len = 100
    model = EnsembleVAE(seq_len=seq_len, latent_dim=16)
    rng = jax.random.PRNGKey(7)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]

    phi = torsions[..., 0].flatten()
    psi = torsions[..., 1].flatten()

    # Check that we have a distribution, not just a single value
    assert np.std(phi) > 0.1
    assert np.std(psi) > 0.1

    # Check that they are within [-pi, pi]
    assert np.all(phi >= -np.pi) and np.all(phi <= jnp.pi)
    assert np.all(psi >= -np.pi) and np.all(psi <= jnp.pi)


def test_ped_parity_validation():
    """PED parity test against a mock reference ensemble.

    Loads a mock PED dataset (NPY tensor) and computes its ensemble-averaged
    Rg. Then initializes a DiffEnsemble model with matched parameters and
    generates a set of coordinates, asserting that both return valid Rg observables.
    """
    dat_path = _DATA_DIR / "mock_ped_ensemble.npy"
    if not dat_path.exists():
        pytest.skip("mock_ped_ensemble.npy not found")

    mock_coords = np.load(dat_path)
    ref_rg = _compute_rg(jnp.array(mock_coords))

    # Mock ensemble is shape (20, 150, 3) -> 50 residues
    seq_len = 50
    model = EnsembleVAE(seq_len=seq_len, latent_dim=16, ensemble_size=20)
    rng = jax.random.PRNGKey(42)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    model_rg = _compute_rg(coords)

    print(f"Reference PED Rg: {ref_rg:.2f} Å, Model Rg: {model_rg:.2f} Å")
    assert ref_rg > 0
    assert model_rg > 0


def test_end_to_end_and_rg_obey_ideal_chain_relation():
    r"""<R_ee²> ≈ 6<Rg²>, the ideal-chain relation.

    A Gaussian chain satisfies :math:`\langle R_{ee}^2 \rangle =
    6 \langle R_g^2 \rangle` exactly; a real chain with excluded volume sits
    somewhat above 6. The bounds are deliberately loose — the point is that
    the two size measures are mutually consistent, which holds only for the
    mean *square* averages, not for the means of the distances.
    """
    seq_len = 100
    model = EnsembleVAE(seq_len=seq_len, latent_dim=16, ensemble_size=200)
    rng = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.ones((1, seq_len, 4)), rng)["params"]  # type: ignore[index]
    torsions, _, _ = model.apply({"params": params}, jnp.ones((1, seq_len, 4)), rng)  # type: ignore[misc]
    coords = model.generate_coordinates(torsions)

    center = jnp.mean(coords, axis=1, keepdims=True)
    mean_rg_sq = float(jnp.mean(jnp.mean(jnp.sum((coords - center) ** 2, axis=-1), axis=1)))
    ree = jnp.linalg.norm(coords[:, -1, :] - coords[:, 0, :], axis=-1)
    mean_ree_sq = float(jnp.mean(jnp.square(ree)))

    ratio = mean_ree_sq / mean_rg_sq
    print(f"<R_ee²>/<Rg²> = {ratio:.2f} (ideal chain: 6.0)")
    assert 5.0 < ratio < 7.5, f"<R_ee²>/<Rg²> = {ratio:.2f} is far from the ideal-chain 6.0"
