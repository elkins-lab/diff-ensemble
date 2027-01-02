import os

import biotite.structure.io.pdb as pdb
import numpy as np
import pytest

from diff_ensemble import load_ensemble_from_pdb
from diff_ensemble.io import load_saxs, save_ensemble_to_pdb

SIC1_SAXS = os.path.join(os.path.dirname(__file__), "data", "sic1_saxs.dat")


@pytest.mark.parametrize("n_models", [1, 3])
def test_load_ensemble_round_trip(tmp_path, n_models):
    coords = np.linspace(-2, 4, n_models * 18).reshape(n_models, 6, 3)
    file_path = tmp_path / "ensemble.pdb"
    save_ensemble_to_pdb(coords, str(file_path), res_names=["GLY", "ALA"])

    loaded = load_ensemble_from_pdb(file_path)

    assert loaded.shape == coords.shape
    np.testing.assert_allclose(loaded, coords, rtol=0, atol=0.000501)


def test_load_ensemble_rejects_side_chain_atoms(tmp_path):
    file_path = tmp_path / "side_chain.pdb"
    save_ensemble_to_pdb(np.zeros((1, 3, 3)), str(file_path))
    lines = file_path.read_text().splitlines()
    atom = next(line for line in lines if line.startswith("ATOM"))
    lines.insert(lines.index(atom), atom[:12] + " CB " + atom[16:])
    file_path.write_text("\n".join(lines) + "\n")

    with pytest.raises(ValueError, match="only N, CA, C"):
        load_ensemble_from_pdb(file_path)


def test_load_ensemble_rejects_inconsistent_models(tmp_path):
    file_path = tmp_path / "inconsistent.pdb"
    save_ensemble_to_pdb(np.zeros((2, 3, 3)), str(file_path), res_names=["ALA"])
    text = file_path.read_text()
    first_model, end, remainder = text.partition("ENDMDL")
    file_path.write_text(first_model + end + remainder.replace("ALA", "GLY"))

    with pytest.raises(ValueError):
        load_ensemble_from_pdb(file_path)


def test_save_ensemble_to_pdb(tmp_path):
    """
    Test the PDB ensemble export utility.
    """
    ensemble_size = 3
    n_res = 5
    n_atoms = n_res * 3  # N-Ca-C

    # Create dummy coordinates
    coords = np.random.rand(ensemble_size, n_atoms, 3).astype(np.float32)

    file_path = os.path.join(tmp_path, "test_ensemble.pdb")
    res_names = ["GLY", "ALA", "SER", "VAL", "LEU"]

    # Act
    save_ensemble_to_pdb(coords, file_path, res_names=res_names)

    # Assert
    assert os.path.exists(file_path)

    # Read back and check
    pdb_file = pdb.PDBFile.read(file_path)
    stack = pdb_file.get_structure()

    assert stack.box is None  # PDB doesn't necessarily have a box
    assert stack.coord.shape == (ensemble_size, n_atoms, 3)
    assert stack.res_name[0] == "GLY"
    assert stack.res_name[3] == "ALA"  # Second residue, atoms are 0,1,2 (GLY) then 3,4,5 (ALA)
    assert np.allclose(stack.coord, coords, atol=1e-3)


def test_save_ensemble_to_pdb_default_res_names(tmp_path):
    """
    When res_names is omitted the function should default every residue to 'ALA'.
    """
    ensemble_size = 2
    n_res = 4
    n_atoms = n_res * 3

    coords = np.random.rand(ensemble_size, n_atoms, 3).astype(np.float32)
    file_path = str(tmp_path / "default_resnames.pdb")

    # Call without res_names — should not raise
    save_ensemble_to_pdb(coords, file_path)  # no res_names kwarg

    assert os.path.exists(file_path)

    pdb_file = pdb.PDBFile.read(file_path)
    stack = pdb_file.get_structure()

    # Every residue name should be the ALA default
    assert all(name == "ALA" for name in stack.res_name), (
        f"Expected all 'ALA', got: {set(stack.res_name)}"
    )


def test_save_ensemble_to_pdb_mismatched_res_names(tmp_path):
    """Providing too few or too many res_names should raise ValueError."""
    ensemble_size = 1
    n_res = 10
    coords = np.zeros((ensemble_size, n_res * 3, 3))
    file_path = str(tmp_path / "mismatch.pdb")

    # Only 5 names for 10 residues
    short_names = ["ALA"] * 5
    with pytest.raises(ValueError, match="Length of res_names"):
        save_ensemble_to_pdb(coords, file_path, res_names=short_names)


def test_save_ensemble_rejects_non_backbone_atom_count(tmp_path):
    """An atom count that is not a multiple of 3 must raise, not silently truncate."""
    coords = np.zeros((2, 11, 3))  # 11 atoms: not a whole number of N-CA-C residues
    with pytest.raises(ValueError, match="multiple of 3"):
        save_ensemble_to_pdb(coords, str(tmp_path / "bad.pdb"))


def test_save_ensemble_rejects_wrong_dimensionality(tmp_path):
    """A 2-D coordinate array must raise a clear error."""
    coords = np.zeros((9, 3))  # missing the ensemble dimension
    with pytest.raises(ValueError, match="Expected coords shape"):
        save_ensemble_to_pdb(coords, str(tmp_path / "bad.pdb"))


def test_save_ensemble_accepts_jax_arrays(tmp_path):
    """Coordinates straight out of the model (JAX arrays) must round-trip."""
    import jax.numpy as jnp

    coords = jnp.asarray(np.random.rand(2, 9, 3).astype(np.float32))
    file_path = str(tmp_path / "jax.pdb")
    save_ensemble_to_pdb(coords, file_path)

    stack = pdb.PDBFile.read(file_path).get_structure()
    assert stack.coord.shape == (2, 9, 3)
    assert np.allclose(stack.coord, np.asarray(coords), atol=1e-3)


def test_load_saxs_reads_the_reference_profile_and_skips_comments():
    q, intensity, sigma = load_saxs(SIC1_SAXS, q_unit="1/A")

    assert q.shape == intensity.shape == (19,)
    assert q[0] == pytest.approx(0.010)
    assert intensity[0] == pytest.approx(1.0)
    assert sigma is None


def test_load_saxs_reads_the_error_column_when_present(tmp_path):
    path = tmp_path / "with_errors.dat"
    path.write_text("# q I sigma\n0.1 2.0 0.05\n\n0.2 1.0 0.02\n\n", encoding="utf-8")

    q, intensity, sigma = load_saxs(str(path), q_unit="1/A")

    assert q.tolist() == [0.1, 0.2]
    assert intensity.tolist() == [2.0, 1.0]
    # Narrows the Optional for mypy, and fails loudly if the column is dropped.
    assert sigma is not None
    assert sigma.tolist() == [0.05, 0.02]


def test_load_saxs_converts_nanometres_to_angstrom(tmp_path):
    path = tmp_path / "nm.dat"
    path.write_text("1.0 5.0\n2.0 4.0\n", encoding="utf-8")

    q, _, _ = load_saxs(str(path), q_unit="1/nm")

    assert q.tolist() == pytest.approx([0.1, 0.2])


def test_load_saxs_requires_a_known_q_unit():
    # The missing keyword is the point of the test, so mypy's complaint is
    # correct and has to be silenced rather than fixed.
    with pytest.raises(TypeError):
        load_saxs(SIC1_SAXS)  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="q_unit must be"):
        load_saxs(SIC1_SAXS, q_unit="A")


def test_load_saxs_rejects_lines_without_two_or_three_columns(tmp_path):
    path = tmp_path / "bad.dat"
    path.write_text("0.1 2.0\n0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="bad.dat:2: expected 2 or 3 columns, got 1"):
        load_saxs(str(path), q_unit="1/A")


@pytest.mark.parametrize("content", ["", "# only a comment\n\n"])
def test_load_saxs_rejects_files_without_data(tmp_path, content):
    path = tmp_path / "empty.dat"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="no data rows"):
        load_saxs(str(path), q_unit="1/A")


def test_load_saxs_rejects_mixed_column_counts(tmp_path):
    path = tmp_path / "mixed.dat"
    path.write_text("0.1 2.0\n0.2 1.0 0.05\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mixed.dat:2: expected 2 columns, got 3"):
        load_saxs(str(path), q_unit="1/A")


def test_load_saxs_rejects_non_numeric_values(tmp_path):
    path = tmp_path / "text.dat"
    path.write_text("0.1 2.0\n0.2 NA\n", encoding="utf-8")

    with pytest.raises(ValueError, match="text.dat:2: could not parse values as numbers"):
        load_saxs(str(path), q_unit="1/A")


@pytest.mark.parametrize(
    "content",
    [
        "0.1 2.0\n0.2 nan\n",
        "0.1 2.0\n0.2 inf\n",
        "nan 2.0\n0.2 1.0\n",
        "0.1 2.0 0.05\n0.2 1.0 inf\n",
    ],
)
def test_load_saxs_rejects_non_finite_values(tmp_path, content):
    path = tmp_path / "nonfinite.dat"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="values must be finite"):
        load_saxs(str(path), q_unit="1/A")


@pytest.mark.parametrize("q_value", ["0.0", "-0.1"])
def test_load_saxs_rejects_non_positive_q(tmp_path, q_value):
    path = tmp_path / "q.dat"
    path.write_text(f"{q_value} 2.0\n0.2 1.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="q values must be positive"):
        load_saxs(str(path), q_unit="1/A")


@pytest.mark.parametrize("rows", ["0.2 2.0\n0.1 1.0\n", "0.1 2.0\n0.1 1.0\n"])
def test_load_saxs_rejects_non_increasing_q(tmp_path, rows):
    path = tmp_path / "order.dat"
    path.write_text(rows, encoding="utf-8")

    with pytest.raises(ValueError, match="q values must be strictly increasing"):
        load_saxs(str(path), q_unit="1/A")


@pytest.mark.parametrize("sigma", ["0.0", "-0.05"])
def test_load_saxs_rejects_non_positive_sigma(tmp_path, sigma):
    path = tmp_path / "sigma.dat"
    path.write_text(f"0.1 2.0 {sigma}\n0.2 1.0 0.05\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sigma values must be positive"):
        load_saxs(str(path), q_unit="1/A")


def test_load_saxs_accepts_negative_intensity(tmp_path):
    path = tmp_path / "negative.dat"
    path.write_text("0.1 -2.0\n0.2 1.0\n", encoding="utf-8")

    _, intensity, _ = load_saxs(str(path), q_unit="1/A")

    assert intensity.tolist() == [-2.0, 1.0]


def test_load_saxs_reads_crlf_and_tab_separated_files(tmp_path):
    path = tmp_path / "crlf.dat"
    path.write_bytes(b"0.1\t2.0\t0.05\r\n0.2\t1.0\t0.02\r\n")

    q, intensity, sigma = load_saxs(str(path), q_unit="1/A")

    assert q.tolist() == [0.1, 0.2]
    assert intensity.tolist() == [2.0, 1.0]
    assert sigma is not None
    assert sigma.tolist() == [0.05, 0.02]
