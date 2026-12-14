"""Vibrational EELS from atomic trajectories by time autocorrelation of exit waves.

The time autocorrelation of auxiliary wavefunctions (TACAW) method computes one
multislice exit wave per frame of a molecular dynamics (or lattice dynamics)
trajectory. The power spectrum over time of the exit wave, after removing its
time average, gives the energy- and momentum-resolved inelastic signal.

Standard multislice potentials (independent atom model) move each neutral atom
rigidly, so they include impact scattering but not the long-range electric
field of polar vibrations (dipole scattering). ``born_charge_dipole_potential``
adds that field: each atom carries a dipole p = Z* u, where Z* is its Born
effective charge tensor and u its displacement from a reference position. The
projected potential of these dipoles, screened by the high-frequency
dielectric tensor, is added to every slice.

This module also generates classical harmonic trajectories from a phonopy
object, which lets long-range (non-analytic) dipole-dipole corrections enter
the lattice dynamics through phonopy's Born-charge treatment.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from ase import Atoms

# eV fs
PLANCK_EV_FS = 4.135667696
# e / epsilon_0 in V Angstrom (charge in units of e, lengths in Angstrom)
E_OVER_EPSILON0 = 180.951262
# Boltzmann constant in eV / K
KB_EV = 8.617333262e-5
# 1 eV in amu Angstrom^2 / ps^2
EV_TO_AMU_A2_PS2 = 9648.53321


def tacaw_spectrum(
    exit_waves: np.ndarray,
    frame_interval: float,
    axis: int = 0,
    window: Optional[str] = "hann",
    subtract_mean: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Power spectrum over time of a series of exit waves.

    Parameters
    ----------
    exit_waves : np.ndarray
        Complex exit waves with time along ``axis``. Usually these are in
        reciprocal space (one value per detector pixel or diffraction vector).
    frame_interval : float
        Time between frames [fs].
    axis : int
        Time axis.
    window : str or None
        Window applied along time before the Fourier transform. "hann" or None.
    subtract_mean : bool
        Remove the time-averaged (elastic) wave before the transform.

    Returns
    -------
    energies : np.ndarray
        Energy loss [eV], sorted in ascending order. Positive values are
        energy loss under the convention I(w) = |int dt exp(+i w t) psi(t)|^2.
    spectrum : np.ndarray
        Inelastic intensity per energy bin, same shape as ``exit_waves`` with
        the time axis replaced by energy. With normalized incident waves the
        sum over energies equals the time-averaged inelastic (fluctuating)
        intensity.
    """
    waves = np.moveaxis(np.asarray(exit_waves), axis, 0)
    n = waves.shape[0]

    if subtract_mean:
        waves = waves - waves.mean(axis=0, keepdims=True)

    if window is None:
        w = np.ones(n)
    elif window == "hann":
        w = np.hanning(n)
    else:
        raise ValueError(f"unknown window {window}")

    w = w.reshape((n,) + (1,) * (waves.ndim - 1))
    transformed = np.fft.fft(waves * w, axis=0)
    spectrum = np.abs(transformed) ** 2 / (n * np.sum(w**2))

    # numpy uses exp(-i w t); energy loss corresponds to negative numpy frequency
    energies = -PLANCK_EV_FS * np.fft.fftfreq(n, d=frame_interval)
    order = np.argsort(energies)
    energies = energies[order]
    spectrum = spectrum[order]
    return energies, np.moveaxis(spectrum, 0, axis)


def detailed_balance(
    energies: np.ndarray,
    spectrum: np.ndarray,
    temperature: float,
    axis: int = 0,
) -> np.ndarray:
    """
    Quantum correction of a classical (symmetric) vibrational spectrum.

    Multiplies by beta E / (1 - exp(-beta E)), the harmonic correction factor.
    Energy loss (E > 0) is weighted by n + 1 and gain (E < 0) by n, relative
    to the classical kT / |E| occupation.

    Parameters
    ----------
    energies : np.ndarray
        Energy loss [eV].
    spectrum : np.ndarray
        Classical spectrum with energy along ``axis``.
    temperature : float
        Temperature [K].
    """
    beta_e = np.asarray(energies) / (KB_EV * temperature)
    factor = np.ones_like(beta_e)
    nonzero = np.abs(beta_e) > 1e-12
    factor[nonzero] = beta_e[nonzero] / (-np.expm1(-beta_e[nonzero]))
    shape = [1] * np.ndim(spectrum)
    shape[axis] = -1
    return spectrum * factor.reshape(shape)


def _cic_deposit(values, x, y, nx, ny, dx, dy):
    """Cloud-in-cell deposition of point values onto a periodic 2D grid."""
    gx = x / dx
    gy = y / dy
    ix = np.floor(gx).astype(int)
    iy = np.floor(gy).astype(int)
    fx = gx - ix
    fy = gy - iy
    grid = np.zeros((nx, ny), dtype=float)
    for ox, wx in ((0, 1 - fx), (1, fx)):
        for oy, wy in ((0, 1 - fy), (1, fy)):
            np.add.at(grid, ((ix + ox) % nx, (iy + oy) % ny), values * wx * wy)
    return grid


def born_charge_dipole_potential(
    positions: np.ndarray,
    reference_positions: np.ndarray,
    born_charges: np.ndarray,
    cell: np.ndarray | Sequence[float],
    gpts: tuple[int, int],
    slice_limits: Sequence[tuple[float, float]],
    epsilon_inf: float | np.ndarray = 1.0,
    smearing: float = 0.5,
) -> np.ndarray:
    """
    Projected electrostatic potential of Born-charge dipoles in each slice.

    Each atom carries a dipole p = Z* u, where u is its displacement from
    ``reference_positions``. The projected potential of the in-plane dipole
    density in slice s is

        phi_s(k) = (e / epsilon_0) (-i k . P_s(k)) / (k . eps_inf . k)
                   * exp(-k^2 smearing^2 / 2),

    with the k = 0 term set to zero (no net field across the cell).

    Parameters
    ----------
    positions : np.ndarray
        Atomic positions in one frame [Angstrom], shape (n_atoms, 3).
    reference_positions : np.ndarray
        Reference positions (for example the time average) [Angstrom].
    born_charges : np.ndarray
        Born effective charge tensors [e], shape (n_atoms, 3, 3), with
        p_a = Z_ab u_b.
    cell : array
        Orthorhombic cell lengths [Angstrom], shape (3,) or a (3, 3) cell.
    gpts : tuple of int
        Grid points in x and y.
    slice_limits : sequence of (float, float)
        Slice boundaries along z [Angstrom], as in ``Potential.slice_limits``.
        Atoms are assigned to slices by their reference z position.
    epsilon_inf : float or np.ndarray
        High-frequency dielectric constant (scalar or 3 x 3 tensor; the
        in-plane 2 x 2 block is used).
    smearing : float
        Gaussian width of each dipole [Angstrom]. Removes the short-range part
        of the dipole field, which the atomic potentials already describe.

    Returns
    -------
    np.ndarray
        Projected potential [V Angstrom], shape (n_slices, nx, ny).

    Notes
    -----
    The out-of-plane dipole component (along the beam) projects to zero within
    a slice and is ignored. The longitudinal momentum transfer q_E = E / (hbar v)
    is also ignored, which is a good approximation for vibrational energy
    losses except at the very smallest in-plane momentum transfers.
    """
    cell = np.asarray(cell, dtype=float)
    if cell.ndim == 2:
        if not np.allclose(cell, np.diag(np.diag(cell))):
            raise ValueError("only orthorhombic cells are supported")
        cell = np.diag(cell)

    nx, ny = gpts
    dx = cell[0] / nx
    dy = cell[1] / ny

    u = positions - reference_positions
    u -= np.round(u / cell) * cell
    p = np.einsum("nab,nb->na", born_charges, u)

    eps = np.asarray(epsilon_inf, dtype=float)
    if eps.ndim == 0:
        eps = np.eye(3) * eps

    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)[None, :]
    k2 = kx**2 + ky**2
    keps = eps[0, 0] * kx**2 + (eps[0, 1] + eps[1, 0]) * kx * ky + eps[1, 1] * ky**2
    keps[0, 0] = 1.0
    kernel = E_OVER_EPSILON0 * np.exp(-0.5 * k2 * smearing**2) / keps
    kernel[0, 0] = 0.0

    ref = np.mod(reference_positions, cell)
    out = np.zeros((len(slice_limits), nx, ny), dtype=float)
    for s, (z0, z1) in enumerate(slice_limits):
        in_slice = (ref[:, 2] >= z0) & (ref[:, 2] < z1)
        if not np.any(in_slice):
            continue
        x = ref[in_slice, 0]
        y = ref[in_slice, 1]
        px = _cic_deposit(p[in_slice, 0], x, y, nx, ny, dx, dy) / (dx * dy)
        py = _cic_deposit(p[in_slice, 1], x, y, nx, ny, dx, dy) / (dx * dy)
        rho_k = -1j * (kx * np.fft.fft2(px) + ky * np.fft.fft2(py))
        out[s] = np.fft.ifft2(rho_k * kernel).real
    return out


def stabilize_slicing(
    positions: np.ndarray,
    reference_positions: np.ndarray,
    cell: np.ndarray,
    slice_thickness: float,
    freeze_z: bool = True,
    remove_drift: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare trajectory frames so that no atom changes slice as it vibrates.

    ``abtem.Potential`` places each atom in the slice that contains its z
    coordinate and wraps z periodically. If the atomic planes of a crystal sit
    on slice boundaries (for example a plane at z = 0), a vibrating atom jumps
    between neighboring slices, or between the entrance and exit surfaces, at
    random times. In a TACAW calculation these jumps add a spurious broadband
    signal that can be comparable to the phonon signal at high energy.

    This function translates every frame along z so that the reference planes
    sit in the middle of their slices (using the circular mean of the
    reference z positions modulo the slice thickness), and optionally removes
    the uniform drift of each frame relative to the reference.

    Parameters
    ----------
    positions : np.ndarray
        Positions [Angstrom], shape (n_times, n_atoms, 3).
    reference_positions : np.ndarray
        Reference (equilibrium) positions [Angstrom], shape (n_atoms, 3).
    cell : np.ndarray
        Cell vectors [Angstrom], shape (3, 3). Used for the minimum image when
        computing the drift.
    slice_thickness : float
        Slice thickness of the potential [Angstrom].
    freeze_z : bool
        If True, also return positions for the independent atom model
        potential with each atom at its (shifted) reference z. With an
        infinite projection the z displacement only enters through slice
        changes, so this removes the jumps entirely.
    remove_drift : bool
        If True, subtract the mean displacement of each frame.

    Returns
    -------
    potential_positions : np.ndarray
        Positions for the independent atom model potential, shape
        (n_times, n_atoms, 3).
    positions : np.ndarray
        Shifted positions with the full displacements (for example for
        ``born_charge_dipole_potential``), shape (n_times, n_atoms, 3).
    reference_positions : np.ndarray
        Shifted reference positions, shape (n_atoms, 3).
    """
    positions = np.array(positions, dtype=float)
    reference_positions = np.array(reference_positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    if cell.ndim == 1:
        cell = np.diag(cell)

    if remove_drift:
        frac = (positions - reference_positions[None]) @ np.linalg.inv(cell)
        frac -= np.round(frac)
        positions -= (frac @ cell).mean(axis=1, keepdims=True)

    phase = np.exp(2j * np.pi * reference_positions[:, 2] / slice_thickness).mean()
    shift = slice_thickness / 2 - np.angle(phase) / (2 * np.pi) * slice_thickness
    shift = shift % slice_thickness
    positions[..., 2] += shift
    reference_positions[:, 2] += shift

    potential_positions = positions.copy()
    if freeze_z:
        potential_positions[..., 2] = reference_positions[None, :, 2]
    return potential_positions, positions, reference_positions


def potential_with_born_dipoles(
    atoms: Atoms,
    reference_positions: np.ndarray,
    born_charges: np.ndarray,
    epsilon_inf: float | np.ndarray = 1.0,
    smearing: float = 0.5,
    include_dipoles: bool = True,
    **potential_kwargs,
):
    """
    Independent atom model potential of one frame plus Born-charge dipoles.

    Parameters
    ----------
    atoms : ase.Atoms
        One frame of the trajectory (orthorhombic cell, beam along z).
    reference_positions, born_charges, epsilon_inf, smearing
        See ``born_charge_dipole_potential``.
    include_dipoles : bool
        If False, return the independent atom model potential only.
    **potential_kwargs
        Passed to ``abtem.Potential`` (for example sampling, slice_thickness,
        parametrization, projection).

    Returns
    -------
    abtem.PotentialArray
    """
    from abtem.potentials.iam import Potential, PotentialArray

    potential = Potential(atoms, **potential_kwargs)
    built = potential.build(lazy=False)
    array = np.asarray(built.array)

    if include_dipoles:
        dipole = born_charge_dipole_potential(
            atoms.positions,
            reference_positions,
            born_charges,
            atoms.cell.array,
            built.gpts,
            potential.slice_limits,
            epsilon_inf=epsilon_inf,
            smearing=smearing,
        )
        array = array + dipole.astype(array.dtype)

    return PotentialArray(
        array,
        slice_thickness=built.slice_thickness,
        sampling=built.sampling,
    )


def harmonic_trajectory(
    phonon,
    repetitions: tuple[int, int, int],
    times: np.ndarray,
    temperature: float,
    seed: Optional[int] = None,
    min_frequency: float = 0.05,
) -> tuple[Atoms, np.ndarray]:
    """
    Classical thermal trajectory of a harmonic crystal from phonopy modes.

    Every mode commensurate with the supercell gets an independent random
    phase and the classical equipartition amplitude for ``temperature``.
    Displacements at each time are computed exactly, so there is no time
    integration error.

    Parameters
    ----------
    phonon : phonopy.Phonopy
        Phonopy object with force constants (and ``nac_params`` if long-range
        dipole-dipole corrections should be included).
    repetitions : tuple of int
        Supercell size in units of the phonopy primitive cell.
    times : np.ndarray
        Times [fs].
    temperature : float
        Temperature [K].
    seed : int, optional
        Random seed for the mode phases.
    min_frequency : float
        Modes below this frequency [THz] (acoustic modes at Gamma and any
        unstable modes) are not excited.

    Returns
    -------
    atoms : ase.Atoms
        Undisplaced supercell. Atom order is (cell index, basis atom).
    positions : np.ndarray
        Positions [Angstrom], shape (n_times, n_atoms, 3).
    """
    rng = np.random.default_rng(seed)
    prim = phonon.primitive
    lattice = np.asarray(prim.cell)
    basis = np.asarray(prim.scaled_positions)
    masses = np.asarray(prim.masses)
    n_basis = len(basis)
    n1, n2, n3 = repetitions
    n_cells = n1 * n2 * n3

    # commensurate q-points, fractional coordinates of the primitive reciprocal lattice
    h, k, l = np.meshgrid(
        np.arange(n1) / n1, np.arange(n2) / n2, np.arange(n3) / n3, indexing="ij"
    )
    qpoints = np.stack([h.ravel(), k.ravel(), l.ravel()], axis=1)
    phonon.run_qpoints(qpoints, with_eigenvectors=True)
    qdict = phonon.get_qpoints_dict()
    freqs = np.asarray(qdict["frequencies"])  # THz, (nq, 3n)
    eigvecs = np.asarray(qdict["eigenvectors"])  # (nq, 3n, 3n), columns are modes

    omega = 2 * np.pi * freqs  # rad / ps
    active = freqs > min_frequency
    amplitude = np.zeros_like(omega)
    amplitude[active] = np.sqrt(
        2 * KB_EV * temperature * EV_TO_AMU_A2_PS2 / omega[active] ** 2
    )
    phases = np.exp(2j * np.pi * rng.random(omega.shape))

    # basis phase factor exp(i q . tau_j) for phonopy's dynamical matrix convention
    basis_phase = np.exp(2j * np.pi * qpoints @ basis.T)  # (nq, n_basis)
    ev = eigvecs.reshape(len(qpoints), n_basis, 3, 3 * n_basis)
    inv_sqrt_m = 1 / np.sqrt(n_cells * masses)

    cell_index = np.stack(
        np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    frac = (cell_index[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    frac = frac / np.array([n1, n2, n3])
    super_cell = lattice * np.array([n1, n2, n3])[:, None]
    atoms = Atoms(
        numbers=np.tile(prim.numbers, n_cells),
        scaled_positions=frac,
        cell=super_cell,
        pbc=True,
    )
    r0 = atoms.positions

    positions = np.zeros((len(times), len(atoms), 3))
    for i, t in enumerate(times):
        c = amplitude * phases * np.exp(-1j * omega * t * 1e-3)  # (nq, 3n)
        uq = np.einsum("qjam,qm->qja", ev, c) * basis_phase[:, :, None]
        uq = uq.reshape(n1, n2, n3, n_basis, 3)
        # sum_q uq exp(2 pi i q . R) with R integer cell indices
        u = np.fft.ifftn(uq, axes=(0, 1, 2)) * n_cells
        u = u.real.reshape(-1, n_basis, 3) * inv_sqrt_m[None, :, None]
        positions[i] = r0 + u.reshape(-1, 3)
    return atoms, positions
