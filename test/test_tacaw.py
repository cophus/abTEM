import numpy as np

from abtem.inelastic.tacaw import (
    E_OVER_EPSILON0,
    PLANCK_EV_FS,
    born_charge_dipole_potential,
    detailed_balance,
    tacaw_spectrum,
)


def test_tacaw_spectrum_peak_and_normalization():
    dt = 10.0
    t = np.arange(400) * dt
    omega = 0.050 / (PLANCK_EV_FS / (2 * np.pi))  # 50 meV in rad / fs
    amplitude = 0.01
    psi = 1.0 + amplitude * np.exp(-1j * omega * t)

    energies, spectrum = tacaw_spectrum(psi, dt)

    assert abs(energies[np.argmax(spectrum)] - 0.050) < 0.003
    assert np.isclose(spectrum.sum(), amplitude**2, rtol=1e-3)


def test_tacaw_spectrum_time_axis():
    waves = np.random.default_rng(0).normal(size=(64, 3, 5)) + 0j
    e0, s0 = tacaw_spectrum(waves, 5.0, axis=0)
    e1, s1 = tacaw_spectrum(np.moveaxis(waves, 0, 2), 5.0, axis=2)
    assert np.allclose(e0, e1)
    assert np.allclose(s0, np.moveaxis(s1, 2, 0))


def test_detailed_balance_ratio():
    energies = np.array([-0.05, 0.0, 0.05])
    corrected = detailed_balance(energies, np.ones(3), temperature=300.0)
    beta_e = 0.05 / (8.617333262e-5 * 300.0)
    assert np.isclose(corrected[1], 1.0)
    # loss / gain = exp(beta E)
    assert np.isclose(corrected[2] / corrected[0], np.exp(beta_e))


def test_dipole_potential_sign_and_magnitude():
    length, n = 60.0, 600
    reference = np.array([[30.0, 30.0, 1.0]])
    positions = reference + np.array([[1.0, 0.0, 0.0]])
    born = np.eye(3)[None]

    phi = born_charge_dipole_potential(
        positions, reference, born, [length, length, 2.0], (n, n), [(0.0, 2.0)], smearing=0.3
    )[0]

    r = 8.0
    i_plus = int(round((reference[0, 0] + r) / (length / n)))
    i_minus = int(round((reference[0, 0] - r) / (length / n)))
    j = int(round(reference[0, 1] / (length / n)))
    analytic = E_OVER_EPSILON0 / (2 * np.pi) / r  # isolated 2D dipole, p = 1 e A

    assert phi[i_plus, j] > 0
    assert np.isclose(phi[i_plus, j], -phi[i_minus, j], rtol=1e-6)
    # periodic images reduce the value slightly in a 60 A cell
    assert 0.85 < phi[i_plus, j] / analytic < 1.0


def test_dipole_potential_zero_without_displacement():
    reference = np.random.default_rng(1).uniform(0, 10, size=(20, 3))
    born = np.tile(np.eye(3), (20, 1, 1)) * 2.0
    phi = born_charge_dipole_potential(
        reference, reference, born, [10.0, 10.0, 10.0], (64, 64), [(0.0, 5.0), (5.0, 10.0)]
    )
    assert np.allclose(phi, 0.0)
