"""Unit tests for temgym_core.axial_map (instrument-agnostic jax.jet ray maps & splatting)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from temgym_core.axial_map import (
    aperture_pupil_and_specimen_map,
    aperture_source_quadrature,
    deflector_fields_T,
    em_multi_ray_map,
    em_step_budget,
    fast_gaussian_splat,
    jet_basis,
    periodic_grating_transmission_1d,
    section_ray_map,
    tilted_bundle_ray_maps,
)
from temgym_core.components import AxialFieldLens, Plane
from temgym_core.evaluate import gaussian_intensity_image
from temgym_core.run import column_matrix

jax.config.update("jax_enable_x64", True)

SYNTHETIC_E_STEPS = jnp.array(
    [
        [0.032, 0.0015, -2000.0, 10.0],
        [0.038, 0.0015, 2000.0, 10.0],
        [0.150, 0.0080, 98000.0, 10.0],
        [0.250, 0.0080, 98000.0, 10.0],
    ],
    dtype=jnp.float64,
)


def test_section_ray_map_matches_axial_field_lens_first_order():
    """First-order matrix of section_ray_map matches AxialFieldLens on a 2-lens magnetic column."""
    z_start, z_end = 0.90, 1.61
    lens_z = np.array([1.0613, 1.2000])
    lens_hw = np.array([5e-3, 5e-3])
    lens_b0 = np.array([0.42, 0.36])
    cutoff = 20.0

    n_samples = 2 * math.ceil((z_end - z_start) / 50e-6 / 2) + 1
    z_grid = np.linspace(z_start, z_end, n_samples)
    b_total = np.zeros_like(z_grid)
    for zc, a, b0 in zip(lens_z, lens_hw, lens_b0):
        fl = 1.0 / (1.0 + cutoff**2)
        s = z_grid - zc
        bell = (b0 / (1.0 - fl)) * (a * a / (a * a + s * s) - fl)
        b_total += np.where(np.abs(s) < cutoff * a, bell, 0.0)

    afl = AxialFieldLens(z=z_start, field=b_total, spacing=z_grid[1] - z_grid[0])
    m_afl = np.asarray(column_matrix([afl, Plane(z=z_end)], source_z=z_start, voltage=200e3))[:4, :4]

    rmap = section_ray_map(
        z_start,
        z_end,
        jnp.asarray(lens_z),
        jnp.asarray(lens_hw),
        jnp.asarray(lens_b0),
        jnp.zeros(0),
        jnp.zeros((0, 2)),
        order=3,
        steps_per_piece=8,
        voltage=200e3,
        tail_cutoff=cutoff,
    )
    m_jet = np.asarray(rmap.matrix)
    np.testing.assert_allclose(m_jet, m_afl, rtol=2e-5, atol=2e-6)


def test_electrostatic_pupil_and_tilted_bundles_jacfwd_matches_finite_differences():
    """Forward-mode Jacobians of aperture_pupil_and_specimen_map and tilted_bundle_ray_maps match FD."""
    lz0 = jnp.array([0.50, 0.62, 0.74, 0.90, 1.15, 1.28])
    lhw0 = jnp.array([8e-3, 8e-3, 6e-3, 2e-3, 5e-3, 5e-3])
    lb0 = jnp.array([0.30, 0.09, 0.06, 0.0, 0.0, 0.32])
    dz0 = jnp.array([0.34, 0.82, 0.96])
    cmd = jnp.array([[0.25, -0.15], [0.1, 0.2], [0.3, -0.2]])
    # Arbitrary 3-beam diffraction tilt list (not hardcoded to any single crystal)
    kicks_xy = jnp.array([[0.0, 0.0], [8e-3, -3e-3], [-4e-3, 9e-3]], dtype=jnp.float64)

    def forward_vec(theta):
        lz = lz0.at[0].add(2e-3 * theta[0]).at[5].add(2e-3 * theta[4])
        lpeak = lb0.at[1].multiply(1.0 + 0.05 * theta[1])
        rot = jnp.zeros(3, dtype=jnp.float64).at[0].set(jnp.deg2rad(5.0 * theta[2]))
        dbxy = deflector_fields_T(cmd, jnp.full(3, 1e-4, dtype=jnp.float64), rot)
        z_ap = 0.65 + 2e-3 * theta[3]

        lw, _, c_sp, _ = aperture_pupil_and_specimen_map(
            0.0,
            z_ap,
            0.90,
            30e-6,
            lz[:4],
            lhw0[:4],
            lpeak[:4],
            dz0[:2],
            dbxy[:2],
            e_steps=SYNTHETIC_E_STEPS,
            phi0_V=4000.0,
            voltage_V=200e3,
            order_upper=2,
            steps_per_piece=6,
        )
        c_cams = tilted_bundle_ray_maps(
            0.90,
            1.60,
            lz[2:],
            lhw0[2:],
            lpeak[2:],
            dz0[2:],
            dbxy[2:],
            c_sp[0],
            kicks_xy,
            voltage_V=200e3,
            order=2,
            steps_per_piece=6,
        )
        return jnp.concatenate([jnp.array([lw]), c_sp[:5].ravel(), c_cams[:, 0, :2].ravel()])

    theta0 = jnp.array([0.2, -0.3, 0.4, -0.25, 0.15], dtype=jnp.float64)
    j_ad = np.asarray(jax.jacfwd(forward_vec)(theta0))
    eps = 1e-6
    j_fd = np.column_stack(
        [
            (np.asarray(forward_vec(theta0 + eps * e)) - np.asarray(forward_vec(theta0 - eps * e))) / (2.0 * eps)
            for e in np.eye(len(theta0))
        ]
    )
    np.testing.assert_allclose(j_ad, j_fd, rtol=1e-6, atol=1e-8)


def test_step_budget_reproduces_default_mesh_without_wasted_steps():
    """``n_steps=em_step_budget(...)`` drops zero-length pieces and single-steps drifts, result unchanged."""
    lz = jnp.array([0.74, 0.90, 1.15, 1.28])
    lhw = jnp.array([6e-3, 2e-3, 5e-3, 5e-3])
    lpeak = jnp.array([0.06, 0.0, 0.0, 0.32])  # two un-energised lenses
    dz = jnp.array([0.96])
    dbxy = deflector_fields_T(jnp.array([[0.3, -0.2]]), jnp.full(1, 1e-4), jnp.zeros(1))
    y0 = jnp.array([2e-6, -1e-6, 4e-5, -2e-5])
    kicks = jnp.array([[0.0, 0.0], [8e-3, -3e-3]])
    column = (0.90, 1.60, lz, lhw, lpeak, dz, dbxy)

    def run(**kwargs):
        return np.asarray(
            jax.jit(lambda: tilted_bundle_ray_maps(*column, y0, kicks, order=2, steps_per_piece=6, **kwargs))()
        )

    n_default = 6 * (2 * 4 + 7 * 4 + 5 * 1 + 1)  # steps_per_piece x (knots + 1)
    budget = int(em_step_budget(*column, steps_per_piece=6, include_electrostatic=False))
    budget_drift = int(
        em_step_budget(*column, steps_per_piece=6, include_electrostatic=False, drift_unenergised=True)
    )
    assert 0 < budget_drift < budget < n_default

    reference = run()
    scale = np.max(np.abs(reference), axis=(0, 1), keepdims=True)
    for kwargs in (dict(n_steps=budget), dict(n_steps=budget_drift, drift_unenergised=True)):
        assert np.max(np.abs(run(**kwargs) - reference) / scale) < 1e-11

    # Twice the budget keeps every step on the knots and only refines: it agrees with the default mesh
    # to integration accuracy, where a mesh straddling the lens cut-offs is off by ~1e-3.
    assert np.max(np.abs(run(n_steps=2 * budget) - reference) / scale) < 1e-4

    # Derivatives through the mesh: lens 1 sits exactly on z_start, so its clipped knots share the
    # value of the interval start but move with the lens positions.
    def jac(**kwargs):
        def shifted(theta):
            shifted_column = (0.90, 1.60, lz + 2e-3 * theta[0], lhw * (1.0 + 0.1 * theta[1]), lpeak, dz, dbxy)
            return tilted_bundle_ray_maps(*shifted_column, y0, kicks, order=2, steps_per_piece=6, **kwargs)

        return np.asarray(jax.jit(jax.jacfwd(shifted))(jnp.zeros(2)))

    j_reference = jac()
    j_scale = np.max(np.abs(j_reference), axis=(0, 1), keepdims=True)
    for kwargs in (dict(n_steps=budget), dict(n_steps=budget_drift, drift_unenergised=True)):
        assert np.max(np.abs(jac(**kwargs) - j_reference) / j_scale) < 1e-9


def _upper_column_outputs(**kwargs):
    """Source -> aperture -> specimen through a synthetic gun and accelerator, flattened to one vector."""
    lz = jnp.array([0.50, 0.62, 0.74, 0.90])
    lhw = jnp.array([8e-3, 8e-3, 6e-3, 2e-3])
    lpeak = jnp.array([0.30, 0.09, 0.06, 0.0])
    dz = jnp.array([0.34, 0.82])
    dbxy = deflector_fields_T(jnp.array([[0.25, -0.15], [0.1, 0.2]]), jnp.full(2, 1e-4), jnp.zeros(2))

    def outputs(theta):
        lw, m_ap, c_sp, m_sp = aperture_pupil_and_specimen_map(
            0.0,
            0.65 + 2e-3 * theta[1],
            0.90,
            30e-6,
            lz + 2e-3 * theta[0],
            lhw,
            lpeak,
            dz,
            dbxy,
            e_steps=SYNTHETIC_E_STEPS,
            phi0_V=4000.0,
            voltage_V=200e3,
            order_upper=2,
            steps_per_piece=6,
            **kwargs,
        )
        return jnp.concatenate([jnp.array([lw]), m_ap.ravel(), c_sp.ravel(), m_sp.ravel()])

    return outputs, (lz, lhw, lpeak, dz, dbxy)


def test_step_budget_with_electrostatic_section():
    """Step budgets on the gun + accelerator section reproduce the default mesh."""
    outputs, column = _upper_column_outputs()
    budget_kw = dict(e_steps=SYNTHETIC_E_STEPS, steps_per_piece=6)
    n_aperture = int(em_step_budget(0.0, 0.65, *column, **budget_kw))
    n_specimen = int(em_step_budget(0.0, 0.90, *column, **budget_kw))
    n_knots = 2 * 4 + 7 * 4 + 5 * 2 + 5 * 4
    assert 0 < n_aperture < n_specimen < 6 * (n_knots + 1)

    theta0 = jnp.zeros(2)
    reference = np.asarray(jax.jit(outputs)(theta0))
    budgeted, _ = _upper_column_outputs(n_steps_aperture=n_aperture, n_steps_specimen=n_specimen)
    np.testing.assert_allclose(np.asarray(jax.jit(budgeted)(theta0)), reference, rtol=1e-9, atol=1e-18)


def test_minimum_jet_directions_recover_the_same_map():
    """``n_dirs`` at the exactly determined minimum gives the map of the oversampled default."""
    lz = jnp.array([0.74, 1.15, 1.28])
    lhw = jnp.array([6e-3, 5e-3, 5e-3])
    lpeak = jnp.array([0.06, 0.12, 0.32])
    dz = jnp.array([0.96])
    dbxy = deflector_fields_T(jnp.array([[0.3, -0.2]]), jnp.full(1, 1e-4), jnp.zeros(1))
    y0 = jnp.array([2e-6, -1e-6, 4e-5, -2e-5])
    kicks = jnp.array([[0.0, 0.0], [8e-3, -3e-3]])

    def maps(**kwargs):
        return np.asarray(
            tilted_bundle_ray_maps(0.70, 1.60, lz, lhw, lpeak, dz, dbxy, y0, kicks, order=3, steps_per_piece=4, **kwargs)
        )

    reference, minimal = maps(), maps(n_dirs=20)
    degree = np.asarray(jet_basis(3)[3]).sum(axis=1)
    for d in range(4):  # coefficients of one degree share a scale; compare against the largest of them
        scale = np.max(np.abs(reference[:, degree == d]))
        np.testing.assert_allclose(minimal[:, degree == d] / scale, reference[:, degree == d] / scale, rtol=0, atol=1e-11)
    with pytest.raises(ValueError, match="n_dirs"):
        maps(n_dirs=19)


def test_minimum_jet_directions_for_the_specimen_map():
    """``n_dirs_specimen`` at the minimum leaves the source -> aperture -> specimen outputs unchanged."""
    lz = jnp.array([0.50, 0.62, 0.74, 0.90])
    lhw = jnp.array([8e-3, 8e-3, 6e-3, 2e-3])
    lpeak = jnp.array([0.30, 0.09, 0.06, 0.0])
    dz = jnp.array([0.34, 0.82])
    dbxy = deflector_fields_T(jnp.array([[0.25, -0.15], [0.1, 0.2]]), jnp.full(2, 1e-4), jnp.zeros(2))

    def outputs(**kwargs):
        return aperture_pupil_and_specimen_map(
            0.0, 0.65, 0.90, 30e-6, lz, lhw, lpeak, dz, dbxy, e_steps=SYNTHETIC_E_STEPS, phi0_V=4000.0,
            voltage_V=200e3, order_upper=3, steps_per_piece=6, **kwargs,
        )  # fmt: skip

    reference, minimal = outputs(), outputs(n_dirs_specimen=20)
    for ref, got in zip((reference[0], reference[1], reference[3]), (minimal[0], minimal[1], minimal[3])):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=0, atol=1e-11 * np.max(np.abs(ref)))
    c_ref, c_min = np.asarray(reference[2]), np.asarray(minimal[2])
    degree = np.asarray(jet_basis(3)[3]).sum(axis=1)
    for d in range(4):
        scale = np.max(np.abs(c_ref[degree == d]))
        np.testing.assert_allclose(c_min[degree == d] / scale, c_ref[degree == d] / scale, rtol=0, atol=1e-11)


@pytest.mark.gpu
def test_gpu_struct_of_arrays_step_matches_array_of_structs(monkeypatch):
    """On a GPU ``em_multi_ray_map`` carries the ray state as separate arrays; same numbers either way."""
    if jax.default_backend() == "cpu":
        pytest.skip("requires a GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])

    def values_and_jacobian():
        outputs, _ = _upper_column_outputs()
        return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))

    v_soa, j_soa = values_and_jacobian()
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")  # selects the array-of-structs carry
    v_aos, j_aos = values_and_jacobian()
    np.testing.assert_allclose(v_soa, v_aos, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(j_soa, j_aos, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_aos)))


@pytest.mark.gpu
def test_gpu_one_kernel_integration_matches_the_loop(monkeypatch):
    """Where the Pallas GPU backend works, values come from one hand-written kernel; same numbers as the loop."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])

    def values_and_jacobian():
        outputs, _ = _upper_column_outputs()
        return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))

    v_kernel, j_kernel = values_and_jacobian()
    monkeypatch.setattr(axial_map, "gpu_kernel_available", lambda: False)  # selects the loop
    v_loop, j_loop = values_and_jacobian()
    np.testing.assert_allclose(v_kernel, v_loop, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(j_kernel, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))


def test_carleman_matrices_compose_polynomial_maps():
    """The product of two truncated Carleman matrices is the matrix of the composed map."""
    from temgym_core.axial_map import _carleman_matrix, _carleman_tables

    order = 3
    exps_tuple = jet_basis(order=order)[2]
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    rng = np.random.default_rng(3)
    f_coeffs, g_coeffs = (jnp.asarray(rng.normal(size=(mono.shape[0], 4))) for _ in range(2))

    def evaluate(coeffs, u):
        # Products rather than powers: the derivative of ``u ** 0`` at zero is not a number.
        terms = [math.prod([u[i] for i in range(4) for _ in range(int(e[i]))]) for e in mono]
        return jnp.stack(terms) @ coeffs

    product = _carleman_matrix(g_coeffs, exps_tuple) @ _carleman_matrix(f_coeffs, exps_tuple)
    composed = np.asarray(product)[list(unit), :].T  # (monomials, 4)

    # Reference: Taylor coefficients of g(f(u)) at u = 0 from nested forward-mode derivatives.
    derivs = [lambda u: evaluate(g_coeffs, evaluate(f_coeffs, u))]
    for _ in range(order):
        derivs.append(jax.jacfwd(derivs[-1]))
    tensors = [np.asarray(d(jnp.zeros(4))) for d in derivs]
    for m, e in enumerate(mono):
        variables = [i for i in range(4) for _ in range(int(e[i]))]
        expected = tensors[len(variables)][(slice(None), *variables)] / np.prod([math.factorial(int(k)) for k in e])
        np.testing.assert_allclose(composed[m], expected, rtol=1e-12, atol=1e-12)


def test_compose_steps_is_accepted_everywhere():
    """Without the Pallas GPU backend ``compose_steps`` falls back to the loop: identical numbers."""
    theta0 = jnp.array([0.2, -0.25])
    reference, _ = _upper_column_outputs()
    composed, _ = _upper_column_outputs(compose_steps=True)
    np.testing.assert_allclose(
        np.asarray(jax.jit(composed)(theta0)), np.asarray(jax.jit(reference)(theta0)), rtol=1e-9, atol=1e-18
    )


@pytest.mark.gpu
def test_gpu_composed_step_maps_match_the_loop(monkeypatch):
    """Composing per-step maps (chief-ray kernel + matrix-product tree) gives the map of the step loop."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])

    def values_and_jacobian(**kwargs):
        outputs, _ = _upper_column_outputs(**kwargs)
        return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))

    v_composed, j_composed = values_and_jacobian(compose_steps=True)
    monkeypatch.setattr(axial_map, "gpu_kernel_available", lambda: False)  # selects the loop
    v_loop, j_loop = values_and_jacobian()
    np.testing.assert_allclose(v_composed, v_loop, rtol=1e-9, atol=1e-11 * np.max(np.abs(v_loop)))
    np.testing.assert_allclose(j_composed, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))


def _values_and_jacobian(theta0, **kwargs):
    outputs, _ = _upper_column_outputs(**kwargs)
    return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))


def test_chunked_tangents_match_the_step_loop():
    """``tangent_chunks`` gives the derivatives of the default; too few active tangents give NaN."""
    theta0 = jnp.array([0.2, -0.25])
    v_loop, j_loop = _values_and_jacobian(theta0)
    v_chunked, j_chunked = _values_and_jacobian(theta0, tangent_chunks=(5, 2))
    np.testing.assert_allclose(v_chunked, v_loop, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(j_chunked, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))

    # A single tangent (jvp, not jacfwd) takes the same rule.
    outputs, _ = _upper_column_outputs(tangent_chunks=(5, 2))
    direction = jnp.array([0.6, -0.8])
    tangent = np.asarray(jax.jit(lambda t: jax.jvp(outputs, (t,), (direction,))[1])(theta0))
    expected = j_loop @ np.asarray(direction)
    np.testing.assert_allclose(tangent, expected, rtol=1e-7, atol=1e-9 * np.max(np.abs(expected)))

    # Both parameters act on the source -> aperture steps; with room for one the result is NaN, not wrong.
    _, j_overflow = _values_and_jacobian(theta0, tangent_chunks=(1, 1))
    assert np.isnan(j_overflow).any()
    with pytest.raises(ValueError, match="tangent_chunks"):
        _upper_column_outputs(tangent_chunks=(4, 0))[0](theta0)


def _chief_column_outputs(theta, order=3, **kwargs):
    """Order-3 map through the synthetic gun column; ``theta``: lens 2's peak field (acts on the chunks it
    reaches) and the chief's starting slope (reaches every chunk through its start), flattened."""
    lz = jnp.array([0.50, 0.62, 0.74, 0.90])
    lhw = jnp.array([8e-3, 8e-3, 6e-3, 2e-3])
    lpeak = jnp.array([0.30, 0.09, 0.06, 0.0]).at[2].multiply(1.0 + 0.1 * theta[0])
    dz = jnp.array([0.34, 0.82])
    dbxy = deflector_fields_T(jnp.array([[0.25, -0.15], [0.1, 0.2]]), jnp.full(2, 1e-4), jnp.zeros(2))
    y0 = jnp.array([[1e-7, -2e-7, 1e-4 * (1.0 + theta[1]), 3e-5]])
    return em_multi_ray_map(
        0.0, 0.90, lz, lhw, lpeak, dz, dbxy, y0, e_steps=SYNTHETIC_E_STEPS, phi0_V=4000.0, voltage_V=200e3,
        object_half_width=30e-9, half_angle=2e-3, order=order, steps_per_piece=6, include_electrostatic=True, **kwargs,
    ).ravel()


def _mag_column_outputs(theta, order=3, **kwargs):
    """:func:`_chief_column_outputs` without the electrostatic part: uniform potential, the magnetic-only rate."""
    lz = jnp.array([0.50, 0.62, 0.74, 0.90])
    lhw = jnp.array([8e-3, 8e-3, 6e-3, 2e-3])
    lpeak = jnp.array([0.30, 0.09, 0.06, 0.0]).at[2].multiply(1.0 + 0.1 * theta[0])
    dz = jnp.array([0.34, 0.82])
    dbxy = deflector_fields_T(jnp.array([[0.25, -0.15], [0.1, 0.2]]), jnp.full(2, 1e-4), jnp.zeros(2))
    y0 = jnp.array([[1e-7, -2e-7, 1e-4 * (1.0 + theta[1]), 3e-5]])
    return em_multi_ray_map(
        0.0, 0.90, lz, lhw, lpeak, dz, dbxy, y0, e_steps=SYNTHETIC_E_STEPS, phi0_V=4000.0, voltage_V=200e3,
        object_half_width=30e-9, half_angle=2e-3, order=order, steps_per_piece=6, include_electrostatic=False, **kwargs,
    ).ravel()


def _chief_order_up_check(mode, rtol):
    theta0 = jnp.array([0.2, -0.25])
    jac = lambda **kw: np.asarray(jax.jit(jax.jacfwd(lambda t: _chief_column_outputs(t, **kw)))(theta0))
    j_loop = jac()
    # uniform reservations, and ragged ones whose zero-reservation chunks integrate no tangents at all
    # (lens 2 acts on three of the eight chunks)
    for tc in ((8, 2), (8, (1, 1, 1, 0, 0, 0, 0, 0))):
        j_four = jac(tangent_chunks=tc)
        j_up = jac(tangent_chunks=tc, chief_order_up=mode)
        assert np.isfinite(j_up).all()
        scale = np.max(np.abs(j_loop))
        np.testing.assert_allclose(j_up, j_four, rtol=0, atol=rtol * scale)
        np.testing.assert_allclose(j_up, j_loop, rtol=0, atol=10 * rtol * scale)
    values = lambda **kw: np.asarray(jax.jit(lambda t: _chief_column_outputs(t, **kw))(theta0))
    np.testing.assert_array_equal(values(tangent_chunks=(8, 2), chief_order_up=mode), values(tangent_chunks=(8, 2)))


def test_chief_order_up_gives_the_derivatives_of_four_chief_tangents():
    """``chief_order_up``: each chunk's map and its sensitivity to the chunk's starting chief ray from the
    chunk's map one order higher, instead of four chief tangents per chunk: the same values, and the same
    derivatives up to rounding (uniform and ragged reservations); other values are refused."""
    _chief_order_up_check("kernel", 1e-13)
    with pytest.raises(ValueError, match="chief_order_up"):
        _chief_column_outputs(jnp.zeros(2), tangent_chunks=(8, 2), chief_order_up="tangents")


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["kernel", "stages"])
def test_gpu_chief_order_up_gives_the_derivatives_of_four_chief_tangents(mode):
    """As above with the GPU kernels: the order-up chunk maps by the one-kernel integrator or the stage
    kernels."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    _chief_order_up_check(mode, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 3])
def test_gpu_flat_tangent_layout_matches_the_levels(order):
    """``tangent_layout="flat"``: every (chunk, carried tangent) pair in one batch gives the derivatives of the
    per-reservation copies (``"levels"``) up to rounding, the same values, and NaN on an overflowing
    reservation; other layouts are refused. Order 1 runs the one-kernel integrator, order 3 the stage kernels."""
    import temgym_core.axial_map as axial_map

    with pytest.raises(ValueError, match="tangent_layout"):
        _chief_column_outputs(jnp.zeros(2), tangent_chunks=(8, 2), tangent_layout="pairs")
    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    jac = lambda **kw: np.asarray(jax.jit(jax.jacfwd(lambda t: _chief_column_outputs(t, order, chief_order_up="kernel", **kw)))(theta0))
    j_loop = np.asarray(jax.jit(jax.jacfwd(lambda t: _chief_column_outputs(t, order)))(theta0))
    scale = np.max(np.abs(j_loop))
    # two distinct reservations (two copies of the chunk loop as levels, four pairs flat), one wasted slot
    tc = (8, (2, 1, 1, 0, 0, 0, 0, 0))
    j_levels, j_flat = jac(tangent_chunks=tc), jac(tangent_chunks=tc, tangent_layout="flat")
    assert np.isfinite(j_flat).all()
    np.testing.assert_allclose(j_flat, j_levels, rtol=0, atol=1e-14 * scale)
    np.testing.assert_allclose(j_flat, j_loop, rtol=0, atol=1e-11 * scale)
    values = lambda **kw: np.asarray(jax.jit(lambda t: _chief_column_outputs(t, order, chief_order_up="kernel", **kw))(theta0))
    np.testing.assert_array_equal(values(tangent_chunks=tc, tangent_layout="flat"), values(tangent_chunks=tc))
    # lens 2 acts on three chunks: room in one only overflows
    assert np.isnan(jac(tangent_chunks=(8, (1, 0, 0, 0, 0, 0, 0, 0)), tangent_layout="flat")).any()


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [_chief_column_outputs, _mag_column_outputs])
def test_gpu_value_chunks_match_one_scan(fn):
    """``value_chunks``: the map from chief rays, chunk maps and their composition equals the one-scan map up to
    rounding (here within 4e-13 of the largest entry, as the chunked Jacobian's own values: 4e-13), for chunk
    counts that do and do not divide the steps; its derivative is the one-scan map's (bitwise), and with
    ``tangent_chunks`` the option changes nothing."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    assert axial_map._VALUE_CHUNKS is None
    theta0 = jnp.array([0.2, -0.25])
    values = lambda **kw: np.asarray(jax.jit(lambda t: fn(t, **kw))(theta0))
    v_one = values()
    scale = np.max(np.abs(v_one))
    for n in (1, 7, 8):
        np.testing.assert_allclose(values(value_chunks=n), v_one, rtol=0, atol=1e-12 * scale)
    jac = lambda **kw: np.asarray(jax.jit(jax.jacfwd(lambda t: fn(t, **kw)))(theta0))
    np.testing.assert_array_equal(jac(value_chunks=8), jac())
    tc = (8, 2)
    np.testing.assert_array_equal(jac(tangent_chunks=tc, value_chunks=8), jac(tangent_chunks=tc))


def test_activity_only_reports_the_probe_counts():
    """``tangent_chunks=(n, m, on_activity, True)``: the per-chunk counts of a full call, and zeros (nothing
    integrated) for the values and derivatives."""
    theta0 = jnp.array([0.2, -0.25])
    seen = {False: [], True: []}
    out = {}
    for dry in (False, True):
        rec = lambda n, counts, dry=dry: seen[dry].append((int(n), np.asarray(counts).copy()))
        outputs, _ = _upper_column_outputs(tangent_chunks=(5, 2, rec, True) if dry else (5, 2, rec))
        out[dry] = np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))
        jax.effects_barrier()
    counts = {dry: sorted((n, c.tolist()) for n, c in seen[dry]) for dry in seen}
    assert counts[True] and counts[True] == counts[False]
    assert np.all(out[True] == 0.0) and np.any(out[False] != 0.0)
    with pytest.raises(ValueError, match="tangent_chunks"):
        _upper_column_outputs(tangent_chunks=(5, 2, None, True))[0](theta0)


def test_fast_path_blocks_run_plain_until_the_first_block_off_the_axis():
    """``_steps_with_fast_path``: plain blocks while each ends near the axis, the first one that does not is
    redone with the saturations, and so is every step after it; the last, partial block runs plain too."""
    from temgym_core import axial_map

    limit = 40.0  # "near" = x <= margin * limit; x grows by one per step

    def step(i, carry, plain):
        x, n_plain, n_full = carry
        return x + 1.0, n_plain + int(plain), n_full + int(not plain)

    def run(n_steps, x0=0.0):
        near = lambda c, m: c[0] <= m * limit
        carry0 = (jnp.float64(x0), jnp.int32(0), jnp.int32(0))
        return [int(v) for v in jax.jit(lambda c: axial_map._steps_with_fast_path(n_steps, c, step, near))(carry0)]

    assert axial_map._FAST_SATURATION_BLOCK == 8
    assert run(30) == [30, 16, 14]  # blocks end at 8, 16, then 24 > 20: steps 16..29 with saturations
    assert run(20) == [20, 20, 0]  # three blocks, the last one of 4 steps, all ending at <= 20
    assert run(12, x0=25.0) == [37, 0, 12]  # starts off the axis


@pytest.mark.gpu
@pytest.mark.parametrize("compose_steps", [False, True])
def test_gpu_saturation_fast_paths_change_nothing_beyond_rounding(monkeypatch, compose_steps):
    """Near the axis the saturation factors are exactly 1: the kernels that skip them give the same values
    and the same derivatives, up to the saturations' own Taylor terms (about 1e-16 relative)."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    kw = dict(tangent_chunks=(5, 2), compose_steps=compose_steps)
    v_fast, j_fast = _values_and_jacobian(theta0, **kw)
    monkeypatch.setattr(axial_map, "_FAST_SATURATION", False)
    monkeypatch.setattr(axial_map, "_FAST_SATURATION_JETS", False)
    jax.clear_caches()  # the flags are read while tracing
    v_full, j_full = _values_and_jacobian(theta0, **kw)
    jax.clear_caches()
    np.testing.assert_allclose(v_fast, v_full, rtol=0, atol=1e-14 * np.max(np.abs(v_full)))
    np.testing.assert_allclose(j_fast, j_full, rtol=0, atol=1e-14 * np.max(np.abs(j_full)))


def test_fma_contraction_fuses_each_single_use_multiply_into_its_add(monkeypatch):
    """``_fma_contracted`` fuses a multiply into the add or subtract that is its only use (either operand
    position, inside jit and cond bodies too) and leaves multiplies with other uses alone."""
    from fractions import Fraction

    from temgym_core import axial_map

    try:
        jax.devices("cpu")
    except RuntimeError:
        pytest.skip("the exact stand-in for the fused multiply-add is a host callback (needs a CPU device)")
    calls = []

    def exact(a, b, c):
        a, b, c = (np.asarray(v, np.float64) for v in (a, b, c))
        return np.asarray([float(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))) for x, y, z in zip(a.ravel(), b.ravel(), c.ravel())]).reshape(a.shape)

    def exact_fma(a, b, c):  # stand-in for the PTX instruction (a * b + c rounded once), traceable
        calls.append(1)
        shape = jnp.broadcast_shapes(jnp.shape(a), jnp.shape(b), jnp.shape(c))
        args = [jnp.broadcast_to(jnp.asarray(v, jnp.float64), shape) for v in (a, b, c)]
        return jax.pure_callback(exact, jax.ShapeDtypeStruct(shape, jnp.float64), *args)

    def fn(x, y, z):
        shared = x * y  # two uses: stays a multiply
        w = jax.jit(lambda a, b: a * b + 1.0)(x, z)  # fused inside the jit body
        v = jax.lax.cond(True, lambda a: 2.0 - a * y, lambda a: a, z)  # c - a * b, inside a cond branch
        return x * z - shared + shared * shared + w + v  # a * b - c and the shared square's add: two more

    monkeypatch.setattr(axial_map, "_FMA_KERNELS", True)
    monkeypatch.setattr(axial_map, "_fma", exact_fma)
    rng = np.random.default_rng(0)
    x, y, z = (jnp.asarray(rng.normal(size=5)) for _ in range(3))
    got = axial_map._fma_contracted(fn)(x, y, z)
    assert len(calls) == 4  # x*z - ..., shared*shared + ..., the jit body, the cond branch
    np.testing.assert_allclose(np.asarray(got), np.asarray(fn(x, y, z)), rtol=1e-14, atol=1e-14)

    # A jvp sums its product terms with add_any (tangent of x * y: dx * y + x * dy): fused as well, or not.
    def tangent(x, y, dx, dy):
        return jax.jvp(lambda a, b: a * b, (x, y), (dx, dy))[1]

    for add_any, fused in ((True, 1), (False, 0)):
        monkeypatch.setattr(axial_map, "_FMA_ADD_ANY", add_any)
        calls.clear()
        got = axial_map._fma_contracted(tangent)(x, y, z, x)
        assert len(calls) == fused
        np.testing.assert_allclose(np.asarray(got), np.asarray(z * y + x * x), rtol=1e-14, atol=1e-14)


@pytest.mark.gpu
def test_gpu_fma_rounds_once():
    """The inline-PTX fused multiply-add equals ``a * b + c`` rounded once to double precision."""
    from fractions import Fraction

    from jax.experimental import pallas as pl

    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    rng = np.random.default_rng(1)
    n = 256
    a, b = rng.normal(size=n) * 1e3, rng.normal(size=n) * 1e-3
    c = -a * b * (1.0 + 1e-9 * rng.normal(size=n))  # heavy cancellation: two roundings differ from one

    def kernel(a_ref, b_ref, c_ref, o_ref):
        o_ref[...] = axial_map._fma(a_ref[...], b_ref[...], c_ref[...])

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n,), jnp.float64),
        grid=(1,),
        compiler_params=axial_map._plgpu.CompilerParams(num_warps=1, num_stages=1),  # Triton, as the library
    )(*(jnp.asarray(v) for v in (a, b, c)))
    expected = [float(Fraction(x) * Fraction(y) + Fraction(z)) for x, y, z in zip(a, b, c)]
    np.testing.assert_array_equal(np.asarray(out), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("compose_steps", [False, True])
def test_gpu_fused_multiply_adds_change_nothing_beyond_rounding(monkeypatch, compose_steps):
    """The kernels' fused multiply-adds (one rounding instead of two per fused pair) move values and
    derivatives by rounding only: on this column by up to ~1e-12 of the largest entry, as much as the
    kernels and the step loop already differ, far below a wrong fusion's effect."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    kw = dict(tangent_chunks=(5, 2), compose_steps=compose_steps)
    out = {}
    for fma in (False, True):
        monkeypatch.setattr(axial_map, "_FMA_KERNELS", fma)
        jax.clear_caches()  # the switch is read while tracing
        out[fma] = _values_and_jacobian(theta0, **kw)
    jax.clear_caches()
    (v_sep, j_sep), (v_fma, j_fma) = out[False], out[True]
    np.testing.assert_allclose(v_fma, v_sep, rtol=0, atol=1e-11 * np.max(np.abs(v_sep)))
    np.testing.assert_allclose(j_fma, j_sep, rtol=0, atol=1e-11 * np.max(np.abs(j_sep)))


def test_contracted_coefficient_jvp_matches_autodiff():
    """The field coefficients with the contracted forward rule of their sums over the lenses: the same values, and
    autodiff's tangents to rounding (vmapped jvp over tangents and over z, deflectors and potential steps along, an
    inactive lens), and the same under jacfwd."""
    import temgym_core.axial_map as axial_map

    rng = np.random.default_rng(5)
    params = (
        jnp.asarray([0.02, 0.09, 0.15, 0.24]),  # lens z
        jnp.asarray(rng.uniform(0.005, 0.02, 4)),  # lens half-widths
        jnp.asarray(rng.normal(size=4)),  # lens peaks
        jnp.asarray([0.05, 0.18]),  # deflector z
        jnp.asarray(rng.normal(size=(2, 2)) * 1e-3),  # deflector fields
        jnp.asarray([[0.04, 0.004, 1.0e3, 6.0], [0.12, 0.01, -2.0e3, 6.0], [0.2, 0.002, 5.0e2, 6.0]]),  # z, d, dU, k
    )
    active = jnp.asarray([True, True, False, True])
    zs = jnp.asarray([0.0, 0.041, 0.052, 0.1, 0.118, 0.181, 0.2005, 0.3])

    def coeffs(z, lens_z, hw, peak, defl_z, defl_b, e_steps, contract_lens):
        parts = axial_map._axial_em_coeff_parts(z, lens_z, hw, peak, active, defl_z, defl_b, e_steps=e_steps, phi0_V=100.0, contract_lens=contract_lens)
        return jnp.stack(parts)

    def run(contracted):
        f = jax.vmap(lambda z, *p: coeffs(z, *p, contracted), in_axes=(0,) + (None,) * len(params))
        tans = [tuple(jnp.asarray(rng.normal(size=p.shape)) * jnp.abs(p).mean() for p in params) for _ in range(5)]
        dz = jnp.asarray(rng.normal(size=(5, zs.size))) * 0.01
        stacked = tuple(jnp.stack([t[j] for t in tans]) for j in range(len(params)))
        val, tan = jax.vmap(lambda dz_, *t: jax.jvp(f, (zs, *params), (dz_, *t)), out_axes=(None, 0))(dz, *stacked)
        jac = jax.jacfwd(lambda p: f(zs, *params[:2], p, *params[3:]))(params[2])  # lens peaks only: symbolic zeros
        jac_defl = jax.jacfwd(lambda b: f(zs, *params[:4], b, params[5]))(params[4])  # no lens parameter moves
        return val, tan, jac, jac_defl

    rng_state = rng.bit_generator.state
    val_c, tan_c, jac_c, jd_c = run(True)
    rng.bit_generator.state = rng_state
    val_a, tan_a, jac_a, jd_a = run(False)
    np.testing.assert_array_equal(np.asarray(val_c), np.asarray(val_a))
    np.testing.assert_array_equal(np.asarray(jd_c), np.asarray(jd_a))
    for got, ref, k_axis in ((tan_c, tan_a, -1), (jac_c, jac_a, 1)):  # per coefficient, against its largest tangent
        got, ref = np.moveaxis(np.asarray(got), k_axis, 0), np.moveaxis(np.asarray(ref), k_axis, 0)
        for k in range(ref.shape[0]):
            np.testing.assert_allclose(got[k], ref[k], rtol=0, atol=1e-13 * np.max(np.abs(ref[k])), err_msg=f"coefficient {k}")
    assert np.all(np.max(np.abs(np.asarray(tan_a)), axis=(0, 1)) > 0.0)


def test_contract_lens_option_gives_the_same_map_and_jacobian():
    """``contract_lens`` through tilted_bundle_ray_maps: the same map, and its Jacobian with respect to the lens
    peaks, half-widths and positions to rounding."""
    lz = jnp.array([0.74, 1.15, 1.28])
    lhw = jnp.array([6e-3, 5e-3, 5e-3])
    lpeak = jnp.array([0.06, 0.12, 0.32])
    dz = jnp.array([0.96])
    dbxy = deflector_fields_T(jnp.array([[0.3, -0.2]]), jnp.full(1, 1e-4), jnp.zeros(1))
    y0 = jnp.array([2e-6, -1e-6, 4e-5, -2e-5])
    kicks = jnp.array([[0.0, 0.0], [8e-3, -3e-3]])

    def maps(theta, contract_lens):
        lens = (lz + 1e-3 * theta[:3], lhw * (1.0 + 0.1 * theta[3:6]), lpeak * (1.0 + 0.1 * theta[6:]))
        return tilted_bundle_ray_maps(0.70, 1.60, *lens, dz, dbxy, y0, kicks, order=1, steps_per_piece=3, contract_lens=contract_lens)

    theta = jnp.zeros(9)
    values = [np.asarray(jax.jit(maps, static_argnums=1)(theta, c)) for c in (False, True)]
    np.testing.assert_array_equal(values[1], values[0])
    jac = [np.asarray(jax.jit(jax.jacfwd(maps), static_argnums=1)(theta, c)) for c in (False, True)]
    scale = np.max(np.abs(jac[0]), axis=(0, 1), keepdims=True)  # per parameter
    assert np.all(scale > 0.0)
    np.testing.assert_allclose(jac[1] / scale, jac[0] / scale, rtol=0, atol=1e-12)


def test_rsqrt_taylor_rule_matches_the_series_of_one_over_sqrt():
    """The cheap Taylor rule for ``rsqrt`` gives JAX's coefficients of ``1 / sqrt`` up to rounding."""
    from jax.experimental.jet import jet

    import temgym_core.axial_map as axial_map

    x0 = jnp.array([2.3, 0.7, 1.0e5])
    series = [jnp.array([0.3, -1.2, 40.0]), jnp.array([0.05, 0.4, -3.0]), jnp.array([-0.2, 0.1, 7.0])]
    ref = jet(lambda x: 1.0 / jnp.sqrt(x), (x0,), (series,), factorial_scaled=False)
    with axial_map._cheap_jet_rules():
        got = jet(jax.lax.rsqrt, (x0,), (series,), factorial_scaled=False)
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-15)
    for g, r in zip(got[1], ref[1]):
        np.testing.assert_allclose(g, r, rtol=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("compose_steps", [False, True])
def test_gpu_rsqrt_rates_change_nothing_beyond_rounding(monkeypatch, compose_steps):
    """``rsqrt`` for ``1 / sqrt`` in the slope rates (not correctly rounded) moves values and derivatives by
    rounding only, as the fused multiply-adds do."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    kw = dict(tangent_chunks=(5, 2), compose_steps=compose_steps)
    out = {}
    for rsqrt in (False, True):
        monkeypatch.setattr(axial_map, "_RSQRT_RATES", rsqrt)
        jax.clear_caches()  # the switch is read while tracing
        out[rsqrt] = _values_and_jacobian(theta0, **kw)
    jax.clear_caches()
    (v_div, j_div), (v_rsq, j_rsq) = out[False], out[True]
    np.testing.assert_allclose(v_rsq, v_div, rtol=0, atol=1e-11 * np.max(np.abs(v_div)))
    np.testing.assert_allclose(j_rsq, j_div, rtol=0, atol=1e-11 * np.max(np.abs(j_div)))


@pytest.mark.gpu
def test_gpu_chief_kernel_fast_path_blocks_are_exact(monkeypatch):
    """The chief-ray kernel's unsaturated blocks give exactly the numbers of the full steps: rays that stay
    near the axis, rays that leave the bounds within a block (the block is redone), and a last partial block."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    rng = np.random.default_rng(3)
    n_steps, n_rays = 45, 40  # 45 = 5 blocks of 8 + 5; 40 rays = two programs, the second partly padding
    h = jnp.full((n_steps,), 2.5e-3)
    sc = np.zeros((n_steps, 6, 11))
    sc[..., 0], sc[..., 1], sc[..., 5], sc[..., 6], sc[..., 8] = 0.02, -3.0, 1.0e-5, 2.0e5, 1.0e3
    sc = jnp.asarray(sc)
    rate = axial_map._slope_rate_em_soa
    y0 = np.column_stack([rng.normal(size=(n_rays, 2)) * 2e-5, rng.normal(size=(n_rays, 2)) * 2e-3])
    for edge in (False, True):
        # without edge rays the first blocks run unsaturated and are kept, later ones (rays drifting out) take
        # the full steps; a ray inside a quarter of the bounds at the start that leaves them within the first
        # block makes its program redo that block (checked on the CPU with the step functions)
        if edge:
            y0[[0, 35]] = [1.2e-4, 0.0, 9.0e-3, 0.0]
        out = {}
        for fast in (False, True):
            monkeypatch.setattr(axial_map, "_FAST_SATURATION", fast)
            jax.clear_caches()  # the switch is read while tracing
            out[fast] = np.asarray(axial_map._chief_trajectory(jnp.asarray(y0), h, sc, rate))
        jax.clear_caches()
        np.testing.assert_array_equal(out[True], out[False])


@pytest.mark.gpu
def test_gpu_step_result_in_the_last_stage_kernel_changes_nothing(monkeypatch):
    """The last stage kernel forming the step's result does the operations of the separate combination,
    in the same order: values and derivatives exactly equal (fused multiply-adds off on both sides)."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    monkeypatch.setattr(axial_map, "_FMA_KERNELS", False)
    monkeypatch.setattr(axial_map, "_STEP_END_PARTIAL", False)  # the original order of operations
    out = {}
    for fused in (False, True):
        monkeypatch.setattr(axial_map, "_STAGE_STEP_END", fused)
        monkeypatch.setattr(axial_map, "_STAGE_STEP_END_MAG", fused)  # whichever rate the test map uses
        jax.clear_caches()  # the switches are read while tracing
        out[fused] = _values_and_jacobian(theta0, tangent_chunks=(5, 2))
    jax.clear_caches()
    np.testing.assert_array_equal(out[True][0], out[False][0])
    np.testing.assert_array_equal(out[True][1], out[False][1])


def _mag_flat_values_and_jacobian(monkeypatch, layout="flat", **switches):
    import temgym_core.axial_map as axial_map

    for name, value in switches.items():
        monkeypatch.setattr(axial_map, name, value)
    jax.clear_caches()  # the switches are read while tracing
    theta0 = jnp.array([0.2, -0.25])
    # lens 2 acts on four of the eight chunks of this column; one wasted slot
    kw = dict(chief_order_up="kernel", tangent_chunks=(8, (2, 1, 1, 1, 0, 0, 0, 0)), tangent_layout=layout)
    fn = lambda t: _mag_column_outputs(t, 3, **kw)
    out = np.asarray(jax.jit(fn)(theta0)), np.asarray(jax.jit(jax.jacfwd(fn))(theta0))
    jax.clear_caches()
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["levels", "flat"])
def test_gpu_partial_step_end_matches_the_separate_combination(monkeypatch, layout):
    """The magnetic rate's fused step end in the partial form (``_STEP_END_PARTIAL``) gives the values and
    derivatives of the separate combination up to rounding, in both tangent layouts."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    sep = _mag_flat_values_and_jacobian(monkeypatch, layout, _STAGE_PAIRS=(), _STAGE_STEP_END_MAG=False, _STEP_END_PARTIAL=False)
    part = _mag_flat_values_and_jacobian(monkeypatch, layout, _STAGE_PAIRS=(), _STAGE_STEP_END_MAG=True, _STEP_END_PARTIAL=True)
    for got, want in zip(part, sep):
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13 * np.max(np.abs(want)))


@pytest.mark.gpu
def test_gpu_packed_slots_change_nothing(monkeypatch):
    """Under ``vmap`` over settings, the flat stage loop with the runs' elements packed side by side
    (``_PACK_SLOTS``; tiles then span two runs) gives the Jacobians of the batched grid up to rounding (a tile's
    choice of the unsaturated rate now covers lanes of two runs)."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    thetas = jnp.array([[0.2, -0.25], [-0.1, 0.3], [0.05, 0.1]])
    # one bundle x 22 directions a run: 10 of a tile's 32 lanes idle without packing (above _PACK_SLOTS_MIN_IDLE)
    kw = dict(chief_order_up="kernel", tangent_chunks=(8, (2, 1, 1, 1, 0, 0, 0, 0)), tangent_layout="flat", n_dirs=22)
    fn = lambda t: _mag_column_outputs(t, 3, **kw)
    out = {}
    for pack in (False, True):
        monkeypatch.setattr(axial_map, "_PACK_SLOTS", pack)
        jax.clear_caches()  # the switch is read while tracing
        out[pack] = np.asarray(jax.jit(jax.vmap(jax.jacfwd(fn)))(thetas))
    jax.clear_caches()
    assert np.isfinite(out[True]).all()
    np.testing.assert_allclose(out[True], out[False], rtol=0, atol=1e-14 * np.max(np.abs(out[False])))


def _switch_changes_only_rounding(monkeypatch, switch, column, **pinned):
    """Values bitwise and Jacobians to 1e-14 of their largest entry, with ``switch`` off and on (read while tracing)."""
    import temgym_core.axial_map as axial_map

    for name, value in pinned.items():
        monkeypatch.setattr(axial_map, name, value)
    f = _chief_column_outputs if column == "chief" else _mag_column_outputs
    theta0 = jnp.array([0.2, -0.25])
    fn = lambda t: f(t, 3, tangent_chunks=(8, (2, 1, 1, 1, 0, 0, 0, 0)))
    out = {}
    for on in (False, True):
        monkeypatch.setattr(axial_map, switch, on)
        jax.clear_caches()
        out[on] = np.asarray(jax.jit(fn)(theta0)), np.asarray(jax.jit(jax.jacfwd(fn))(theta0))
    jax.clear_caches()
    np.testing.assert_array_equal(out[True][0], out[False][0])
    assert np.isfinite(out[True][1]).all()
    np.testing.assert_allclose(out[True][1], out[False][1], rtol=0, atol=1e-14 * np.max(np.abs(out[False][1])))


@pytest.mark.parametrize("column", ["chief", "mag"])
def test_composition_tangents_from_four_rows(monkeypatch, column):
    """``_COMPOSE_ROWS``: the tangents of the composed chunk maps from the four rows the composed map reads
    (prefix and suffix products of the primal) give the Jacobian of the tree's ``jvp`` up to rounding, and the
    same values."""
    _switch_changes_only_rounding(monkeypatch, "_COMPOSE_ROWS", column)


@pytest.mark.parametrize("column", ["chief", "mag"])
def test_rows_times_carleman_tangents_by_derivatives(monkeypatch, column):
    """``_ROWS_TANGENT``: the four rows times each Carleman tangent as truncated products of the rows'
    polynomials' derivatives composed with the map and the map's tangents (on the GPU one Pallas kernel) give the
    Jacobian of the Carleman tangents' contraction up to rounding."""
    _switch_changes_only_rounding(monkeypatch, "_ROWS_TANGENT", column, _COMPOSE_ROWS=True)


@pytest.mark.gpu
@pytest.mark.parametrize("column", ["chief", "mag"])
def test_gpu_rows_tangent_kernel(monkeypatch, column):
    """The same with the GPU kernels (Carleman tangent kernel against the rows-tangent kernel)."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    _switch_changes_only_rounding(monkeypatch, "_ROWS_TANGENT", column, _COMPOSE_ROWS=True)


@pytest.mark.gpu
def test_gpu_stage_pairs_change_nothing(monkeypatch):
    """Two Runge-Kutta stages in one flat kernel (``_STAGE_PAIRS``, magnetic rate) do the single kernels'
    arithmetic: values and derivatives exactly equal."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    single = _mag_flat_values_and_jacobian(monkeypatch, _STAGE_PAIRS=())
    paired = _mag_flat_values_and_jacobian(monkeypatch, _STAGE_PAIRS=(0, 2))
    assert np.isfinite(paired[1]).all()
    np.testing.assert_array_equal(paired[0], single[0])
    np.testing.assert_array_equal(paired[1], single[1])


@pytest.mark.gpu
def test_gpu_step_map_kernel_matches_the_array_jet(monkeypatch):
    """The step maps of the composition from one kernel (a thread per step, bundle and direction) give
    the jet of the steps over arrays up to rounding; the derivative goes through the array form."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    out = {}
    for kernel in (False, True):
        monkeypatch.setattr(axial_map, "_STEP_MAP_KERNEL", kernel)
        jax.clear_caches()  # the switch is read while tracing
        out[kernel] = _values_and_jacobian(theta0, compose_steps=True)
    jax.clear_caches()
    (v_xla, j_xla), (v_kernel, j_kernel) = out[False], out[True]
    np.testing.assert_allclose(v_kernel, v_xla, rtol=0, atol=1e-11 * np.max(np.abs(v_xla)))
    np.testing.assert_allclose(j_kernel, j_xla, rtol=0, atol=1e-11 * np.max(np.abs(j_xla)))


@pytest.mark.gpu
def test_gpu_carleman_kernel_matches_the_gather_form(monkeypatch):
    """The Carleman-matrix kernel (and its tangent kernel) gives the gathered pair products' sums up to the
    order of summation, and the same zero pattern."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    exps_tuple = axial_map.jet_basis(order=3)[2]
    n_m = len(exps_tuple) - 1
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.normal(size=(5, 7, n_m, 4)))
    dx = jnp.asarray(rng.normal(size=(3, 5, 7, n_m, 4)))
    out = {}
    for kernel in (False, True):
        monkeypatch.setattr(axial_map, "_CARLEMAN_KERNEL", kernel)
        f = lambda c: axial_map._carleman_matrix(c, exps_tuple)  # noqa: E731
        val = jax.jit(f)(x)
        tan = jax.jit(jax.vmap(lambda d: jax.jvp(f, (x,), (d,))[1]))(dx)
        out[kernel] = (np.asarray(val), np.asarray(tan))
    for ref, got in zip(out[False], out[True]):
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14 * np.max(np.abs(ref)))
        np.testing.assert_array_equal(got == 0, ref == 0)


@pytest.mark.gpu
@pytest.mark.parametrize("compose_steps", [False, True])
@pytest.mark.parametrize("stage_kernels", [True, False])
def test_gpu_chunked_tangents_match_the_loop(monkeypatch, compose_steps, stage_kernels):
    """With the GPU kernels for the values, ``tangent_chunks`` still gives the derivatives of the loop,
    whether the chunks above order 1 run one kernel per Runge-Kutta stage or the XLA step loop."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    monkeypatch.setattr(axial_map, "_STAGE_KERNELS", stage_kernels)
    theta0 = jnp.array([0.2, -0.25])
    v_chunked, j_chunked = _values_and_jacobian(theta0, tangent_chunks=(5, 2), compose_steps=compose_steps)
    monkeypatch.setattr(axial_map, "gpu_kernel_available", lambda: False)  # selects the loop
    v_loop, j_loop = _values_and_jacobian(theta0)
    np.testing.assert_allclose(v_chunked, v_loop, rtol=1e-9, atol=1e-11 * np.max(np.abs(v_loop)))
    np.testing.assert_allclose(j_chunked, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))


@pytest.mark.parametrize("scale", [0.5, 3.0, 30.0])
def test_normal_edge_probabilities_match_the_interval_form(scale):
    """Each edge evaluated once gives the intervals of normal_interval_probability: bitwise where erf is
    odd bitwise (checked on the GPU), else to rounding."""
    from temgym_core.evaluate import normal_edge_probabilities, normal_interval_probability

    rng = np.random.default_rng(3)
    n, k = 4096, 9
    c = rng.uniform(-scale, scale, n)
    width = np.exp(rng.uniform(np.log(0.05), np.log(5.0), n))
    edges = jnp.asarray((np.floor(3 * c)[:, None] + np.arange(k + 1)[None, :] - 3 * c[:, None]) / width[:, None])
    ref = np.asarray(jax.jit(lambda a: normal_interval_probability(a[:, :-1], a[:, 1:]))(edges))
    got = np.asarray(jax.jit(normal_edge_probabilities)(edges))
    w = jnp.linspace(-40.0, 40.0, 100001)
    if bool(jnp.all(jax.lax.erf(-w) == -jax.lax.erf(w))):
        np.testing.assert_array_equal(got, ref)
    else:
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-300)


def test_fast_gaussian_splat_matches_gaussian_intensity_image():
    """Local stencil splat matches dense gaussian_intensity_image forward and in jax.grad."""
    rng = np.random.default_rng(42)
    centres = jnp.asarray(rng.uniform(-22.0, 22.0, size=(512, 2)))
    weights = jnp.asarray(rng.uniform(0.5, 1.5, size=512))
    weights = weights / jnp.sum(weights)
    variance = 0.30

    im_gemm = gaussian_intensity_image(centres, variance, weights, dose=1e5, shape_yx=(64, 64))
    im_sten = fast_gaussian_splat(centres, variance, weights, dose=1e5, shape_yx=(64, 64), stencil_half=5)
    np.testing.assert_allclose(np.asarray(im_sten), np.asarray(im_gemm), rtol=1e-12, atol=1e-9)

    g_gemm = jax.grad(lambda c: jnp.sum(gaussian_intensity_image(c, variance, weights, shape_yx=(64, 64)) ** 2))(centres)
    g_sten = jax.grad(lambda c: jnp.sum(fast_gaussian_splat(c, variance, weights, shape_yx=(64, 64), stencil_half=5) ** 2))(centres)
    np.testing.assert_allclose(np.asarray(g_sten), np.asarray(g_gemm), rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("n_spots", "shape_yx", "stencil_half", "spread"),
    [(5000, (64, 64), 4, 9.0), (700, (48, 80), 5, 40.0), (17, (32, 32), 3, 4.0)],
)
def test_gpu_splat_tangent_kernel_matches_the_scatter(monkeypatch, n_spots, shape_yx, stencil_half, spread):
    """``tangent_kernel=True`` leaves the image as it is and gives its forward-mode derivatives (vmapped jvp,
    linearize, jacfwd, primals batched as well) of the default rule, spots off the image included; also
    when the tangents go to the kernel in groups (here forced: three per call). The compiled rule has no loop
    and no CUB sort, either of which would keep a ``lax.cond`` around it on the host."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    rng = np.random.default_rng(3)
    primals = (
        jnp.asarray(rng.normal(scale=spread, size=(n_spots, 2))),
        jnp.asarray(0.85),
        jnp.asarray(rng.uniform(0.0, 1.0, size=n_spots)),
        jnp.asarray(3.0e4),
        jnp.asarray(2.0),
    )
    tangents = tuple(jnp.asarray(rng.normal(size=(7, *jnp.shape(p)))) for p in primals)

    def splat(kernel):
        return lambda *a: fast_gaussian_splat(*a, shape_yx=shape_yx, stencil_half=stencil_half, tangent_kernel=kernel)

    def close(actual, expected, tol=1e-13):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tol * float(jnp.max(jnp.abs(expected))))

    # the image by the tile kernel: the scatter's patches summed in another order; the jvp's image the same up to
    # the order of the tiles' atomic adds
    image = splat(True)(*primals)
    close(image, splat(False)(*primals), 1e-12)
    close(image, jax.jvp(splat(True), primals, tuple(t[0] for t in tangents))[0], 1e-14)
    with monkeypatch.context() as m:
        m.setattr(axial_map, "_SPLAT_PRIMAL_KERNEL", False)
        axial_map._splat_with_tangent_kernel.cache_clear()
        close(splat(True)(*primals), splat(False)(*primals))
    axial_map._splat_with_tangent_kernel.cache_clear()
    expected = jax.vmap(lambda *t: jax.jvp(splat(False), primals, t)[1])(*tangents)
    close(jax.vmap(lambda *t: jax.jvp(splat(True), primals, t)[1])(*tangents), expected)
    close(jax.vmap(jax.linearize(splat(True), *primals)[1])(*tangents), expected)
    n_slots = axial_map._splat_geometry(*shape_yx, 2 * stencil_half + 1, n_spots)[-1]
    with monkeypatch.context() as m:
        m.setattr(axial_map, "_SPLAT_INDEX_LIMIT", 3 * n_slots)
        close(jax.vmap(lambda *t: jax.jvp(splat(True), primals, t)[1])(*tangents), expected)
    close(jax.jvp(splat(True), primals, tuple(t[0] for t in tangents))[1], expected[0])
    close(jax.jacfwd(splat(True), argnums=1)(*primals), jax.jacfwd(splat(False), argnums=1)(*primals))
    hlo = jax.jit(lambda *t: jax.jvp(splat(True), primals, t)[1]).lower(*(t[0] for t in tangents)).compile().as_text()
    assert " while(" not in hlo and "cub_sort" not in hlo
    batched = tuple(jnp.stack([p, 1.01 * p]) for p in primals)
    tans = tuple(t[:2] for t in tangents)
    close(jax.vmap(splat(True))(*batched), jax.vmap(splat(False))(*batched), 1e-12)
    close(
        jax.vmap(lambda p, t: jax.jvp(splat(True), p, t)[1])(batched, tans),
        jax.vmap(lambda p, t: jax.jvp(splat(False), p, t)[1])(batched, tans),
    )


def test_quadrature_and_periodic_grating_transmission_conservation():
    """Disk-source quadrature weights sum to 1 and periodic grating transmission conserves open fraction."""
    u_all, s_all, base_w, du = aperture_source_quadrature(31, 2)
    assert u_all.shape == s_all.shape
    assert du > 0.0
    assert abs(float(np.sum(base_w)) - 1.0) < 1e-12

    u = jnp.linspace(0.0, 4.0 * 500e-9, 4000, endpoint=False)
    t_narrow = periodic_grating_transmission_1d(u, 15e-9, 500e-9, 0.65)
    t_wide = periodic_grating_transmission_1d(u, 600e-9, 500e-9, 0.65)
    assert abs(float(jnp.mean(t_narrow)) - 0.65) < 1e-6
    assert abs(float(jnp.mean(t_wide)) - 0.65) < 1e-6
