"""Fast multi-bundle Taylor-jet ray maps and local-stencil detector rendering for axial columns.

While :func:`~temgym_core.ray_map.ray_map` traces one :class:`~temgym_core.series.SeriesRay` per
direction through generic :class:`~temgym_core.components.Component` sequences, an electromagnetic
column made of cut-off Glaser bells, flat-top ``tanh`` dipole deflectors, and ``tanh``
electrostatic acceleration steps only needs its axial derivatives evaluated once per Runge-Kutta
stage and shared across every chief-ray bundle and every ``jax.experimental.jet`` Taylor
direction in lockstep.

This module provides general, instrument-agnostic building blocks:

- **Stage 1 (Column Optics):** :func:`em_multi_ray_map`, :func:`section_ray_map`,
  :func:`aperture_pupil_and_specimen_map`, and :func:`tilted_bundle_ray_maps`.
- **Stage 2 (Quadrature, Periodic Transmission & Detector Splatting):**
  :func:`aperture_source_quadrature`, :func:`periodic_grating_transmission_1d`, and
  :func:`fast_gaussian_splat`.
"""

from __future__ import annotations

import contextlib
import math
from functools import lru_cache, partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import jet as _jet_module
from jax.experimental import pallas as pl
from jax.experimental.jet import jet

try:
    from jax.experimental.pallas import triton as _plgpu
except ImportError:  # pragma: no cover
    _plgpu = None

from .config import require_x64
from .constants import ELECTRON_MASS, ELEMENTARY_CHARGE, SPEED_OF_LIGHT
from .evaluate import gpu_kernel_available, normal_edge_probabilities, normal_interval_probability
from .ray_map import RayMap

EPS_REL = ELEMENTARY_CHARGE / (2.0 * ELECTRON_MASS * SPEED_OF_LIGHT**2)
ETA_EM = math.sqrt(ELEMENTARY_CHARGE / (2.0 * ELECTRON_MASS))

# Dormand-Prince 5th-order 6-stage Runge-Kutta tableau.
DP5_C = jnp.array([0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0])
DP5_A = (
    (),
    (1.0 / 5.0,),
    (3.0 / 40.0, 9.0 / 40.0),
    (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
    (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
    (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
)
DP5_B = (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0)


def eta_per_tesla_metre(voltage_V: float) -> float:
    """Relativistic magnetic coupling ``e * c / p`` in ``1 / (T * m)`` at fixed ``voltage_V``."""
    momentum = math.sqrt(
        voltage_V * ELEMENTARY_CHARGE * (voltage_V * ELEMENTARY_CHARGE + 2.0 * ELECTRON_MASS * SPEED_OF_LIGHT**2)
    )
    return ELEMENTARY_CHARGE * SPEED_OF_LIGHT / momentum


@lru_cache(maxsize=16)
def jet_basis(order: int = 5, n_dirs: int | None = None, seed: int = 0):
    """Cached directional Taylor-jet basis and pseudoinverse recovery matrices in 4D phase space.

    Returns ``(directions, pinvs_by_degree, exponents_tuple, exponents_array)``.
    """
    if n_dirs is None:
        top = math.comb(order + 3, 3)
        n_dirs = max(top + 8, int(math.ceil(1.15 * top)))
    dirs = np.random.default_rng(seed).normal(size=(n_dirs, 4))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pinvs, exps = [], [np.zeros((1, 4), dtype=int)]
    for n in range(1, order + 1):
        of_deg = np.array([e for e in product(range(n + 1), repeat=4) if sum(e) == n])
        mon = np.prod(dirs[:, None, :] ** of_deg[None, :, :], axis=2)
        pinvs.append(np.linalg.pinv(mon))
        exps.append(of_deg)
    exps_cat = np.concatenate(exps, axis=0)
    exps_tuple = tuple(map(tuple, exps_cat.tolist()))
    return dirs, tuple(pinvs), exps_tuple, exps_cat


@lru_cache(maxsize=16)
def first_degree_indices(order: int) -> np.ndarray:
    """Indices of the 4 unit first-degree monomials ``(e_0, e_1, e_2, e_3)`` in :func:`jet_basis`."""
    _, _, _, exps_np = jet_basis(order)
    return np.array(
        [int(np.flatnonzero((exps_np == unit).all(axis=1))[0]) for unit in np.eye(4, dtype=int)],
        dtype=np.int32,
    )


def safe_inv_2x2(m22, eps_det: float = 1e-12) -> jnp.ndarray:
    """Smooth damped ``2x2`` adjugate inverse (exact to ``< 1e-20`` away from ``det == 0``)."""
    det = m22[0, 0] * m22[1, 1] - m22[0, 1] * m22[1, 0]
    inv_det = det / (det * det + eps_det * eps_det)
    adj = jnp.array([[m22[1, 1], -m22[0, 1]], [-m22[1, 0], m22[0, 0]]], dtype=m22.dtype)
    return adj * inv_det


def deflector_fields_T(deflector_cmd_xy, defl_gain_T, defl_rot_rad) -> jnp.ndarray:
    """Convert commanded ``(x, y)`` dipole units to laboratory ``(Bx, By)`` peak Teslas."""
    cos_r, sin_r = jnp.cos(defl_rot_rad), jnp.sin(defl_rot_rad)
    x_cmd, y_cmd = deflector_cmd_xy[:, 0], deflector_cmd_xy[:, 1]
    by = defl_gain_T * (x_cmd * cos_r - y_cmd * sin_r)
    bx = -defl_gain_T * (x_cmd * sin_r + y_cmd * cos_r)
    return jnp.stack((bx, by), axis=-1)


def axial_magnetic_coeffs(
    z,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    active_mask,
    defl_z_m,
    defl_bxy_T,
    *,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
) -> jnp.ndarray:
    """Return the 6 axial magnetic coefficients ``(B0, B1, B2, B3, Dx, Dy)`` at slice ``z``."""
    floor = 1.0 / (1.0 + tail_cutoff**2)
    peak = jnp.where(active_mask, lens_peak_T / (1.0 - floor), 0.0)
    s = z - lens_z_m
    a2 = lens_hw_m * lens_hw_m
    inv_d = 1.0 / (a2 + s * s)
    b0 = jnp.sum(peak * (a2 * inv_d - floor))
    b1 = jnp.sum(peak * (a2 * s * inv_d**2))
    b2 = -0.25 * jnp.sum(peak * a2 * (6.0 * s * s - 2.0 * a2) * inv_d**3)
    b3 = 1.5 * jnp.sum(peak * a2 * s * (a2 - s * s) * inv_d**4)

    if defl_z_m.shape[0] > 0:
        start = defl_z_m - deflector_length_m / 2.0
        end = defl_z_m + deflector_length_m / 2.0
        prof = 0.5 * (jnp.tanh((z - start) / deflector_fringe_m) - jnp.tanh((z - end) / deflector_fringe_m))
        dx = jnp.sum(defl_bxy_T[:, 0] * prof)
        dy = jnp.sum(defl_bxy_T[:, 1] * prof)
    else:
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        dx, dy = z0, z0
    return jnp.stack((b0, b1, b2, b3, dx, dy))


# em_multi_ray_map: build the coefficient table from separately materialised coefficients (see there).
_SPLIT_COEFF_TABLE = True


def axial_em_coeffs(
    z,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    active_mask,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps: jnp.ndarray | None = None,
    phi0_V: float = 0.0,
    voltage_V: float = 200e3,
    include_electrostatic: bool = True,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
) -> jnp.ndarray:
    """Return 11 axial EM coefficients ``(B0..B3, Dx, Dy, U0..U4)`` at slice ``z``."""
    return jnp.stack(
        _axial_em_coeff_parts(
            z,
            lens_z_m,
            lens_hw_m,
            lens_peak_T,
            active_mask,
            defl_z_m,
            defl_bxy_T,
            e_steps=e_steps,
            phi0_V=phi0_V,
            voltage_V=voltage_V,
            include_electrostatic=include_electrostatic,
            tail_cutoff=tail_cutoff,
            deflector_length_m=deflector_length_m,
            deflector_fringe_m=deflector_fringe_m,
        )
    )


# ``contract_lens`` (em_multi_ray_map and the maps built on it): the forward-mode derivative of the field
# coefficients' sums over the lenses from per-lens partial derivatives formed once and contracted with the tangents
# (``_sums_with_contracted_jvp``). Autodiff's rule re-evaluates every lens's terms for every tangent; under jacfwd
# that was one large reduce fusion per call that re-read the per-lens arrays from L2 for each tangent (Nsight
# Compute: L2 throughput 92 %, DRAM 5 %; 0.7-1.4 ms each in the Titan lower column's Jacobian calls, 38-80
# tangents). Same values, tangents to rounding (the same terms summed in another order). An option, not the
# default: there the lower column's Jacobian calls ran 3-8 % faster, the upper column's (18 tangents) 4-6 % slower.
# Not for the deflectors and potential steps: storing every element's partials (5 x 5 per point for the steps)
# cost more than the sums they replace even with many tangents.


def _plain_sums(terms, z, *params):
    """``tuple(jnp.sum(t) for t in terms(z, *params))``: sums over the elements (axis of ``params``)."""
    return tuple(jnp.sum(t) for t in terms(z, *params))


def _sums_with_contracted_jvp(terms, z, *params):
    """:func:`_plain_sums`, differentiated by contraction: with ``J`` the partial derivatives of each element's terms
    (``terms`` is elementwise), the tangent of a sum is ``dz * sum_l J_z[l] + sum_j J_j . dparam_j``. The partials
    carry no tangent axis; under ``vmap`` over tangents the dot products become matrix products."""

    @jax.custom_jvp
    def sums(z, *params):
        return _plain_sums(terms, z, *params)

    def sums_jvp(primals, tangents):
        out = sums(*primals)
        # only the arguments that carry tangents (symbolic zeros stay symbolic, as under autodiff)
        moving = [i for i, t in enumerate(tangents) if type(t) is not jax.custom_derivatives.SymbolicZero]
        if not moving:
            return out, tuple(jax.custom_derivatives.SymbolicZero(jax.core.get_aval(o).to_tangent_aval()) for o in out)
        jac = jax.vmap(jax.jacfwd(terms, argnums=tuple(moving)), in_axes=(None,) + (0,) * len(params))(*primals)
        tans = []
        for jk in jac:  # one output: its partials w.r.t. each moving argument, per element
            t = None
            for i, j_i in zip(moving, jk):
                ti = tangents[i] * jnp.sum(j_i) if i == 0 else jnp.dot(j_i, tangents[i])  # z is shared by the elements
                t = ti if t is None else t + ti
            tans.append(t)
        return out, tuple(tans)

    sums.defjvp(sums_jvp, symbolic_zeros=True)
    return sums(z, *params)


def _axial_em_coeff_parts(
    z,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    active_mask,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps=None,
    phi0_V=0.0,
    voltage_V=200e3,
    include_electrostatic=True,
    tail_cutoff=20.0,
    deflector_length_m=0.010,
    deflector_fringe_m=0.002,
    contract_lens=False,
):
    """The 11 coefficients of :func:`axial_em_coeffs` as a tuple of scalars; ``contract_lens`` as in
    :func:`em_multi_ray_map`."""
    floor = 1.0 / (1.0 + tail_cutoff**2)
    peak = jnp.where(active_mask, lens_peak_T / (1.0 - floor), 0.0)
    def lens_terms(z, lens_z, hw, pk):
        s = z - lens_z
        a2 = hw * hw
        inv_d = 1.0 / (a2 + s * s)
        return (
            pk * (a2 * inv_d - floor),
            pk * (a2 * s * inv_d**2),
            pk * a2 * (6.0 * s * s - 2.0 * a2) * inv_d**3,
            pk * a2 * s * (a2 - s * s) * inv_d**4,
        )

    b0, b1, b2, b3 = (_sums_with_contracted_jvp if contract_lens else _plain_sums)(lens_terms, z, lens_z_m, lens_hw_m, peak)
    b2, b3 = -0.25 * b2, 1.5 * b3

    if defl_z_m.shape[0] > 0:
        start = defl_z_m - deflector_length_m / 2.0
        end = defl_z_m + deflector_length_m / 2.0
        in_d = (z >= start - 8.0 * deflector_fringe_m) & (z <= end + 8.0 * deflector_fringe_m)
        prof = jnp.where(
            in_d,
            0.5 * (jnp.tanh((z - start) / deflector_fringe_m) - jnp.tanh((z - end) / deflector_fringe_m)),
            0.0,
        )
        dx = jnp.sum(defl_bxy_T[:, 0] * prof)
        dy = jnp.sum(defl_bxy_T[:, 1] * prof)
    else:
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        dx, dy = z0, z0

    if include_electrostatic and e_steps is not None:
        e_arr = jnp.asarray(e_steps, dtype=jnp.float64)
        z_s, d_s, du_s, k_s = e_arr[:, 0], e_arr[:, 1], e_arr[:, 2], e_arr[:, 3]
        u = (z - z_s) / d_s
        in_win = jnp.abs(u) < k_s
        t_val = jnp.tanh(jnp.clip(u, -12.0, 12.0))
        s2 = jnp.where(in_win, 1.0 - t_val * t_val, 0.0)
        u0 = phi0_V + jnp.sum(jnp.where(u >= k_s, du_s, jnp.where(u <= -k_s, 0.0, du_s * 0.5 * (1.0 + t_val))))
        u1 = jnp.sum(du_s * 0.5 * s2 / d_s)
        u2 = jnp.sum(du_s * (-t_val * s2) / (d_s**2))
        u3 = jnp.sum(du_s * s2 * (3.0 * t_val * t_val - 1.0) / (d_s**3))
        u4 = jnp.sum(du_s * 4.0 * t_val * s2 * (2.0 - 3.0 * t_val * t_val) / (d_s**4))
    else:
        u0 = jnp.asarray(voltage_V, dtype=jnp.float64)
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        u1, u2, u3, u4 = z0, z0, z0, z0
    return (b0, b1, b2, b3, dx, dy, u0, u1, u2, u3, u4)


def _transverse_rate_poly(state4, coeffs, eta_tm: float):
    """Relativistic constant-energy transverse momentum ray ODE RHS."""
    b0, b1, b2, b3, fx, fy = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4], coeffs[5]
    x, y, px, py = state4[..., 0], state4[..., 1], state4[..., 2], state4[..., 3]
    r2 = x * x + y * y
    bz = b0 + b2 * r2
    rad = b1 + b3 * r2
    bx, by = fx + x * rad, fy + y * rad
    u = px * px + py * py
    inv_pz = 1.0 + u * (0.5 + u * (0.375 + 0.3125 * u))
    return jnp.stack(
        (
            px * inv_pz,
            py * inv_pz,
            eta_tm * (by - py * bz * inv_pz),
            eta_tm * (px * bz * inv_pz - bx),
        ),
        axis=-1,
    )


def _free_drift_poly(state4, distance):
    x, y, px, py = state4[..., 0], state4[..., 1], state4[..., 2], state4[..., 3]
    u = px * px + py * py
    inv_pz = 1.0 + u * (0.5 + u * (0.375 + 0.3125 * u))
    return jnp.stack((x + distance * px * inv_pz, y + distance * py * inv_pz, px, py), axis=-1)


def _dp5_mag_step(q, h, stage_coeffs, eta_tm: float):
    ks = []
    for s_idx in range(6):
        qs = q
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = qs + (h * a_ij) * ks[j]
        ks.append(_transverse_rate_poly(qs, stage_coeffs[s_idx], eta_tm))
    return q + h * sum(b * k for b, k in zip(DP5_B, ks) if b != 0.0)


# A GPU double division whose numerator is zero (or below about 2^-967) fails the fast path's range
# check and runs an IEEE subroutine of about 70 instructions. Chief rays on the axis, and the padding
# lanes of the Pallas kernels, have r2 == 0 at every Runge-Kutta stage: in the chief-trajectory kernel
# that subroutine was a third of all executed instructions (Nsight Compute). Dividing 1 instead and
# selecting the zero back gives the same numbers, Taylor and tangent terms included.
_GUARD_ZERO_R2 = True


def _saturated_r2(r2_raw):
    """``r2_raw / (1 + (r2_raw / 1e-3)**4)``: smooth C^inf off-bore saturation, exact to <1e-12 inside
    r <= 6 mm, prevents overflow on wide Bragg cones. ``r2_raw`` is a sum of squares (>= +0)."""
    if not _GUARD_ZERO_R2:
        return r2_raw / (1.0 + (r2_raw / 1e-3) ** 4)
    zero = r2_raw == 0.0
    # 1 where r2_raw is zero, else r2_raw itself (+ 0.0 changes no value >= +0); a select in its place
    # is folded back into the division by the compiler
    safe = r2_raw + zero.astype(r2_raw.dtype)
    return jnp.where(zero, r2_raw, safe / (1.0 + (safe / 1e-3) ** 4))


def _saturations(x, y, xp, yp, saturate=True):
    """``r2`` saturated off the bore (:func:`_saturated_r2`) and the slopes scaled by ``1 / sqrt(1 + (s2 / 4)**4)``;
    with ``saturate=False`` the raw ``r2`` and slopes."""
    r2_raw = x * x + y * y
    if not saturate:
        return r2_raw, xp, yp
    s2_raw = xp * xp + yp * yp
    scale_s = 1.0 / jnp.sqrt(1.0 + (s2_raw / 4.0) ** 4)
    return _saturated_r2(r2_raw), xp * scale_s, yp * scale_s


# Below these r2 and slope^2 both saturation factors are exactly 1 in float64: (r2 / 1e-3)**4 <= 4.1e-17 and
# (s2 / 4)**4 <= 6.6e-17, under half an ulp of 1 (2**-53 = 1.1e-16), so 1 + t rounds to 1, the division by it
# and the square root of it change nothing. The saturations cost four divisions and a square root per stage.
_UNSATURATED_R2_MAX, _UNSATURATED_S2_MAX = 8.0e-8, 3.6e-4
# 1 / sqrt(phi*) of the slope rates as one rsqrt instead of a square root and a division, both long dependent
# instruction sequences in float64 on the one-lane chains the integrator kernels are bound by (Titan upper column,
# captured inputs: chief-ray kernel -17 %, order-3 jet integrator -5.5 %). rsqrt is not correctly rounded: values
# differ from the square root and division at the rounding level of single operations (Taylor terms ~1e-14
# relative after 576 steps). The slope saturation keeps its 1 / sqrt: the fast paths need it exactly 1 near the axis.
_RSQRT_RATES = True
# Chief-ray kernel: take steps without the saturations while every ray of a program stays below these
# bounds (same numbers, checked per block of steps), else the full steps.
_FAST_SATURATION = True
# The same for the Taylor jets and their tangents (integrator, tangent and stage kernels, step maps of
# compose_steps), decided by each program's (chief) states. Values stay the same; the saturations' own Taylor
# and tangent terms, about 5 t relative to the terms they belong to (at most a few ulp at the bounds, ~1e-24
# for rays within micrometres of the axis), are left out. Their jets cost more than half of an order-3 jet step.
_FAST_SATURATION_JETS = True


def _near_axis(x, y, xp, yp, margin=1.0):
    """Rays whose saturation factors are exactly 1, with ``margin`` < 1 a stricter bound."""
    return ((x * x + y * y) <= margin * _UNSATURATED_R2_MAX) & ((xp * xp + yp * yp) <= margin * _UNSATURATED_S2_MAX)


def _every(mask):
    """``all`` over a kernel's lanes, as an int32 minimum (Triton has no boolean reduction)."""
    return jnp.min(mask.astype(jnp.int32)) > 0


# Steps per decision in the integrator loops: a cond in every step of the loop cost a quarter of an order-3
# jet step (GH200), a decision per block of eight nothing measurable.
_FAST_SATURATION_BLOCK = 8


def _steps_with_fast_path(n_steps: int, carry0, step, near):
    """``fori_loop`` of ``step(i, carry, plain)`` over ``n_steps`` steps, ``plain=True`` meaning the rate without
    saturations: blocks of ``_FAST_SATURATION_BLOCK`` steps run plain as long as each ends with ``near(carry,
    0.5)`` (and the first starts so); from the first block that does not, every step runs with the saturations
    (the block is redone). One copy of each loop and no branches: off the axis this costs one predicate (with
    a cond per block and a copy of the saturated loop per branch, the order-1 tangent kernel was 19 % slower
    off the axis; with one copy each still 5 %, and 14 % slower on the axis than with three)."""
    k = _FAST_SATURATION_BLOCK
    n_blocks = -(-n_steps // k)

    def plain_block(state):
        b, carry, _ = state
        out = jax.lax.fori_loop(b * k, jnp.minimum((b + 1) * k, n_steps), lambda i, c: step(i, c, True), carry)
        ok = near(out, 0.5)
        return b + ok.astype(jnp.int32), jax.tree.map(lambda o, c: jnp.where(ok, o, c), out, carry), ok

    b, carry, _ = jax.lax.while_loop(lambda st: st[2] & (st[0] < n_blocks), plain_block, (jnp.int32(0), carry0, near(carry0, 0.5)))
    return jax.lax.fori_loop(jnp.minimum(b * k, n_steps), jnp.int32(n_steps), lambda i, c: step(i, c, False), carry)


def _unsaturated_rate(rate):
    """``rate`` without saturations if it is one of the slope rates and the jet fast path is on, else None."""
    if _FAST_SATURATION_JETS and rate in (_slope_rate_em_soa, _slope_rate_mag_soa):
        return partial(rate, saturate=False)
    return None


def _slope_rate_em_soa(x, y, xp, yp, coeffs, saturate: bool = True):
    """Relativistic electrostatic + magnetic kinetic-slope ray ODE RHS on separate component arrays.

    Taking and returning ``(x, y, x', y')`` as four same-shaped arrays (rather than one array with a
    trailing axis of 4) keeps every operation elementwise, so XLA fuses a Runge-Kutta stage into a
    few multi-output kernels instead of one ``concatenate`` kernel per Taylor term.

    ``saturate=False`` leaves out the off-bore and slope saturations, i.e. takes both of their factors
    as 1: the same numbers wherever they are exactly 1 (see :func:`_dp5_step_unsaturated`).
    """
    b0, b1, b2, b3, fx, fy, u0, u1, u2, u3, u4 = [coeffs[i] for i in range(11)]
    r2, xp_s, yp_s = _saturations(x, y, xp, yp, saturate)

    bz = b0 + b2 * r2
    rad = b1 + b3 * r2
    bx, by = fx + x * rad, fy + y * rad
    phi = u0 - 0.25 * r2 * u2 + (r2 * r2) * (u4 / 64.0)
    gr = -0.5 * u2 + r2 * (u4 / 16.0)
    px_e, py_e = x * gr, y * gr
    pz_e = u1 - 0.25 * r2 * u3

    ph = phi * (1.0 + EPS_REL * phi)
    gs = 1.0 + 2.0 * EPS_REL * phi
    rho2 = 1.0 + xp_s * xp_s + yp_s * yp_s
    rho = jnp.sqrt(rho2)
    inv_sqrt_ph = jax.lax.rsqrt(ph) if _RSQRT_RATES else 1.0 / jnp.sqrt(ph)
    ce = rho2 * (0.5 * inv_sqrt_ph * inv_sqrt_ph) * gs
    cm = ETA_EM * rho * inv_sqrt_ph
    xpp = ce * (px_e - xp_s * pz_e) + cm * ((1.0 + xp_s * xp_s) * by - yp_s * bz - xp_s * yp_s * bx)
    ypp = ce * (py_e - yp_s * pz_e) + cm * (-(1.0 + yp_s * yp_s) * bx + xp_s * bz + xp_s * yp_s * by)
    return xp_s, yp_s, xpp, ypp


def _slope_rate_mag_soa(x, y, xp, yp, coeffs, saturate: bool = True):
    """:func:`_slope_rate_em_soa` for a uniform potential (``U1..U4 == 0``), magnetic force only.

    With no axial potential gradient every electrostatic term of the full right-hand side is an exact
    zero, so this returns the same numbers from roughly half the operations. Fewer operations per
    Runge-Kutta stage mean fewer GPU kernels per step, which is what the integrator loop is bound by.
    """
    b0, b1, b2, b3, fx, fy, u0 = [coeffs[i] for i in range(7)]
    r2, xp_s, yp_s = _saturations(x, y, xp, yp, saturate)

    bz = b0 + b2 * r2
    rad = b1 + b3 * r2
    bx, by = fx + x * rad, fy + y * rad
    ph = u0 * (1.0 + EPS_REL * u0)
    rho = jnp.sqrt(1.0 + xp_s * xp_s + yp_s * yp_s)
    cm = ETA_EM * rho * jax.lax.rsqrt(ph) if _RSQRT_RATES else ETA_EM * rho / jnp.sqrt(ph)
    xpp = cm * ((1.0 + xp_s * xp_s) * by - yp_s * bz - xp_s * yp_s * bx)
    ypp = cm * (-(1.0 + yp_s * yp_s) * bx + xp_s * bz + xp_s * yp_s * by)
    return xp_s, yp_s, xpp, ypp


def _slope_rate_em(state4, coeffs):
    """Array-of-structs form of :func:`_slope_rate_em_soa` (``state4[..., 4]`` in, ``[..., 4]`` out)."""
    return jnp.stack(
        _slope_rate_em_soa(state4[..., 0], state4[..., 1], state4[..., 2], state4[..., 3], coeffs), axis=-1
    )


def _dp5_em_step(q, h, stage_coeffs):
    ks = []
    for s_idx in range(6):
        qs = q
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = qs + (h * a_ij) * ks[j]
        ks.append(_slope_rate_em(qs, stage_coeffs[s_idx]))
    return q + h * sum(b * k for b, k in zip(DP5_B, ks) if b != 0.0)


def _sqrt_taylor(primals_in, series_in, **_):
    """Taylor-mode rule for ``sqrt``: ``y_k = (u_k - sum_{0<j<k} y_j y_{k-j}) / (2 y_0)``.

    ``jax.experimental.jet`` derives ``sqrt`` from ``x ** 0.5``, which costs a ``pow`` and a ``log`` per
    call. The right-hand side takes several square roots per Runge-Kutta stage, and on a GPU those two
    calls outweigh the rest of the stage. This recurrence gives the same coefficients from one ``sqrt``,
    one division and a few products.
    """
    (x,), (series,) = primals_in, series_in
    u = [x, *series]
    y0 = jax.lax.sqrt(x)
    half_inv = 0.5 / y0
    v = [y0]
    for k in range(1, len(u)):
        conv = sum(v[j] * v[k - j] for j in range(1, k))
        v.append((u[k] - conv) * half_inv)
    return v[0], v[1:]


def _div_taylor(primals_in, series_in, **_):
    """Taylor-mode rule for ``x / y`` with one division: ``v_k = (u_k - sum_{j<k} v_j w_{k-j}) * (1 / w_0)``.

    JAX's rule divides by ``w_0`` once per Taylor order; a double-precision division costs many
    multiplications on a GPU and the right-hand side divides several times per Runge-Kutta stage.
    """
    (x, y), (x_terms, y_terms) = primals_in, series_in
    u, w = [x, *x_terms], [y, *y_terms]
    inv_w0 = 1.0 / y
    v = []
    for k in range(len(u)):
        conv = sum(v[j] * w[k - j] for j in range(k))
        v.append((u[k] - conv) * inv_w0)
    return v[0], v[1:]


def _rsqrt_taylor(primals_in, series_in, **_):
    """Taylor-mode rule for ``rsqrt``: ``y_k = (1 / (k x_0)) sum_{0<j<=k} (j / 2 - k) x_j y_{k-j}`` (from
    ``x y' = -y x' / 2``), with ``1 / x_0`` as ``y_0 ** 2``. ``jax.experimental.jet`` derives ``rsqrt`` from
    ``x ** -0.5``, a ``pow`` and a ``log`` per call; this takes one ``rsqrt`` and products."""
    (x,), (series,) = primals_in, series_in
    u = [x, *series]
    y0 = jax.lax.rsqrt(x)
    inv_x = y0 * y0
    v = [y0]
    for k in range(1, len(u)):
        v.append(sum((0.5 * j - k) * u[j] * v[k - j] for j in range(1, k + 1)) * (inv_x / k))
    return v[0], v[1:]


_CHEAP_JET_RULES = {jax.lax.sqrt_p: _sqrt_taylor, jax.lax.div_p: _div_taylor, jax.lax.rsqrt_p: _rsqrt_taylor}


@contextlib.contextmanager
def _cheap_jet_rules():
    """Use the cheaper ``sqrt``, ``rsqrt`` and division rules while tracing inside the block, then restore JAX's own."""
    previous = {prim: _jet_module.jet_rules[prim] for prim in _CHEAP_JET_RULES}
    _jet_module.jet_rules.update(_CHEAP_JET_RULES)
    try:
        yield
    finally:
        _jet_module.jet_rules.update(previous)


# Fused multiply-add in the Pallas integrator, tangent, chief and stage kernels. Their programs are single
# warps on a few dozen SMs, bound by the dependent chain of double-precision instructions of one lane
# (Nsight Compute: 85 % of the instructions FP64, ~45 % of the cycles between issues fixed-latency
# dependency stalls), and both XLA's and Triton's lowerings keep every multiply and add separate. A
# multiply whose only use is an add or subtract is fused into it as ``fma.rn.f64`` (inline PTX): one
# instruction and one rounding instead of two (~40 % of the multiplies, adds and subtracts of a jet step).
# Values then differ from the separate operations at the rounding level of single operations (L3 fit:
# estimates within the run-to-run spread; steady-state solve 17.3 -> 16.2 s on a GH200).
_FMA_KERNELS = True
# The tangent kernels (``jax.jvp`` inside a kernel) sum their product terms with ``add_any``, JAX's tangent
# accumulation, not ``add``: counted as an add as well, a jvp of an order-1 jet step of the electrostatic rate takes
# 3,126 instead of 4,654 double-precision multiplies, adds and FMAs (separate multiplies 1,756 -> 228). The order-1
# tangent kernel was 67 % FP64-pipe bound with 72 % of its FP64 instructions unfused (Nsight Compute).
_FMA_ADD_ANY = True


def _fma(a, b, c):
    """``a * b + c`` rounded once (PTX ``fma.rn.f64``) on Pallas Triton values, scalars broadcast."""
    shape = jnp.broadcast_shapes(jnp.shape(a), jnp.shape(b), jnp.shape(c))
    a, b, c = (jnp.broadcast_to(jnp.asarray(x, jnp.float64), shape) for x in (a, b, c))
    out = _plgpu.elementwise_inline_asm(
        "fma.rn.f64 $0, $1, $2, $3;", args=[a, b, c], constraints="=d,d,d,d", pack=1,
        result_shape_dtypes=[jax.ShapeDtypeStruct(shape, jnp.float64)],
    )
    return out[0]


def _fusable(aval):
    return aval.dtype == jnp.float64 and len(aval.shape) > 0


def _eval_fma_contracted(jaxpr, consts, args):
    """Evaluate ``jaxpr`` with each float64 array multiply whose only use is an add or subtract fused into
    it (:func:`_fma`); inside ``jit`` and ``cond`` bodies too; every other operation as it is. ``add_any``
    (tangent sums) counts as an add with ``_FMA_ADD_ANY``."""
    from jax.extend.core import Literal
    from jax.extend.core import primitives as P

    adds = (P.add_p, P.add_jaxvals_p) if _FMA_ADD_ANY else (P.add_p,)
    env = {}
    read = lambda v: v.val if isinstance(v, Literal) else env[v]
    for v, x in zip(jaxpr.constvars, consts):
        env[v] = x
    for v, x in zip(jaxpr.invars, args):
        env[v] = x
    uses = {}
    for v in [v for e in jaxpr.eqns for v in e.invars] + list(jaxpr.outvars):
        if not isinstance(v, Literal):
            uses[v] = uses.get(v, 0) + 1
    muls = {e.outvars[0]: e for e in jaxpr.eqns if e.primitive is P.mul_p and _fusable(e.outvars[0].aval)}
    plan, absorbed = {}, set()
    for e in jaxpr.eqns:
        if (e.primitive in adds or e.primitive is P.sub_p) and _fusable(e.outvars[0].aval):
            for pos, v in enumerate(e.invars):
                if not isinstance(v, Literal) and v in muls and uses[v] == 1 and v not in absorbed:
                    plan[id(e)] = (pos, muls[v])
                    absorbed.add(v)
                    break
    skip = {id(muls[v]) for v in absorbed}
    for e in jaxpr.eqns:
        if id(e) in skip:
            continue
        if id(e) in plan:
            pos, m = plan[id(e)]
            a, b = (read(v) for v in m.invars)
            other = read(e.invars[1 - pos])
            if e.primitive in adds:
                outs = [_fma(a, b, other)]
            elif pos == 0:  # a * b - other
                outs = [_fma(a, b, -other)]
            else:  # other - a * b
                outs = [_fma(-a, b, other)]
        elif e.primitive is P.jit_p:
            inner = e.params["jaxpr"]
            outs = _eval_fma_contracted(inner.jaxpr, inner.consts, [read(v) for v in e.invars])
        elif e.primitive is P.cond_p:
            branches = tuple(_fma_contracted_closed(br) for br in e.params["branches"])
            outs = P.cond_p.bind(*[read(v) for v in e.invars], **{**e.params, "branches": branches})
        else:
            outs = e.primitive.bind(*[read(v) for v in e.invars], **e.params)
            if not e.primitive.multiple_results:
                outs = [outs]
        for v, x in zip(e.outvars, outs):
            env[v] = x
    return [read(v) for v in jaxpr.outvars]


def _fma_contracted_closed(closed):
    args = [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype, weak_type=v.aval.weak_type) for v in closed.jaxpr.invars]
    return jax.make_jaxpr(lambda *a: _eval_fma_contracted(closed.jaxpr, closed.consts, a))(*args)


def _fma_contracted(fn):
    """``fn`` (arrays in, arrays out, no refs) with multiplies fused into their single add or subtract when
    ``_FMA_KERNELS`` is on; for use inside Pallas Triton kernel bodies only."""
    if not _FMA_KERNELS:
        return fn

    def wrapped(*args):
        flat, tree = jax.tree.flatten(args)
        closed, shapes = jax.make_jaxpr(lambda *f: fn(*jax.tree.unflatten(tree, f)), return_shape=True)(*flat)
        return jax.tree.unflatten(jax.tree.structure(shapes), _eval_fma_contracted(closed.jaxpr, closed.consts, flat))

    return wrapped


def _dp5_em_step_soa(q, h, stage_coeffs, rate=_slope_rate_em_soa):
    """One Dormand-Prince step on a 4-tuple of component arrays; same arithmetic as :func:`_dp5_em_step`."""
    ks = []
    for s_idx in range(6):
        qs = list(q)
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = [qc + (h * a_ij) * kc for qc, kc in zip(qs, ks[j])]
        ks.append(rate(*qs, stage_coeffs[s_idx]))
    return tuple(q[c] + h * sum(b * k[c] for b, k in zip(DP5_B, ks) if b != 0.0) for c in range(4))


def _dp5_step_unsaturated(q, h, stage_coeffs, rate):
    """:func:`_dp5_em_step_soa` with ``rate(..., saturate=False)``, and whether every stage's state lay below
    ``_UNSATURATED_R2_MAX`` and ``_UNSATURATED_S2_MAX`` (then the step equals the saturated one exactly)."""
    ks, ok = [], None
    for s_idx in range(6):
        qs = list(q)
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = [qc + (h * a_ij) * kc for qc, kc in zip(qs, ks[j])]
        x, y, xp, yp = qs
        inside = ((x * x + y * y) <= _UNSATURATED_R2_MAX) & ((xp * xp + yp * yp) <= _UNSATURATED_S2_MAX)
        ok = inside if ok is None else ok & inside
        ks.append(rate(*qs, stage_coeffs[s_idx], saturate=False))
    return tuple(q[c] + h * sum(b * k[c] for b, k in zip(DP5_B, ks) if b != 0.0) for c in range(4)), ok


def _integrate_in_one_kernel(integrate_scan, y0, h_flat, sc_flat, rate, order, tile: int = 32, tangent_kernel: bool = False):
    """Run every integrator step inside one Pallas (Triton) kernel; derivatives use ``integrate_scan``.

    As an XLA loop the integration launches about fifteen kernels per step and stores the ray state
    between them. Here each GPU thread carries one (bundle, jet direction) pair through all steps in
    registers and only reads the per-step field coefficients. Differentiating goes through
    ``integrate_scan`` instead: a tangent kernel has to repeat the reference computation for every
    tangent, which measured slower than the loop over a whole integration.

    ``tangent_kernel``: differentiate with a second kernel instead, in which each thread carries one
    (bundle, jet direction) pair and one tangent of it through the steps (``jax.jvp`` of the same
    step), recomputing the reference per tangent. That suits short runs of steps with many tangents
    side by side (:func:`_chunked_tangent_rule`), where the loop's length is a few dozen steps but
    each of them is a few hundred small dependent kernels under ``jvp``.
    """
    p_init, d_init = y0
    shape = p_init[0].shape
    n_comp = 4 * (order + 1)
    n_el = p_init[0].size
    n_pad = -(-n_el // tile) * tile
    n_steps = h_flat.shape[0]
    n_coef = sc_flat.shape[-1]
    plain = _unsaturated_rate(rate)

    def pack(y):
        prim, ders = y
        return jnp.stack([pc.reshape(-1) for pc in prim] + [dk.reshape(-1) for dc in ders for dk in dc], axis=1)

    def unpack(flat):
        prim = tuple(flat[:, c].reshape(shape) for c in range(4))
        ders = tuple(tuple(flat[:, 4 + c * order + k].reshape(shape) for k in range(order)) for c in range(4))
        return prim, ders

    def kernel(s_ref, h_ref, sc_ref, out_ref):
        e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        st0 = tuple(s_ref[e, c] for c in range(n_comp))

        def body(i, st, unsat=False):
            sc = [[sc_ref[(i * 6 + s_idx) * n_coef + c] for c in range(n_coef)] for s_idx in range(6)]
            r = plain if unsat else rate
            return _fma_contracted(lambda st_, h_, sc_: step_flat(st_, h_, sc_, r))(st, h_ref[i], sc)

        with _cheap_jet_rules():
            if plain is None:
                st = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_steps), body, st0)
            else:  # blocks of steps without saturations while the chief rays of every lane stay near the axis
                st = _steps_with_fast_path(n_steps, st0, body, lambda c, m: _every(_near_axis(*c[:4], margin=m)))
        for c in range(n_comp):
            out_ref[e, c] = st[c]

    def values(state, h_all, sc_all):
        padded = jnp.pad(state, ((0, n_pad - n_el), (0, 0)))
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((n_pad, n_comp), jnp.float64),
            grid=(n_pad // tile,),
            compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
            name="em_dp5_scan",
        )(padded, h_all, sc_all.reshape(-1))[:n_el]

    def step_flat(st, h, sc, r=rate):
        ders = tuple(tuple(st[4 + c * order + k] for k in range(order)) for c in range(4))
        vals, d_outs = jet(lambda x, y, xp, yp: _dp5_em_step_soa((x, y, xp, yp), h, sc, r), st[:4], ders, factorial_scaled=False)
        return tuple(vals) + tuple(dk for dc in d_outs for dk in dc)

    def tangent_kernel_body(s_ref, t_ref, h_ref, dh_ref, sc_ref, dsc_ref, out_ref):
        e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        carry0 = (tuple(s_ref[e, c] for c in range(n_comp)), tuple(t_ref[e, c] for c in range(n_comp)))

        def body(i, carry, unsat=False):
            ix = [[(i * 6 + s_idx) * n_coef + c for c in range(n_coef)] for s_idx in range(6)]
            sc = [[sc_ref[j] for j in row] for row in ix]
            dsc = [[dsc_ref[j] for j in row] for row in ix]
            step = partial(step_flat, r=plain if unsat else rate)
            return _fma_contracted(lambda p_, t_: jax.jvp(step, p_, t_))((carry[0], h_ref[i], sc), (carry[1], dh_ref[i], dsc))

        with _cheap_jet_rules():
            if plain is None:
                _, tan = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_steps), body, carry0)
            else:
                _, tan = _steps_with_fast_path(n_steps, carry0, body, lambda c, m: _every(_near_axis(*c[0][:4], margin=m)))
        for c in range(n_comp):
            out_ref[e, c] = tan[c]

    @jax.custom_jvp
    def integrate(state, h_all, sc_all):
        return values(state, h_all, sc_all)

    @integrate.defjvp
    def integrate_jvp(primals, tangents):
        if tangent_kernel:
            (state, h_all, sc_all), (d_state, d_h, d_sc) = primals, tangents
            pad_rows = ((0, n_pad - n_el), (0, 0))
            tan = pl.pallas_call(
                tangent_kernel_body,
                out_shape=jax.ShapeDtypeStruct((n_pad, n_comp), jnp.float64),
                grid=(n_pad // tile,),
                compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
                name="em_dp5_tan",
            )(jnp.pad(state, pad_rows), jnp.pad(d_state, pad_rows), h_all, d_h, sc_all.reshape(-1), d_sc.reshape(-1))
            return values(state, h_all, sc_all), tan[:n_el]

        def via_scan(state, h_all, sc_all):
            return pack(integrate_scan(unpack(state), h_all, sc_all))

        return jax.jvp(via_scan, primals, tangents)

    return unpack(integrate(pack(y0), h_flat, sc_flat))


def _one_kernel_tangents_flat(state, h, sc, dh, dsc, pos, rate, order, tile: int = 32):
    """The tangent kernel of :func:`_integrate_in_one_kernel` in the flat layout (:func:`_chunked_tangent_rule`):
    chunks' packed starting states ``state`` ``(K, n, comps)`` (``n`` a multiple of ``tile``) with their steps ``h``
    ``(K, steps)`` and coefficients ``sc`` ``(K, steps * 6 * n_coef)``; pairs' tangents of the steps ``dh``
    ``(R, steps)`` and coefficients ``dsc`` ``(R, steps * 6 * n_coef)``, pair ``r`` of chunk ``pos[r]``, its
    starting tangent zero. Returns the pairs' tangents at the end ``(R, n, comps)``; per thread the arithmetic of
    that kernel."""
    n_comp, n = 4 * (order + 1), state.shape[1]
    n_steps, n_coef = h.shape[1], sc.shape[1] // (6 * h.shape[1])
    plain = _unsaturated_rate(rate)

    def step_flat(st, hh, scc, r=rate):
        ders = tuple(tuple(st[4 + c * order + k] for k in range(order)) for c in range(4))
        vals, d_outs = jet(lambda x, y, xp, yp: _dp5_em_step_soa((x, y, xp, yp), hh, scc, r), st[:4], ders, factorial_scaled=False)
        return tuple(vals) + tuple(dk for dc in d_outs for dk in dc)

    def kernel(s_ref, h_ref, sc_ref, dh_ref, dsc_ref, pos_ref, out_ref):
        r = pl.program_id(0)
        k = pos_ref[r]
        e = pl.program_id(1) * tile + jnp.arange(tile, dtype=jnp.int32)
        carry0 = (tuple(s_ref[k, e, c] for c in range(n_comp)), tuple(jnp.zeros((tile,), jnp.float64) for _ in range(n_comp)))

        def body(i, carry, unsat=False):
            ix = [[(i * 6 + s_idx) * n_coef + c for c in range(n_coef)] for s_idx in range(6)]
            scc = [[sc_ref[k, j] for j in row] for row in ix]
            dscc = [[dsc_ref[r, j] for j in row] for row in ix]
            step = partial(step_flat, r=plain if unsat else rate)
            return _fma_contracted(lambda p_, t_: jax.jvp(step, p_, t_))((carry[0], h_ref[k, i], scc), (carry[1], dh_ref[r, i], dscc))

        with _cheap_jet_rules():
            if plain is None:
                _, tan = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_steps), body, carry0)
            else:
                _, tan = _steps_with_fast_path(n_steps, carry0, body, lambda c, m: _every(_near_axis(*c[0][:4], margin=m)))
        for c in range(n_comp):
            out_ref[r, e, c] = tan[c]

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((dh.shape[0], n, n_comp), jnp.float64),
        grid=(dh.shape[0], n // tile),
        compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
        name="em_dp5_tanf",
    )(state, h, sc, dh, dsc, pos)


def _stage_kernels(rate, order, n_coef, tile: int = 32, flat: bool = False, packed=None):
    """Pallas kernels for the stages of a Dormand-Prince step of Taylor jets, on packed padded state.

    State and rates are component-major ``(4 * (order + 1), n)`` with ``n`` a multiple of ``tile``: the
    four primal components, then each component's ``order`` Taylor terms. Stage ``s`` forms
    ``q + sum_j (h a_sj) k_j`` term by term, which is how ``jet`` evaluates that linear combination with
    ``factorial_scaled=False``, and evaluates the jetted rate there, in one kernel; its derivative is a
    second kernel (``jax.jvp`` of the same function, one tangent per thread, reference recomputed).
    Returns ``stage(s, q, ks, coefs, sc) -> k_s`` with ``coefs`` the ``s`` values ``h * a_sj``. ``s = 6``
    is the last stage together with the step's result (:func:`_step_end_fn`): ``coefs`` the five values
    ``h * a_5j`` and then ``h``, the result ``q + h * sum_j b_j k_j``.

    ``flat``: instead, ``(value, tangent)`` for the flat tangent layout (:func:`_chunked_tangent_rule`):
    ``value(s, q, ks, h_all, sc_all, i)`` the value kernel over a leading axis of chunks, and
    ``tangent(s, q, ks, h_all, sc_all, dq, dks, dh_all, dsc_all, pos, i)`` the tangent kernel over a leading
    axis of pairs, the primal operands with a leading axis of chunks and pair ``r`` reading chunk ``pos[r]``:
    one kernel for every (chunk, tangent) pair however many tangents each chunk carries. Both read step ``i``
    (an int32 array of shape ``(1,)``) of the run: its ``h`` from ``h_all`` ``(chunks, steps)`` (``dh_all``
    ``(pairs, steps)``) and its coefficients from ``sc_all`` ``(chunks, steps * 6 * n_coef)`` (``dsc_all``),
    forming ``h * a_sj`` themselves. Per thread the same arithmetic as the tangent kernel of ``stage``.

    ``packed`` (flat only): ``(slots, n_el)``, the element axis holding ``slots`` independent runs of ``n_el``
    elements each, one after the other (:func:`_flat_slot_packing`); ``h_all`` and ``sc_all`` then have
    ``slots * chunks`` rows (``dh_all``, ``dsc_all`` ``slots * pairs``), slot-major, and each lane reads the row
    of its own slot. The same arithmetic per lane.
    """
    n_comp = 4 * (order + 1)
    plain = _unsaturated_rate(rate)

    def row(i, e, ref):
        """Row of ``ref`` (one per chunk or pair, or per slot and chunk or pair when ``packed``) for lanes ``e``."""
        if packed is None:
            return i
        n_sl, n_el = packed
        return jnp.minimum(e // n_el, n_sl - 1) * (ref.shape[0] // n_sl) + i

    def jet_rate(st, sc, r=rate):
        ders = tuple(tuple(st[4 + c * order + k] for k in range(order)) for c in range(4))
        vals, d_outs = jet(lambda x, y, xp, yp: r(x, y, xp, yp, sc), st[:4], ders, factorial_scaled=False)
        return tuple(vals) + tuple(dk for dc in d_outs for dk in dc)

    def stage_fn(q, ks, coefs, sc):
        qs = q
        for k_j, coef in zip(ks, coefs):
            qs = tuple(qn + coef * kn for qn, kn in zip(qs, k_j))
        if plain is None:
            return jet_rate(qs, sc)
        # the stage's own chief states decide (their values are then the same as with the saturations)
        return jax.lax.cond(_every(_near_axis(*qs[:4])), lambda: jet_rate(qs, sc, plain), lambda: jet_rate(qs, sc))

    def step_end_fn(q, ks, coefs, sc):
        return _step_end_fn(stage_fn, q, ks, coefs, sc, partial=_STEP_END_PARTIAL and rate is _slope_rate_mag_soa)

    def make(s):
        fn, n_k = (step_end_fn, 5) if s == 6 else (stage_fn, s)
        n_cf = n_k + (s == 6)

        def load(e, q_ref, k_refs, coef_ref, sc_ref):
            q = tuple(q_ref[c, e] for c in range(n_comp))
            ks = [tuple(r[c, e] for c in range(n_comp)) for r in k_refs]
            return q, ks, [coef_ref[j] for j in range(n_cf)], [sc_ref[c] for c in range(n_coef)]

        def value_kernel(*refs):
            q_ref, k_refs, coef_ref, sc_ref, out_ref = refs[0], refs[1:1 + n_k], refs[1 + n_k], refs[2 + n_k], refs[3 + n_k]
            e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
            with _cheap_jet_rules():
                out = _fma_contracted(fn)(*load(e, q_ref, k_refs, coef_ref, sc_ref))
            for c in range(n_comp):
                out_ref[c, e] = out[c]

        def tangent_kernel(*refs):
            n_in = 3 + n_k
            p_refs, t_refs, out_ref = refs[:n_in], refs[n_in:2 * n_in], refs[2 * n_in]
            e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
            primals = load(e, p_refs[0], p_refs[1:1 + n_k], p_refs[1 + n_k], p_refs[2 + n_k])
            tangents = load(e, t_refs[0], t_refs[1:1 + n_k], t_refs[1 + n_k], t_refs[2 + n_k])
            with _cheap_jet_rules():
                _, tan = _fma_contracted(lambda p_, t_: jax.jvp(fn, p_, t_))(primals, tangents)
            for c in range(n_comp):
                out_ref[c, e] = tan[c]

        def call(kernel, name, n, *args):
            return pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct((n_comp, n), jnp.float64),
                grid=(n // tile,),
                compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
                name=name,
            )(*args)

        name = "em_stage5_end" if s == 6 else f"em_stage{s}"

        if flat:
            # The step's h and coefficients read from the whole run's arrays by the step index, and h * a_sj
            # formed here (the same single multiplication XLA did before the kernel), so that a step of the flat
            # loop is the chain of stage kernels alone, with no per-step slicing and stacking kernels around them.
            sc_s = min(s, 5)

            def coefs_at(hh):
                return [hh * a_ij for a_ij in DP5_A[sc_s]] + ([hh] if s == 6 else []) if s else []

            def load_ix(i, e, step, q_ref, k_refs, h_ref, sc_ref):
                q = tuple(q_ref[i, c, e] for c in range(n_comp))
                ks = [tuple(r[i, c, e] for c in range(n_comp)) for r in k_refs]
                base, hr = (step * 6 + sc_s) * n_coef, row(i, e, h_ref)
                return q, ks, coefs_at(h_ref[hr, step]), [sc_ref[hr, base + c] for c in range(n_coef)]

            def ix_value_kernel(*refs):
                q_ref, k_refs, h_ref, sc_ref, i_ref, out_ref = refs[0], refs[1:1 + n_k], *refs[1 + n_k:5 + n_k]
                k = pl.program_id(0)
                e = pl.program_id(1) * tile + jnp.arange(tile, dtype=jnp.int32)
                with _cheap_jet_rules():
                    out = _fma_contracted(fn)(*load_ix(k, e, i_ref[0], q_ref, k_refs, h_ref, sc_ref))
                for c in range(n_comp):
                    out_ref[k, c, e] = out[c]

            def ix_tangent_kernel(*refs):
                n_in = 3 + n_k
                p_refs, t_refs, (pos_ref, i_ref, out_ref) = refs[:n_in], refs[n_in:2 * n_in], refs[2 * n_in:]
                r = pl.program_id(0)
                k, step = pos_ref[r], i_ref[0]
                e = pl.program_id(1) * tile + jnp.arange(tile, dtype=jnp.int32)
                primals = load_ix(k, e, step, p_refs[0], p_refs[1:1 + n_k], p_refs[1 + n_k], p_refs[2 + n_k])
                tangents = load_ix(r, e, step, t_refs[0], t_refs[1:1 + n_k], t_refs[1 + n_k], t_refs[2 + n_k])
                with _cheap_jet_rules():
                    _, tan = _fma_contracted(lambda p_, t_: jax.jvp(fn, p_, t_))(primals, tangents)
                for c in range(n_comp):
                    out_ref[r, c, e] = tan[c]

            def value_ix(q, ks, h_all, sc_all, i):
                n_chunks, n = q.shape[0], q.shape[2]
                return pl.pallas_call(
                    ix_value_kernel,
                    out_shape=jax.ShapeDtypeStruct((n_chunks, n_comp, n), jnp.float64),
                    grid=(n_chunks, n // tile),
                    compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
                    name=name,
                )(q, *ks, h_all, sc_all, i)

            def tangent_ix(q, ks, h_all, sc_all, dq, dks, dh_all, dsc_all, pos, i):
                n_pairs, n = dq.shape[0], dq.shape[2]
                # the step's last tangent kernel may overwrite the carried tangents: each program reads its own
                # tile of them before writing it, and the step's other readers of them come before this kernel
                alias = {3 + n_k: 0} if s == 6 else {}
                return pl.pallas_call(
                    ix_tangent_kernel,
                    out_shape=jax.ShapeDtypeStruct((n_pairs, n_comp, n), jnp.float64),
                    grid=(n_pairs, n // tile),
                    compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
                    input_output_aliases=alias,
                    name=f"{name}_tanf",
                )(q, *ks, h_all, sc_all, dq, *dks, dh_all, dsc_all, pos, i)

            return value_ix, tangent_ix

        @jax.custom_jvp
        def stage(q, ks, coefs, sc):
            return call(value_kernel, name, q.shape[1], q, *ks, coefs, sc)

        @stage.defjvp
        def stage_jvp(primals, tangents):
            (q, ks, coefs, sc), (dq, dks, dcoefs, dsc) = primals, tangents
            tan = call(tangent_kernel, f"{name}_tan", q.shape[1], q, *ks, coefs, sc, dq, *dks, dcoefs, dsc)
            return stage(q, ks, coefs, sc), tan

        return stage

    def make_pair(s):
        """Flat kernels for stages ``s`` and ``s + 1`` together (:data:`_STAGE_PAIRS`): ``k_s`` stays in registers
        for stage ``s + 1``, whose input up to ``k_{s-1}`` is formed before stage ``s``'s rate in the order
        :func:`stage_fn` forms it (so one state stays live across that evaluation), and each result is stored
        as soon as it is known. Same arithmetic as the two single kernels."""
        name = f"em_stage{s}{s + 1}"

        def inputs(q, ks, ca, cb):
            qa, qb = q, q
            for k_j, c_a, c_b in zip(ks, ca, cb):
                qa = tuple(qn + c_a * kn for qn, kn in zip(qa, k_j))
                qb = tuple(qn + c_b * kn for qn, kn in zip(qb, k_j))
            return qa, qb

        first = lambda qa, sc: stage_fn(qa, [], [], sc)
        second = lambda qb, k_a, c, sc: stage_fn(qb, [k_a], [c], sc)

        def load(i, e, step, q_ref, k_refs, h_ref, sc_ref):
            q = tuple(q_ref[i, c, e] for c in range(n_comp))
            ks = [tuple(r[i, c, e] for c in range(n_comp)) for r in k_refs]
            hr = row(i, e, h_ref)
            hh = h_ref[hr, step]
            ca, cb = [hh * a_ij for a_ij in DP5_A[s]], [hh * a_ij for a_ij in DP5_A[s + 1]]
            sca, scb = [[sc_ref[hr, (step * 6 + t) * n_coef + c] for c in range(n_coef)] for t in (s, s + 1)]
            return q, ks, ca, cb, sca, scb

        def value_kernel(*refs):
            q_ref, k_refs, h_ref, sc_ref, i_ref, oa_ref, ob_ref = refs[0], refs[1:1 + s], *refs[1 + s:6 + s]
            k = pl.program_id(0)
            e = pl.program_id(1) * tile + jnp.arange(tile, dtype=jnp.int32)
            q, ks, ca, cb, sca, scb = load(k, e, i_ref[0], q_ref, k_refs, h_ref, sc_ref)
            with _cheap_jet_rules():
                qa, qb = _fma_contracted(inputs)(q, ks, ca, cb[:s])
                k_a = _fma_contracted(first)(qa, sca)
                for c in range(n_comp):
                    oa_ref[k, c, e] = k_a[c]
                k_b = _fma_contracted(second)(qb, k_a, cb[s], scb)
            for c in range(n_comp):
                ob_ref[k, c, e] = k_b[c]

        def tangent_kernel(*refs):
            n_in = 3 + s
            p_refs, t_refs, (pos_ref, i_ref, oa_ref, ob_ref) = refs[:n_in], refs[n_in:2 * n_in], refs[2 * n_in:]
            r = pl.program_id(0)
            k, step = pos_ref[r], i_ref[0]
            e = pl.program_id(1) * tile + jnp.arange(tile, dtype=jnp.int32)
            q, ks, ca, cb, sca, scb = load(k, e, step, p_refs[0], p_refs[1:1 + s], p_refs[1 + s], p_refs[2 + s])
            dq, dks, dca, dcb, dsca, dscb = load(r, e, step, t_refs[0], t_refs[1:1 + s], t_refs[1 + s], t_refs[2 + s])
            jvp = lambda f: _fma_contracted(lambda p_, t_: jax.jvp(f, p_, t_))
            with _cheap_jet_rules():
                (qa, qb), (dqa, dqb) = jvp(inputs)((q, ks, ca, cb[:s]), (dq, dks, dca, dcb[:s]))
                k_a, dk_a = jvp(first)((qa, sca), (dqa, dsca))
                for c in range(n_comp):
                    oa_ref[r, c, e] = dk_a[c]
                _, dk_b = jvp(second)((qb, k_a, cb[s], scb), (dqb, dk_a, dcb[s], dscb))
            for c in range(n_comp):
                ob_ref[r, c, e] = dk_b[c]

        def value_pair(q, ks, h_all, sc_all, i):
            n_chunks, n = q.shape[0], q.shape[2]
            out = jax.ShapeDtypeStruct((n_chunks, n_comp, n), jnp.float64)
            return pl.pallas_call(
                value_kernel,
                out_shape=(out, out),
                grid=(n_chunks, n // tile),
                compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
                name=name,
            )(q, *ks, h_all, sc_all, i)

        def tangent_pair(q, ks, h_all, sc_all, dq, dks, dh_all, dsc_all, pos, i):
            n_pairs, n = dq.shape[0], dq.shape[2]
            out = jax.ShapeDtypeStruct((n_pairs, n_comp, n), jnp.float64)
            return pl.pallas_call(
                tangent_kernel,
                out_shape=(out, out),
                grid=(n_pairs, n // tile),
                compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
                name=f"{name}_tanf",
            )(q, *ks, h_all, sc_all, dq, *dks, dh_all, dsc_all, pos, i)

        return value_pair, tangent_pair

    stages = [make(s) for s in range(7)]
    if flat:
        value = lambda s, q, ks, *rest: stages[s][0](q, list(ks), *rest)
        tangent = lambda s, q, ks, h, sc, dq, dks, *rest: stages[s][1](q, list(ks), h, sc, dq, list(dks), *rest)
        if _STAGE_PAIRS and rate is _slope_rate_mag_soa:
            pairs = {s: make_pair(s) for s in _STAGE_PAIRS}
            value.pair = lambda s, q, ks, *rest: pairs[s][0](q, list(ks), *rest)
            tangent.pair = lambda s, q, ks, h, sc, dq, dks, *rest: pairs[s][1](q, list(ks), h, sc, dq, list(dks), *rest)
            value.pair_starts = tuple(_STAGE_PAIRS)
        return value, tangent
    return lambda s, q, ks, coefs, sc: stages[s](q, list(ks), coefs, sc)


def _step_end_fn(stage_fn, q, ks, coefs, sc, partial: bool = False):
    """Stage 5 of a Dormand-Prince step and the step's result ``q + h * sum_j b_j k_j``, per component,
    ``coefs`` the five ``h * a_5j`` and then ``h``. The same operations in the same order as the result in
    :func:`_dp5_step_packed` outside a kernel; the sum over the first five stages is formed before stage 5's
    rate, so that only it and ``q``, not every ``k_j``, stay live across that evaluation.

    ``partial``: the result as ``(q + h * sum_{j<5} b_j k_j) + (h * b_5) * k_5`` instead, the first part formed
    before stage 5's rate, so that one state, not two, stays live across it (equal up to rounding)."""
    terms = [(b, k) for b, k in zip(DP5_B[:5], ks) if b != 0.0]
    acc = [terms[0][0] * terms[0][1][c] for c in range(len(q))]
    for b, k in terms[1:]:
        acc = [a + b * kc for a, kc in zip(acc, k)]
    h = coefs[5]
    if partial:
        part = tuple(qc + h * a for qc, a in zip(q, acc))
        k5 = stage_fn(q, ks, coefs[:5], sc)
        hb = h * DP5_B[5]
        return tuple(p + hb * kc for p, kc in zip(part, k5))
    k5 = stage_fn(q, ks, coefs[:5], sc)
    return tuple(qc + h * (a + DP5_B[5] * kc) for qc, a, kc in zip(q, acc, k5))


# The last stage kernel of a step also forms the step's result (TemGymCore's stage kernels at Taylor order
# above _TANGENT_KERNEL_MAX_ORDER): the separate XLA fusion for ``q + h * sum_j b_j k_j`` read seven state
# arrays (under jacfwd, of every carried tangent) and was bound by memory bandwidth (Nsight Systems: 52 us
# of every ~380 us step of the busiest chunk group); the last stage kernel has q and k_0..k_4 at hand.
_STAGE_STEP_END = True
# ... but not for the magnetic-only rate (_slope_rate_mag_soa): the tangent kernels of its stages hold about 166
# registers a thread, the step-end kernel about 254, which took 2.3-2.5x the time of stage 4 at the lower
# occupancy; the separate fusion is cheaper there (Titan L3 Fisher evaluation, in-process A/B: the magnetic lower
# stages 38.3 -> 36.3 ms and 10.1 -> 9.7 ms unfused, the electrostatic upper stage, whose stage kernels are at the
# register limit anyway, 24.2 -> 25.3 ms unfused, so it stays fused).
# In the flat tangent layout, with the result in the partial form (_STEP_END_PARTIAL), fused is cheaper for the
# magnetic rate as well: the stage kernels there are bound by memory bandwidth (Nsight Compute, Titan L3 lit-bundle
# lower call: the last stage kernel 631 MB in 152 us, the step-end fusion 618 MB in 143 us, both above 4 TB/s),
# and the fused kernel reads nothing beyond the last stage's operands. Production Titan L3 calls, interleaved:
# lit-bundle lower 26.83 -> 25.04 and 11.23 -> 10.49 ms, lower Jacobians 6.14 -> 5.79 and 6.70 -> 6.14 ms; fused in
# the original form only 26.83 -> 26.40 ms.
_STAGE_STEP_END_MAG = True
# The magnetic rate's fused step end in _step_end_fn's partial form (read while tracing): q + h * sum_{j<5} b_j k_j
# formed before stage 5's rate, so that only it (and its tangent) stays live across that evaluation instead of q
# and the sum. Results equal up to rounding (Titan L3 calls: within 2e-14 of each output's largest entry). Not for the
# electrostatic rate, whose fused kernel gained nothing from it (upper Jacobian 8.60 -> 8.56 ms), so that its
# results stay as they were.
_STEP_END_PARTIAL = True
# Flat tangent layout, magnetic rate: stages (s, s + 1) for s in this tuple as one kernel each (read while tracing;
# () for one kernel per stage). A stage kernel reads the step's start and every earlier stage's rate; a pair reads
# them once for both stages and keeps the first one's rate in registers, which the second one reads: with (0, 2)
# and the fused step end, 21 state arrays move per step instead of 27. The same arithmetic in the same order.
_STAGE_PAIRS = (0, 2)
# The flat stage loop under vmap over runs (the lit-bundle lower maps of a batch: one bundle each) with the runs'
# elements packed side by side in one element axis (_flat_slot_packing; read while tracing). Needs the fused step end.
# Only where a run alone would leave at least _PACK_SLOTS_MIN_IDLE of its tiles' lanes idle: a lane's field
# coefficients then come from its own run's row, no longer one warp-uniform load, and take ordinary registers
# (Nsight Compute: stage-4 tangent kernel 168 -> 252 registers). Production Titan L3 calls, interleaved, packed against
# the batched grid: lit-bundle lower (22 rays a run, 31 % idle) 24.02 -> 23.19 ms; lower Jacobians with 110-ray runs
# (14 %) 5.85 -> 5.66 ms, with 28-ray runs (12.5 %) 5.85 -> 5.96 ms. Results equal up to rounding (a tile's choice of
# the unsaturated rate then covers lanes of two runs; within 1e-16 of the largest entry).
_PACK_SLOTS = True
_PACK_SLOTS_MIN_IDLE = 0.2


def _dp5_step_packed(q, h, sc, stage, step_end: bool = True):
    """One Dormand-Prince step of packed jets (see :func:`_stage_kernels`); same numbers as ``jet`` over
    :func:`_dp5_em_step_soa`, up to the sign of zeros. ``step_end``: the last stage kernel forms the result."""
    ks = []
    for s_idx in range(5 if step_end else 6):
        # stage 0 has no coefficients; a one-element placeholder keeps the kernel operand non-empty
        coefs = jnp.stack([h * a_ij for a_ij in DP5_A[s_idx]]) if s_idx else jnp.zeros((1,), q.dtype)
        ks.append(stage(s_idx, q, ks, coefs, sc[s_idx]))
    if step_end:
        return stage(6, q, ks, jnp.stack([h * a_ij for a_ij in DP5_A[5]] + [h]), sc[5])
    return q + h * sum(b * k for b, k in zip(DP5_B, ks) if b != 0.0)


def _dp5_step_packed_flat(q, dq, i, h_all, sc_all, dh_all, dsc_all, pos, value, tangent, step_end: bool = True):
    """:func:`_dp5_step_packed` and its derivative in the flat tangent layout (``_stage_kernels(flat=True)``):
    ``q`` ``(chunks, comps, n)``, the tangents ``dq`` ``(pairs, comps, n)``, pair ``r`` of chunk ``pos[r]``; step
    ``i`` (an int32 array of shape ``(1,)``) of the run ``h_all`` ``(chunks, steps)``, ``sc_all``
    ``(chunks, steps * 6 * n_coef)`` and its tangents ``dh_all`` ``(pairs, steps)``, ``dsc_all``
    ``(pairs, steps * 6 * n_coef)``, which the kernels read. Returns ``(q, dq)`` after the step; the operations of
    ``jax.jvp`` of :func:`_dp5_step_packed`, per pair."""
    ks, dks = [], []
    n_st, s_idx = (5 if step_end else 6), 0
    starts = getattr(value, "pair_starts", ())
    while s_idx < n_st:
        if s_idx in starts and s_idx + 1 < n_st:  # two stages in one kernel (_STAGE_PAIRS)
            k_a, k_b = value.pair(s_idx, q, ks, h_all, sc_all, i)
            dks.extend(tangent.pair(s_idx, q, ks, h_all, sc_all, dq, dks, dh_all, dsc_all, pos, i))
            ks.extend((k_a, k_b))
            s_idx += 2
            continue
        k_new = value(s_idx, q, ks, h_all, sc_all, i)
        dks.append(tangent(s_idx, q, ks, h_all, sc_all, dq, dks, dh_all, dsc_all, pos, i))
        ks.append(k_new)
        s_idx += 1
    if step_end:
        return value(6, q, ks, h_all, sc_all, i), tangent(6, q, ks, h_all, sc_all, dq, dks, dh_all, dsc_all, pos, i)

    def end(q_, h_, ks_):
        return q_ + h_ * sum(b * k for b, k in zip(DP5_B, ks_) if b != 0.0)

    h = jax.lax.dynamic_index_in_dim(h_all, i[0], axis=1, keepdims=False)
    dh = jax.lax.dynamic_index_in_dim(dh_all, i[0], axis=1, keepdims=False)
    q_new = jax.vmap(end)(q, h, ks)
    _, dq_new = jax.vmap(lambda *a: jax.jvp(end, a[:3], a[3:]))(q[pos], h[pos], [k[pos] for k in ks], dq, dh, dks)
    return q_new, dq_new


def _chief_trajectory(y0_arr, h_flat, sc_flat, rate, tile=32):
    """Chief-ray states before every step and after the last, ``(n_steps + 1, n_bundles, 4)``. Values only.

    Where the Pallas GPU backend works this is one kernel whose threads each carry a single ray through
    all steps; elsewhere a scan.
    """
    n_bundles = y0_arr.shape[0]
    n_steps, n_coef = h_flat.shape[0], sc_flat.shape[-1]
    if not (jax.default_backend() != "cpu" and _plgpu is not None and gpu_kernel_available()):

        def step(state, xs):
            new = _dp5_em_step_soa(tuple(state[:, c] for c in range(4)), xs[0], xs[1], rate)
            return jnp.stack(new, axis=-1), state

        end, before = jax.lax.scan(step, y0_arr, (h_flat, sc_flat))
        return jnp.concatenate([before, end[None]], axis=0)

    n_pad = -(-n_bundles // tile) * tile
    fast = _FAST_SATURATION and rate in (_slope_rate_em_soa, _slope_rate_mag_soa)

    def kernel(s_ref, h_ref, sc_ref, out_ref):
        e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)

        def step(i, st, plain):
            for c in range(4):
                out_ref[i * n_pad + e, c] = st[c]
            sc = [[sc_ref[(i * 6 + s_idx) * n_coef + c] for c in range(n_coef)] for s_idx in range(6)]
            h = h_ref[i]
            if plain:  # (new state, whether every stage of each ray stayed inside the bounds)
                return _fma_contracted(lambda st_, h_, sc_: _dp5_step_unsaturated(st_, h_, sc_, rate))(st, h, sc)
            return _fma_contracted(lambda st_, h_, sc_: _dp5_em_step_soa(st_, h_, sc_, rate))(st, h, sc)

        def full(lo, hi, st):
            return jax.lax.fori_loop(lo, hi, lambda i, s: step(i, s, False), st)

        def block(b, st):
            # rays near the axis at small slopes: a block of steps without the saturations (same numbers) unless
            # a ray of this program left that range at some stage, then the block again with them. Tried only if
            # every ray starts the block well inside (a quarter of the bounds), so that rays far out do not pay
            # for both. One decision per block: the two lane reductions a step-wise decision takes lie on the
            # one-lane chain this kernel is bound by (per step: 6 % of the kernel on the Titan upper column).
            lo, hi = b * _FAST_SATURATION_BLOCK, jnp.minimum((b + 1) * _FAST_SATURATION_BLOCK, n_steps)

            def unsaturated():
                def body(i, carry):
                    new, ok = step(i, carry[0], True)
                    return new, carry[1] & ok

                new, ok = jax.lax.fori_loop(lo, hi, body, (st, jnp.ones((tile,), jnp.bool_)))
                return jax.lax.cond(_every(ok), lambda: new, lambda: full(lo, hi, st))

            return jax.lax.cond(_every(_near_axis(*st, margin=0.25)), unsaturated, lambda: full(lo, hi, st))

        st = tuple(s_ref[e, c] for c in range(4))
        if fast:
            st = jax.lax.fori_loop(jnp.int32(0), jnp.int32(-(-n_steps // _FAST_SATURATION_BLOCK)), block, st)
        else:
            st = full(jnp.int32(0), jnp.int32(n_steps), st)
        for c in range(4):
            out_ref[n_steps * n_pad + e, c] = st[c]

    flat = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(((n_steps + 1) * n_pad, 4), jnp.float64),
        grid=(n_pad // tile,),
        compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
        name="em_dp5_chief",
    )(jnp.pad(y0_arr, ((0, n_pad - n_bundles), (0, 0))), h_flat, sc_flat.reshape(-1))
    return flat.reshape(n_steps + 1, n_pad, 4)[:, :n_bundles]


# Length unit of the variables in which per-step maps are composed (slopes stay as they are). With the
# caller's scales (a source half-width against a half-angle) a drift step has entries far above one,
# and recovering the step map from its directional derivatives then loses digits to cancellation.
_COMPOSITION_LENGTH_M = 0.1


@lru_cache(maxsize=16)
def _carleman_tables(exps_tuple):
    """Static index tables for truncated products of 4-variable polynomials without constant term.

    ``exps_tuple`` is the exponent list of :func:`jet_basis` (constant term first, which is dropped).
    """
    mono = np.asarray(exps_tuple)[1:]
    index = {tuple(e): m for m, e in enumerate(mono.tolist())}
    top = int(mono.sum(axis=1).max())
    pairs = [
        (a, b, index[tuple((ea + eb).tolist())])
        for a, ea in enumerate(mono)
        for b, eb in enumerate(mono)
        if ea.sum() + eb.sum() <= top
    ]
    left = np.array([pr[0] for pr in pairs], dtype=int)
    right = np.array([pr[1] for pr in pairs], dtype=int)
    collect = np.zeros((len(pairs), mono.shape[0]))
    collect[np.arange(len(pairs)), [pr[2] for pr in pairs]] = 1.0
    variables = tuple(tuple(i for i in range(4) for _ in range(int(e[i]))) for e in mono)
    unit = tuple(index[tuple(np.eye(4, dtype=int)[c].tolist())] for c in range(4))
    return mono, left, right, collect, variables, unit


def _carleman_matrix(coeffs, exps_tuple):
    """Truncated Carleman matrix of a polynomial map ``A`` without constant term.

    ``coeffs[..., m, i]`` is the coefficient of monomial ``m`` in component ``A_i``. Entry ``[..., e, m]``
    of the result is the coefficient of monomial ``m`` in ``prod_i A_i ** e_i``, up to the top degree of
    the basis. The matrix of a composition ``G(F(u))`` is the product ``carleman(G) @ carleman(F)``,
    exactly, because terms above the top degree never feed back into lower ones.
    """
    if _CARLEMAN_KERNEL and coeffs.dtype == jnp.float64 and _plgpu is not None and jax.default_backend() != "cpu" and gpu_kernel_available():
        n_m, lead = coeffs.shape[-2], coeffs.shape[:-2]
        rows = math.prod(lead)
        if rows:
            tile = 32
            n_pad = -(-rows // tile) * tile
            planes = jnp.pad(coeffs.reshape(rows, n_m * 4).T, ((0, 0), (0, n_pad - rows)))  # entry m * 4 + i
            out = _carleman_kernels(exps_tuple, tile)(planes)  # entry e * n_m + m
            return out[:, :rows].T.reshape(*lead, n_m, n_m)
    _, left, right, collect, variables, _ = _carleman_tables(exps_tuple)
    collect = jnp.asarray(collect)
    cache = {(i,): coeffs[..., i] for i in range(4)}

    def power(vs):
        if vs not in cache:
            head, last = power(vs[:-1]), cache[(vs[-1],)]
            cache[vs] = (head[..., left] * last[..., right]) @ collect
        return cache[vs]

    return jnp.stack([power(vs) for vs in variables], axis=-2)


# Carleman matrices from one Pallas kernel, one thread per row (map), instead of XLA's gathers of all 96
# monomial pairs into a [rows, 96] array per product, summed by a GEMM with a constant 0/1 matrix: XLA
# merges those products into two GEMMs whose operands are concatenations of 28 and 56 M doubles, built
# from strided gathers at about a fifth of the memory bandwidth (Nsight Systems: ~1.7-2 ms of every
# composition of the post set's step maps, in value and Jacobian calls alike). The kernel reads the
# coefficients and writes the matrix once; the products whose head is zero by degree are skipped. The
# derivative is a second kernel (the products are bilinear, so their tangents are written out). Post-size
# micro-benchmark: values 2.08 -> 0.34 ms, 20 tangents 43.5 -> 5.8 ms, bitwise equal to the gather form.
_CARLEMAN_KERNEL = True


@lru_cache(maxsize=16)
def _carleman_kernels(exps_tuple, tile: int = 32):
    """``planes (n_m * 4, n) -> (n_m * n_m, n)``: the Carleman matrix of each column, entry ``m * 4 + i`` of a
    column the coefficient of monomial ``m`` in component ``i``, entry ``e * n_m + m`` of the result that of
    :func:`_carleman_matrix`. The same products as there; sums in the order of the monomial pairs."""
    mono, left, right, collect, variables, _ = _carleman_tables(exps_tuple)
    n_m = mono.shape[0]
    deg = mono.sum(axis=1)
    target = collect.argmax(axis=1)
    pos = {vs: e for e, vs in enumerate(variables)}
    # every row right after its head, so that a head's values are dropped soon
    order = [vs for vs in variables if len(vs) == 1]
    for vs in variables:
        if len(vs) == 2:
            order.append(vs)
            order += [w for w in variables if len(w) == 3 and w[:-1] == vs]
    assert sorted(order) == sorted(variables), "Carleman rows: every head must be a row of lower degree"

    def emit(get, dget, put):
        """Rows in ``order``: ``get(m, i)`` loads a coefficient, ``dget`` its tangent (None: values only),
        ``put(r, value, tangent)`` stores entry ``r``."""
        zero = jnp.zeros((tile,), jnp.float64)
        cache = {}
        for vs in order:
            e = pos[vs]
            if len(vs) == 1:
                row = [(get(m, vs[0]), dget(m, vs[0]) if dget else None) for m in range(n_m)]
            else:
                j, k = vs[-1], len(vs) - 1
                # a single-variable head is loaded again where it is used (not kept live from its own row)
                head = cache[vs[:-1]] if k > 1 else [(get(a, vs[0]), dget(a, vs[0]) if dget else None) for a in range(n_m)]
                acc = [None] * n_m
                for a, b, m in zip(left, right, target):
                    if deg[a] < k:  # the head is zero below its degree
                        continue
                    (ha, dha), cb = head[a], get(b, j)
                    t = ha * cb
                    dt = (dha * cb + ha * dget(b, j)) if dget else None
                    if acc[m] is None:
                        acc[m] = (t, dt)
                    else:
                        acc[m] = (acc[m][0] + t, (acc[m][1] + dt) if dget else None)
                row = [(zero, zero if dget else None) if x is None else x for x in acc]
            if len(vs) == 2:
                cache[vs] = row
            for m, (v, dv) in enumerate(row):
                put(e * n_m + m, v, dv)

    def value_kernel(x_ref, o_ref):
        idx = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        emit(lambda m, i: x_ref[m * 4 + i, idx], None, lambda r, v, dv: o_ref.__setitem__((r, idx), v))

    def tangent_kernel(x_ref, dx_ref, o_ref):
        idx = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        emit(lambda m, i: x_ref[m * 4 + i, idx], lambda m, i: dx_ref[m * 4 + i, idx], lambda r, v, dv: o_ref.__setitem__((r, idx), dv))

    def call(kernel, name, *args):
        n = args[0].shape[1]
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((n_m * n_m, n), jnp.float64),
            grid=(n // tile,),
            compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
            name=name,
        )(*args)

    @jax.custom_jvp
    def carleman(planes):
        return call(value_kernel, "em_carleman", planes)

    @carleman.defjvp
    def carleman_jvp(primals, tangents):
        (planes,), (d_planes,) = primals, tangents
        return carleman(planes), call(tangent_kernel, "em_carleman_tan", planes, d_planes)

    return carleman


def _jvp_flat(fn, *args):
    """``jax.jvp`` of a four-argument function with primals and tangents passed as eight arguments."""
    return jax.jvp(fn, args[:4], args[4:])


def _compose_maps(maps, scales, exps_tuple):
    """Compose consecutive maps ``(n, B, terms, 4)`` (term 0: chief ray) into one, ``(B, terms, 4)``.

    The maps take and return the composition variables (positions over ``_COMPOSITION_LENGTH_M``,
    slopes); the result gives positions and slopes as functions of inputs scaled by ``scales``.
    """
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)
    phi = _carleman_matrix(maps[:, :, 1:, :] / cs, exps_tuple)  # (n, B, monomials, monomials)
    while phi.shape[0] > 1:
        n_even = phi.shape[0] // 2 * 2
        paired = phi[1:n_even:2] @ phi[0:n_even:2]  # the later map acts on the result of the earlier one
        phi = paired if n_even == phi.shape[0] else jnp.concatenate([paired, phi[n_even:]], axis=0)
    to_scaled = jnp.prod((scales / cs)[None, :] ** jnp.asarray(mono, dtype=jnp.float64), axis=1)
    poly = jnp.stack([phi[0][:, unit[c], :] * to_scaled[None, :] * cs[c] for c in range(4)], axis=-1)
    return jnp.concatenate([maps[-1][:, :1, :], poly], axis=1)


def _compose_maps_tangents(maps, scales, d_maps, d_scales, exps_tuple):
    """:func:`_compose_maps` and its tangents along a batch of directions ``d_maps`` ``(tangents, n, B, terms, 4)``,
    ``d_scales`` ``(tangents, 4)``: the same values (the same tree of products), and the tangents of the four rows
    of the product that the composed map reads, ``E dP`` with ``P = Phi_{n-1} ... Phi_0``, as
    ``sum_k (E Phi_{n-1} ... Phi_{k+1}) dPhi_k (Phi_{k-1} ... Phi_0)``: the suffix and prefix products are the
    primal's (associative scans, once for all tangents), and each tangent costs one four-row product with its
    Carleman tangent per map instead of a tree of full matrix products. Tangents equal up to rounding."""
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)
    a = maps[:, :, 1:, :] / cs
    carleman = lambda x: _carleman_matrix(x, exps_tuple)
    phi = carleman(a)  # (n, B, monomials, monomials)
    prod = phi
    while prod.shape[0] > 1:  # the values: the tree of _compose_maps
        n_even = prod.shape[0] // 2 * 2
        paired = prod[1:n_even:2] @ prod[0:n_even:2]
        prod = paired if n_even == prod.shape[0] else jnp.concatenate([paired, prod[n_even:]], axis=0)
    eye = jnp.broadcast_to(jnp.eye(phi.shape[-1], dtype=phi.dtype), phi.shape[1:])[None]
    left = jnp.flip(jax.lax.associative_scan(lambda x, y: x @ y, jnp.flip(phi, 0)), 0)  # Phi_{n-1} ... Phi_k
    rows = jnp.concatenate([left[1:], eye], axis=0)[:, :, list(unit), :]  # (n, B, 4, m): E Phi_{n-1} ... Phi_{k+1}
    right = jnp.concatenate([eye, jax.lax.associative_scan(lambda x, y: y @ x, phi)[:-1]], axis=0)  # Phi_{k-1} ... Phi_0
    if _ROWS_TANGENT:
        rows_d_phi = _rows_times_carleman_tangent(rows, phi, d_maps[:, :, :, 1:, :] / cs, exps_tuple)
    else:
        d_phi = jax.vmap(lambda dm: jax.jvp(carleman, (a,), (dm[:, :, 1:, :] / cs,))[1])(d_maps)  # (tangents, n, B, m, m)
        rows_d_phi = jnp.einsum("kbce,tkbef->tkbcf", rows, d_phi)
    d_rows = jnp.einsum("tkbcf,kbfg->tbcg", rows_d_phi, right)  # (tangents, B, 4, m)

    def poly(p_rows, sca):  # p_rows (B, 4, m): rows unit[c] of the product
        to_scaled = jnp.prod((sca / cs)[None, :] ** jnp.asarray(mono, dtype=jnp.float64), axis=1)
        return jnp.stack([p_rows[:, c, :] * to_scaled[None, :] * cs[c] for c in range(4)], axis=-1)

    p_rows = prod[0][:, list(unit), :]
    value = jnp.concatenate([maps[-1][:, :1, :], poly(p_rows, scales)], axis=1)
    d_poly = jax.vmap(lambda dr, dsca: jax.jvp(poly, (p_rows, scales), (dr, dsca))[1])(d_rows, d_scales)
    return value, jnp.concatenate([d_maps[:, -1, :, :1, :], d_poly], axis=2)


@lru_cache(maxsize=16)
def _rows_tangent_tables(exps_tuple):
    """Static tables of :func:`_rows_times_carleman_tangent`: the monomials of degree below the top one with the
    constant first (``q_mono``, the terms of a derivative composed with a map that a product with a tangent of
    degree >= 1 keeps), the truncated products' terms ``(a, b, m)`` (q term ``a`` times monomial ``b`` gives
    monomial ``m``), ``deriv[e, i, f]`` (``d/dy_i y^e = deriv[e, i, f] y^f`` for a non-constant ``f``) and
    the positions of the q terms among the monomials."""
    mono = np.asarray(exps_tuple)[1:]
    n_m = mono.shape[0]
    index = {tuple(e): m for m, e in enumerate(mono.tolist())}
    deg = mono.sum(axis=1)
    top = int(deg.max())
    q_pos = [m for m in range(n_m) if deg[m] < top]
    q_mono = [np.zeros(4, dtype=int)] + [mono[m] for m in q_pos]
    pairs = tuple((a, b, index[tuple((q_mono[a] + mono[b]).tolist())])
                  for a in range(len(q_mono)) for b in range(n_m) if q_mono[a].sum() + deg[b] <= top)
    deriv = np.zeros((n_m, 4, n_m))
    for e in range(n_m):
        for i in range(4):
            f = mono[e] - np.eye(4, dtype=int)[i]
            if mono[e][i] and f.sum():
                deriv[e, i, index[tuple(f.tolist())]] = mono[e][i]
    return len(q_mono), pairs, deriv, tuple(q_pos)


def _rows_times_carleman_tangent(rows, phi, d_a, exps_tuple):
    """``rows @ dPhi`` for every tangent without the Carleman tangents ``dPhi`` themselves: ``rows`` (n, B, 4, m),
    ``phi`` (n, B, m, m) the Carleman matrices of the maps ``A`` (n, B, m, 4), ``d_a`` (tangents, n, B, m, 4) their
    tangents; returns (tangents, n, B, 4, m).

    Row ``c`` of ``rows`` holds the coefficients of a polynomial ``p_c`` without constant term, and
    ``rows[c] @ Phi(A)`` those of ``p_c(A(u))`` (truncated), so ``rows[c] @ dPhi = sum_i (d_i p_c)(A) dA_i``,
    truncated. The 16 polynomials ``Q_ci = (d_i p_c)(A)`` come from one small product with the primal ``Phi``,
    shared by all tangents; each tangent then costs 16 truncated products of polynomials, ``4 x m`` outputs
    instead of an ``m x m`` Carleman tangent followed by a four-row product. On the GPU one Pallas kernel, one
    thread per (tangent, map, bundle). Equal up to rounding."""
    n_q, pairs, deriv, q_pos = _rows_tangent_tables(exps_tuple)
    unit = _carleman_tables(exps_tuple)[-1]
    n_m = rows.shape[-1]
    d = jnp.einsum("kbce,eif->kbcif", rows, jnp.asarray(deriv))  # d_i p_c without its constant term
    q = jnp.concatenate([rows[:, :, :, list(unit)][..., None],  # the constant terms: d_i y_i = 1
                         jnp.einsum("kbcif,kbfm->kbcim", d, phi[:, :, :, list(q_pos)])], axis=-1)  # (n, B, 4, 4, n_q)
    t_n = d_a.shape[0]
    lead = d_a.shape[:3]
    if jax.default_backend() != "cpu" and _plgpu is not None and gpu_kernel_available() and d_a.dtype == jnp.float64:
        lanes = math.prod(lead)
        tile = 32
        n_pad = -(-lanes // tile) * tile
        da_planes = jnp.pad(d_a.reshape(lanes, n_m * 4).T, ((0, 0), (0, n_pad - lanes)))  # entry m * 4 + i
        q_planes = jnp.pad(jnp.broadcast_to(q[None], (t_n, *q.shape)).reshape(lanes, 16 * n_q).T, ((0, 0), (0, n_pad - lanes)))
        out = _rows_tangent_kernel(exps_tuple, tile)(q_planes, da_planes)  # entry c * m + monomial
        return out[:, :lanes].T.reshape(*lead, 4, n_m)
    table = np.zeros((n_q, n_m, n_m))
    for a_, b_, m_ in pairs:
        table[a_, b_, m_] = 1.0
    return jnp.einsum("kbcia,tkbni,anm->tkbcm", q, d_a, jnp.asarray(table))


@lru_cache(maxsize=16)
def _rows_tangent_kernel(exps_tuple, tile: int = 32):
    """``(q (16 * n_q, n), da (m * 4, n)) -> (4 * m, n)`` for :func:`_rows_times_carleman_tangent`: per column,
    entry ``c * m + k`` the coefficient of monomial ``k`` in ``sum_i Q_ci dA_i`` (truncated), ``Q_ci`` at
    ``q[(c * 4 + i) * n_q + a]`` (terms of ``_rows_tangent_tables``), ``dA_i`` at ``da[k * 4 + i]``."""
    n_q, pairs, _, _ = _rows_tangent_tables(exps_tuple)
    n_m = np.asarray(exps_tuple).shape[0] - 1

    def kernel(q_ref, da_ref, o_ref):
        idx = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        for c in range(4):
            acc = [None] * n_m
            for i in range(4):
                qs = [q_ref[(c * 4 + i) * n_q + a, idx] for a in range(n_q)]
                ds = [da_ref[b * 4 + i, idx] for b in range(n_m)]
                for a, b, m in pairs:
                    t = qs[a] * ds[b]
                    acc[m] = t if acc[m] is None else acc[m] + t
            for m in range(n_m):
                o_ref[c * n_m + m, idx] = acc[m]

    def call(q, da):
        n = q.shape[1]
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((4 * n_m, n), jnp.float64),
            grid=(n // tile,),
            compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
            name="em_rows_tan",
        )(q, da)

    return call


# _compose_maps_tangents' four-row products with the Carleman tangents from _rows_times_carleman_tangent (read while
# tracing) instead of the Carleman tangent kernel and a contraction (Nsight Systems, lit-bundle lower call: the tangent
# kernel ran one program per (slot, tangent) with 8 of 32 lanes busy and wrote 34 x 34 entries a lane, then a 0.59 ms
# transpose and a 0.52 ms FP64 GEMM). Production Titan L3 calls, interleaved: lit-bundle lower 21.88 -> 20.10 ms,
# lower Jacobians 5.39 -> 5.06 and 5.27 -> 4.93 ms, upper Jacobians 8.24 / 8.32 ms (within the spread of two
# compiles; their composition is small); outputs within 8e-16 of each output's largest entry.
_ROWS_TANGENT = True


# _chunked_tangent_rule's tangents of the composed chunk maps from _compose_maps_tangents (read while tracing) instead of
# jax.jvp of _compose_maps under vmap over the tangents, whose tree carries every tangent's full Carleman products
# (Nsight Systems, lit-bundle lower call: five rounds of transposes, concatenations and FP64 GEMMs, ~3.3 ms at about
# one kernel in flight). Production Titan L3 calls, interleaved: lit-bundle lower 23.81 -> 22.39 ms, upper Jacobians
# 8.66 -> 8.19 ms, lower Jacobians 5.82 -> 5.41 and 5.85 -> 5.28 ms; values bitwise, Jacobians within 2.2e-15 of
# each output's largest entry.
_COMPOSE_ROWS = True


def _map_by_composition(rate, order, dirs, pinvs, exps_tuple, y0_arr, h_flat, sc_flat, scales):
    """Taylor map of the whole integration as the composition of the Taylor maps of its steps. Values only.

    Carrying the Taylor terms through the steps one after the other is bound by the length of that
    chain. Here only the chief rays go through it (:func:`_chief_trajectory`). The map of every step
    around its chief-ray state is then expanded for all steps at once, and the maps are composed by a
    tree of batched products of their Carleman matrices. The work after the chief rays grows with
    bundles times steps, so this suits long integrations of few bundles.
    """
    n_bundles, n_dirs = y0_arr.shape[0], dirs.shape[0]
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    identity = np.zeros((mono.shape[0], 4))
    identity[list(unit), np.arange(4)] = 1.0
    recover = [jnp.asarray(pinvs[n - 1]).T for n in range(1, order + 1)]
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)
    chief = _chief_trajectory(y0_arr, h_flat, sc_flat, rate)

    zeros = jnp.zeros((n_bundles, n_dirs), dtype=jnp.float64)
    seed = tuple(tuple(zeros + dirs[None, :, c] * cs[c] if k == 0 else zeros for k in range(order)) for c in range(4))

    def step_map(state, end, h, sc, rate=rate):
        start = tuple(jnp.broadcast_to(state[:, c, None], (n_bundles, n_dirs)) for c in range(4))
        _, ders = jet(lambda *q: _dp5_increment(q, h, sc, rate), start, seed, factorial_scaled=False)
        delta = [jnp.concatenate([ders[c][n] @ recover[n] for n in range(order)], axis=-1) for c in range(4)]
        return jnp.concatenate([end[:, None, :], jnp.stack(delta, axis=-1) + identity * cs], axis=1)

    plain = _unsaturated_rate(rate)
    in_kernel = _STEP_MAP_KERNEL and jax.default_backend() != "cpu" and _plgpu is not None and gpu_kernel_available()

    def maps(r):  # (steps, B, terms, 4)
        if not in_kernel:
            return jax.vmap(partial(step_map, rate=r))(chief[:-1], chief[1:], h_flat, sc_flat)
        ders = _step_map_derivatives(chief[:-1], h_flat, sc_flat, dirs * cs, r, order)  # (4, order, steps, B, dirs)
        delta = jnp.stack([jnp.concatenate([ders[c, n] @ recover[n] for n in range(order)], axis=-1) for c in range(4)], axis=-1)
        return jnp.concatenate([chief[1:, :, None, :], delta + identity * cs], axis=2)

    with _cheap_jet_rules():
        if plain is None:
            step_maps = maps(rate)
        else:  # one decision for all steps: every chief state well inside the bounds
            near = jnp.all(_near_axis(*(chief[:-1, :, c] for c in range(4)), margin=0.25))
            step_maps = jax.lax.cond(near, lambda: maps(plain), lambda: maps(rate))
    return _compose_maps(step_maps, scales, exps_tuple)


def _dp5_increment(q, h, sc, rate):
    """One Dormand-Prince step of ``q`` (four components) without its identity part ``q``, which the step
    maps add exactly: recovering the full, near-identity map would round the small terms against the ones."""
    ks = []
    for s_idx in range(6):
        qs = list(q)
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = [qc + (h * a_ij) * kc for qc, kc in zip(qs, ks[j])]
        ks.append(rate(*qs, sc[s_idx]))
    return tuple(h * sum(b * k[c] for b, k in zip(DP5_B, ks) if b != 0.0) for c in range(4))


# The step maps of :func:`_map_by_composition` from one Pallas kernel, one thread per (step, bundle, jet
# direction), instead of XLA's jet of the step over arrays of all of them: there every jet operation of the
# six stages is an elementwise kernel over (steps, bundles, directions) that stores its result, about 4-5 ms
# of a post-set value call's upper stage (Nsight Systems); here the jet stays in registers. L3 fit, post set
# (stage calls timed in one process, switch on/off): upper value call 7.9 -> 4.2 ms, lower 2.7 -> 1.6 ms.
_STEP_MAP_KERNEL = True


def _step_map_derivatives(start, h_flat, sc_flat, seeds, rate, order: int, tile: int = 32):
    """Directional derivatives, orders ``1..order``, of every step's increment (:func:`_dp5_increment`) at its
    start ``start (steps, B, 4)`` along each of ``seeds (dirs, 4)``: ``(4, order, steps, B, dirs)``.
    Values only (the derivative is that of the same computation in XLA)."""
    n_steps, n_b = start.shape[:2]
    n_dirs, n_coef = seeds.shape[0], sc_flat.shape[-1]
    n_el = n_steps * n_b * n_dirs
    n_pad = -(-n_el // tile) * tile
    n_out = 4 * order

    def derivatives(st, sd, h, sc):
        zeros = jnp.zeros_like(st[0])
        series = tuple(tuple(sd[c] if k == 0 else zeros for k in range(order)) for c in range(4))
        _, ders = jet(lambda *q: _dp5_increment(q, h, sc, rate), tuple(st), series, factorial_scaled=False)
        return tuple(dk for dc in ders for dk in dc)

    def kernel(st_ref, h_ref, sc_ref, sd_ref, out_ref):
        e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        ib = jnp.minimum(e, n_el - 1) // n_dirs  # step * B + bundle (padding lanes repeat the last element)
        d = jnp.minimum(e, n_el - 1) % n_dirs
        i = ib // n_b
        st = [st_ref[ib * 4 + c] for c in range(4)]
        sd = [sd_ref[d * 4 + c] for c in range(4)]
        sc = [[sc_ref[(i * 6 + s_idx) * n_coef + c] for c in range(n_coef)] for s_idx in range(6)]
        with _cheap_jet_rules():
            outs = _fma_contracted(derivatives)(st, sd, h_ref[i], sc)
        for r, v in enumerate(outs):
            out_ref[r, e] = v

    def values(start, h_flat, sc_flat, seeds):
        planes = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((n_out, n_pad), jnp.float64),
            grid=(n_pad // tile,),
            compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
            name="em_step_maps",
        )(start.reshape(-1), h_flat, sc_flat.reshape(-1), seeds.reshape(-1))
        return planes[:, :n_el].reshape(4, order, n_steps, n_b, n_dirs)

    def reference(start, h_flat, sc_flat, seeds):
        def one(st, h, sc):
            q = tuple(jnp.broadcast_to(st[:, c, None], (n_b, n_dirs)) for c in range(4))
            zeros = jnp.zeros((n_b, n_dirs), start.dtype)
            series = tuple(tuple(zeros + seeds[None, :, c] if k == 0 else zeros for k in range(order)) for c in range(4))
            _, ders = jet(lambda *q_: _dp5_increment(q_, h, sc, rate), q, series, factorial_scaled=False)
            return jnp.stack([jnp.stack(dc) for dc in ders])

        with _cheap_jet_rules():
            return jnp.moveaxis(jax.vmap(one)(start, h_flat, sc_flat), 0, 2)

    @jax.custom_jvp
    def step_derivatives(start, h_flat, sc_flat, seeds):
        return values(start, h_flat, sc_flat, seeds)

    @step_derivatives.defjvp
    def step_derivatives_jvp(primals, tangents):
        return values(*primals), jax.jvp(reference, primals, tangents)[1]

    return step_derivatives(start, h_flat, sc_flat, seeds)


# Chunks of ``tangent_chunks`` are a few dozen steps long, and every step of their tangent integration as
# an XLA loop is a few hundred small dependent kernels under ``jvp`` (Nsight Systems: about 4 000-6 000
# kernels of 2-10 us per Jacobian call in the column sections). Where the Pallas GPU backend works, the
# chunk maps then come from the integrator kernel instead, differentiated by its tangent kernel: one
# thread per (chunk, tangent, bundle, jet direction) through the chunk's steps. Only up to Taylor order
# ``_TANGENT_KERNEL_MAX_ORDER``: a thread then holds the reference and tangent jets of all six stages, at
# order 3 about 190 doubles, beyond the 255 registers of a GPU thread; spilled to local memory, which
# misses the L1 cache at the batch sizes of a fit (Nsight Compute: 12 % occupancy, IPC 0.4, 39 % of
# stalls on spill loads), the kernel then lost to the loop. At order 1 it runs at IPC 1.45 and wins.
_TANGENT_KERNEL = True
_TANGENT_KERNEL_MAX_ORDER = 1
# Above that order the chunks run the step loop with one Pallas kernel per Runge-Kutta stage
# (:func:`_stage_kernels`, :func:`_dp5_step_packed`): about fifteen kernels per step instead of a few
# hundred, and a stage's state fits a thread's registers.
_STAGE_KERNELS = True

# Steps per iteration of the flat layout's step loop (map_via_stage_kernels_flat; True: no loop). Each iteration of
# a CUDA-graph while loop costs a relaunch of its body (~20-25 us here), which the flat layout's single loop cannot
# hide behind other levels' work as the levels layout did. Titan L3 saved Jacobian calls, unroll 1 / 2 / 4: upper
# 12.06 / 11.90 / 11.85 ms, lower 7.12 / 7.02 / 6.99 ms, lit lower 27.75 / 27.68 / 27.71 ms; same numbers.
_FLAT_SCAN_UNROLL = 2
# Chief-ray sensitivities of the chunk maps without tangents. A chunk map is the Taylor polynomial in ``x``
# of the discrete flow ``F(c0 + cs * x)`` from the chunk's starting chief ``c0``, so the derivative of its
# coefficient ``a_alpha`` along ``c0_j`` is ``(alpha_j + 1) / cs_j * a_(alpha + e_j)``: a coefficient of
# the same chunk's map one order higher (the jet rules are exact Taylor recurrences, so this holds for the
# computed maps up to rounding). With a value here every chunk is integrated once at ``order + 1`` without
# tangents, its map and chief sensitivities are read from that, and the tangent integration carries only
# the parameters acting on the chunk instead of those plus four chief directions ("stages": by the stage
# kernels, "kernel": by the one-kernel integrator; None: the four chief tangents).
_CHIEF_ORDER_UP: str | None = None


@lru_cache(maxsize=16)
def _chief_gather(exps_tuple, exps_up):
    """For each chief direction ``j`` and term ``alpha`` of ``exps_tuple``: the index of ``alpha + e_j`` in
    ``exps_up`` (one order higher) and the factor ``alpha_j + 1``, both ``(4, terms)``."""
    pos = {tuple(e): i for i, e in enumerate(exps_up)}
    assert tuple(map(tuple, exps_up[:len(exps_tuple)])) == tuple(map(tuple, exps_tuple))
    idx = np.array([[pos[tuple(a + (c == j) for c, a in enumerate(e))] for e in exps_tuple] for j in range(4)], np.int32)
    fac = np.array([[e[j] + 1 for e in exps_tuple] for j in range(4)], np.float64)
    return idx, fac


def _flat_slot_packing(flat_fn, enabled):
    """``flat_fn`` (``map_via_stage_kernels_flat``) under ``vmap`` over its runs (the lit-bundle slots of a batch, each
    run a few bundles x jet directions): with ``enabled()`` (read while tracing) one call with ``slots``, the runs'
    elements packed side by side in the kernels' element axis, instead of a batched grid in which each run's
    elements fill whole tiles on their own (22 directions of one bundle in a 32-lane tile: 31 % idle lanes and
    state traffic). Not differentiable (only called inside the chunked tangent rule)."""

    @jax.custom_batching.custom_vmap
    def run(chiefs, h_all, sc_all, dh_all, dsc_all, pos, scales_a):
        return flat_fn(chiefs, h_all, sc_all, dh_all, dsc_all, pos, scales_a)

    @run.def_vmap
    def run_vmap(axis_size, in_batched, *args):
        if not enabled() or any(in_batched[5:]):
            return jax.vmap(flat_fn, in_axes=[0 if b else None for b in in_batched])(*args), True
        arrays = [x if b else jnp.broadcast_to(x, (axis_size, *x.shape)) for x, b in zip(args[:5], in_batched[:5])]
        return flat_fn(*arrays, *args[5:], slots=axis_size), True

    return run


def _chunked_tangent_rule(chunk_map, rate, exps_tuple, n_chunks, n_active, on_activity=None, activity_only=False, chunk_map_up=None, exps_up=None, chunk_map_flat=None):
    """Tangent rule ``(*primals, *tangents) -> (map, tangent of the map)`` over chunks of steps side by side.

    A parameter reaches a chunk of steps in two ways: directly, through the step sizes and field
    coefficients of that chunk, and through the chief ray the chunk starts from. Few parameters act
    directly on any one chunk. Under ``vmap`` over tangents (``jacfwd``) each chunk therefore carries
    only the ``n_active`` tangents that are non-zero there, chosen at run time, plus four directions
    for its starting chief ray, which all parameters share; the chunk maps and their tangents are then
    composed. If more than ``n_active`` parameters act on a chunk, the tangents are NaN.

    ``n_active`` may also be a tuple of reservations, one per chunk, in descending order: at run time
    the chunks are ranked by how many parameters act on them and the k-th busiest chunk carries the
    k-th reservation. Parameters usually act on a few chunks only (the lenses they belong to), so most
    chunks can carry none; chunks with equal reservations are integrated together. The arithmetic per
    carried tangent is that of the uniform form, and a chunk with more acting parameters than its
    reservation again makes the tangents NaN.

    ``on_activity`` (optional callable): called at run time, through ``jax.debug.callback``, with the
    number of steps and the per-chunk counts of directly acting parameters, to size the reservations.
    ``activity_only``: report those counts and return zeros for the map and its tangents, without
    integrating anything (a cheap call made only to size the reservations).

    ``chunk_map(chiefs, h, sc, seed_scales)`` integrates a run of steps and returns ``(B, terms, 4)``.
    ``chunk_map_up`` (optional, with its exponents ``exps_up``): the same one order higher; the chunk maps
    and their chief sensitivities are then taken from it (see ``_CHIEF_ORDER_UP``) and the tangent
    integration carries the acting parameters only.
    ``chunk_map_flat`` (optional; with ``chunk_map_up`` and a tuple ``n_active``): the tangents of the chunk
    maps in the flat layout, ``(chiefs, h, sc, dh, dsc, pos, seed_scales) -> (pairs, B, terms, 4)`` (see
    ``map_via_stage_kernels_flat``): every (chunk, carried tangent) pair of the reservations in one batch,
    each chunk's values integrated once, instead of one copy of the chunk integration per distinct
    reservation. The same tangents per pair.
    """
    up = chunk_map_up is not None
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)

    def all_tangents(chiefs, h_all, sc_all, scales, d_chiefs, dh_all, dsc_all, d_scales):
        n_tan, n_st, n_cf = dh_all.shape[0], h_all.shape[0], sc_all.shape[-1]
        n_ch = min(n_chunks, n_st)
        chunk_len = -(-n_st // n_ch)
        extra = n_ch * chunk_len - n_st  # padded with zero-length steps, which leave the rays alone
        m = n_tan if isinstance(n_active, tuple) else min(n_active, n_tan)
        k_idx = np.arange(n_ch)

        def split_h(a):
            return jnp.pad(a, (0, extra)).reshape(n_ch, chunk_len)

        def split_sc(a, mode):
            return jnp.pad(a, ((0, extra), (0, 0), (0, 0)), mode=mode).reshape(n_ch, chunk_len, 6, n_cf)

        h_c, sc_c = split_h(h_all), split_sc(sc_all, "edge")
        dh_c = jax.vmap(split_h)(dh_all)  # (tangents, chunks, steps)
        dsc_c = jax.vmap(lambda a: split_sc(a, "constant"))(dsc_all)
        active = ((jnp.abs(dh_c).max(axis=2) > 0) | (jnp.abs(dsc_c).max(axis=(2, 3, 4)) > 0)).T  # (chunks, tangents)
        if on_activity is not None:
            jax.debug.callback(lambda counts, n=n_st: on_activity(n, np.asarray(counts)), jnp.sum(active, axis=1))

        def integrate():
            starts = _chief_trajectory(chiefs, h_all, sc_all, rate)[k_idx * chunk_len]
            n_cd = 0 if up else 4  # chief directions carried as tangents

            def per_chunk(c0, hh, ss, dhs, dscs):
                n_sel = dhs.shape[0]
                t_c = jnp.concatenate(
                    [jnp.broadcast_to(jnp.eye(4, dtype=c0.dtype)[:n_cd, None, :], (n_cd, *c0.shape)), jnp.zeros((n_sel, *c0.shape), c0.dtype)]
                )
                t_h = jnp.concatenate([jnp.zeros((n_cd, *hh.shape), hh.dtype), dhs])
                t_s = jnp.concatenate([jnp.zeros((n_cd, *ss.shape), ss.dtype), dscs])
                prim, tan = jax.vmap(
                    lambda a, b, c: jax.jvp(lambda x, y, z: chunk_map(x, y, z, cs), (c0, hh, ss), (a, b, c))
                )(t_c, t_h, t_s)
                return prim[0], tan[:n_cd], tan[n_cd:]

            def carry(ks, m_g):
                """Chunks ``ks`` (static count), each with the ``m_g`` acting tangents it carries."""
                chosen = jnp.argsort(~active[ks], axis=1, stable=True)[:, :m_g]  # active ones first
                chosen_active = jnp.take_along_axis(active[ks], chosen, axis=1)
                dh_sel = dh_c[chosen, ks[:, None]]  # (chunks, m_g, steps)
                dsc_sel = dsc_c[chosen, ks[:, None]]
                base_g, sens_g, d_sel = jax.vmap(per_chunk)(starts[ks], h_c[ks], sc_c[ks], dh_sel, dsc_sel)
                return base_g, sens_g, d_sel * chosen_active[:, :, None, None, None], chosen

            # base (chunks, B, terms, 4); its sensitivity to the starting chief ray (chunks, 4, B, terms, 4)
            # and to the chosen parameters, scattered into (chunks, tangents, B, terms, 4).
            if up:
                g_idx, g_fac = _chief_gather(exps_tuple, exps_up)
                maps_up = jax.vmap(lambda c0, hh, ss: chunk_map_up(c0, hh, ss, cs))(starts, h_c, sc_c)  # (chunks, B, terms_up, 4)
                base_up = maps_up[:, :, :len(exps_tuple), :]
                sens_up = jnp.moveaxis(maps_up[:, :, g_idx, :] * (jnp.asarray(g_fac) / cs[:, None])[None, None, :, :, None], 2, 1)
            if isinstance(n_active, tuple) and up and chunk_map_flat is not None:
                prof = np.minimum(np.resize(np.asarray(n_active, int), n_ch), n_tan)  # descending, one per chunk
                counts = jnp.sum(active, axis=1)
                rank = jnp.argsort(-counts, stable=True)  # chunk indices, busiest first
                overflow = jnp.any(counts[rank] > jnp.asarray(prof))
                n_k = int(np.count_nonzero(prof))
                base, sens = base_up, sens_up
                d_base = jnp.zeros((n_ch, n_tan, *base.shape[1:]), base.dtype)
                if n_k:
                    pos = np.repeat(np.arange(n_k), prof[:n_k]).astype(np.int32)  # pair -> rank position
                    slot = np.concatenate([np.arange(m) for m in prof[:n_k]])  # pair -> slot of its chunk
                    ks = rank[:n_k]
                    chosen = jnp.argsort(~active[ks], axis=1, stable=True)[:, :int(prof[0])]  # active ones first
                    chunk_p, tan_p = ks[pos], chosen[pos, slot]
                    d_sel = chunk_map_flat(starts[ks], h_c[ks], sc_c[ks], dh_c[tan_p, chunk_p], dsc_c[tan_p, chunk_p], jnp.asarray(pos), cs)
                    d_base = d_base.at[chunk_p, tan_p].add(d_sel * active[chunk_p, tan_p][:, None, None, None])
            elif isinstance(n_active, tuple):
                prof = np.minimum(np.resize(np.asarray(n_active, int), n_ch), n_tan)  # descending, one per chunk
                counts = jnp.sum(active, axis=1)
                rank = jnp.argsort(-counts, stable=True)  # chunk indices, busiest first
                overflow = jnp.any(counts[rank] > jnp.asarray(prof))
                parts = []
                for m_g in sorted(set(prof.tolist()), reverse=True):
                    ks = rank[np.flatnonzero(prof == m_g)]
                    if up and m_g == 0:
                        continue  # nothing to integrate: map and chief sensitivities come from the maps one order up
                    parts.append((ks, *carry(ks, int(m_g))))
                if up:
                    base, sens = base_up, sens_up
                    d_base = jnp.zeros((n_ch, n_tan, *base.shape[1:]), base.dtype)
                else:
                    b0, s0 = parts[0][1], parts[0][2]
                    base = jnp.zeros((n_ch, *b0.shape[1:]), b0.dtype)
                    sens = jnp.zeros((n_ch, *s0.shape[1:]), s0.dtype)
                    d_base = jnp.zeros((n_ch, n_tan, *b0.shape[1:]), b0.dtype)
                for ks, b_g, s_g, d_g, ch_g in parts:
                    if not up:
                        base, sens = base.at[ks].set(b_g), sens.at[ks].set(s_g)
                    if ch_g.shape[1]:
                        d_base = d_base.at[ks[:, None], ch_g].add(d_g)
            else:
                base, sens, d_sel, chosen = carry(jnp.asarray(k_idx), m)
                if up:
                    base, sens = base_up, sens_up
                overflow = jnp.max(jnp.sum(active, axis=1)) > m
                d_base = jnp.zeros((n_ch, n_tan, *base.shape[1:]), base.dtype).at[k_idx[:, None], chosen].add(d_sel)

            # The chief ray a chunk starts from is the end of the previous chunk (term 0 of its map).
            delta, d_maps = d_chiefs, []
            for k in range(n_ch):
                d_k = d_base[k] + jnp.einsum("jbtc,nbj->nbtc", sens[k], delta)
                d_maps.append(d_k)
                delta = d_k[:, :, 0, :]
            d_maps = jnp.stack(d_maps, axis=1)  # (tangents, chunks, B, terms, 4)

            if _COMPOSE_ROWS:
                prim, tan = _compose_maps_tangents(base, scales, d_maps, d_scales, exps_tuple)
                return prim, jnp.where(overflow, jnp.nan, tan)
            prim, tan = jax.vmap(
                lambda dm, dsca: jax.jvp(lambda mp, sca: _compose_maps(mp, sca, exps_tuple), (base, scales), (dm, dsca))
            )(d_maps, d_scales)
            return prim[0], jnp.where(overflow, jnp.nan, tan)

        if activity_only:
            # only the counts reported above: zeros of the shapes of the map and its tangents, nothing integrated
            return tuple(jnp.zeros(x.shape, x.dtype) for x in jax.eval_shape(integrate))
        return integrate()

    @jax.custom_batching.custom_vmap
    def rule(chiefs, h_all, sc_all, scales, d_chiefs, dh_all, dsc_all, d_scales):
        prim, tan = all_tangents(chiefs, h_all, sc_all, scales, d_chiefs[None], dh_all[None], dsc_all[None], d_scales[None])
        return prim, tan[0]

    @rule.def_vmap
    def rule_vmap(axis_size, in_batched, *args):
        if any(in_batched[:4]):
            # The primals are batched as well (not the jacfwd pattern): one tangent per element.
            out = jax.vmap(
                lambda *a: all_tangents(*a[:4], *(t[None] for t in a[4:])), in_axes=[0 if b else None for b in in_batched]
            )(*args)
            return (out[0], out[1][:, 0]), (True, True)
        tangents = [t if b else jnp.broadcast_to(t, (axis_size, *t.shape)) for t, b in zip(args[4:], in_batched[4:])]
        return all_tangents(*args[:4], *tangents), (False, True)

    return rule


# Value maps (no tangent_chunks, GPU kernels) in this many chunks of steps, read while tracing (None: one scan). The
# one-kernel integrator carries every (bundle, jet direction) pair through all steps: a serial chain as long as the
# section, in few one-warp programs. In chunks: the chief rays first (four components a step instead of the jets'
# 16), then every chunk's map around them side by side, then their composition (the tangent rule's primal path).
# Equal up to rounding. Derivatives of such a map are those of the one-scan map. Titan L3 saved calls (8 chunks,
# interleaved): lower value maps 2.35 -> 1.54 ms, lit-bundle call (its value scan heads the critical chain)
# 8.73 -> 7.77 ms; 4, 6, 12, 16, 32 chunks slower; within 5e-15 of the one-scan values relative to each output's
# largest entry. The default of em_multi_ray_map's ``value_chunks``.
_VALUE_CHUNKS: int | None = None


def _chunked_values(full_map, chunk_map, rate, exps_tuple, n_chunks):
    """``full_map(chiefs, h_all, sc_all, scales)`` evaluated in ``n_chunks`` chunks of steps (:data:`_VALUE_CHUNKS`);
    its derivative is ``full_map``'s."""
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)

    @jax.custom_jvp
    def values(chiefs, h_all, sc_all, scales):
        n_st = h_all.shape[0]
        n_ch = min(n_chunks, n_st)
        chunk_len = -(-n_st // n_ch)
        extra = n_ch * chunk_len - n_st  # zero-length steps, which leave the rays alone
        h_c = jnp.pad(h_all, (0, extra)).reshape(n_ch, chunk_len)
        sc_c = jnp.pad(sc_all, ((0, extra), (0, 0), (0, 0)), mode="edge").reshape(n_ch, chunk_len, *sc_all.shape[1:])
        starts = _chief_trajectory(chiefs, h_all, sc_all, rate)[np.arange(n_ch) * chunk_len]
        maps = jax.vmap(lambda c0, hh, ss: chunk_map(c0, hh, ss, cs))(starts, h_c, sc_c)
        return _compose_maps(maps, scales, exps_tuple)

    @values.defjvp
    def values_jvp(primals, tangents):
        return jax.jvp(full_map, primals, tangents)

    return values


def section_ray_map(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    object_half_width: float = 1.2e-6,
    half_angle: float = 12e-3,
    order: int = 5,
    steps_per_piece: int = 6,
    voltage: float = 200e3,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
) -> RayMap:
    """Build a :class:`~temgym_core.ray_map.RayMap` across ``[z_start, z_end]`` via single-ray ``jax.jet``."""
    require_x64("section_ray_map")
    dirs, pinvs, exps_tuple, _ = jet_basis(order=order)
    n_dirs = dirs.shape[0]
    eta_tm = eta_per_tesla_metre(voltage)
    scales = jnp.array([object_half_width, object_half_width, half_angle, half_angle], dtype=jnp.float64)

    lens_z_m = jnp.asarray(lens_z_m, dtype=jnp.float64)
    lens_hw_m = jnp.asarray(lens_hw_m, dtype=jnp.float64)
    lens_peak_T = jnp.asarray(lens_peak_T, dtype=jnp.float64)
    defl_z_m = jnp.asarray(defl_z_m, dtype=jnp.float64)
    defl_bxy_T = jnp.asarray(defl_bxy_T, dtype=jnp.float64)

    cutoffs = jnp.concatenate((lens_z_m - tail_cutoff * lens_hw_m, lens_z_m + tail_cutoff * lens_hw_m))
    offsets = jnp.array([-5.0, -2.0, -0.8, 0.0, 0.8, 2.0, 5.0])
    lens_knots = (lens_z_m[:, None] + offsets[None, :] * lens_hw_m[:, None]).ravel()

    if defl_z_m.shape[0] > 0:
        defl_offsets = jnp.array([-0.009, -0.004, 0.0, 0.004, 0.009])
        defl_knots = (defl_z_m[:, None] + defl_offsets[None, :]).ravel()
        last_defl_z = jnp.max(defl_z_m + deflector_length_m / 2.0 + 8.0 * deflector_fringe_m)
        raw_knots = jnp.concatenate((cutoffs, lens_knots, defl_knots))
    else:
        last_defl_z = jnp.asarray(z_start, dtype=jnp.float64)
        raw_knots = jnp.concatenate((cutoffs, lens_knots))

    last_field_z = jnp.maximum(jnp.max(lens_z_m + tail_cutoff * lens_hw_m), last_defl_z)
    z_active_end = jnp.clip(last_field_z, z_start, z_end)
    knots = jnp.sort(jnp.clip(raw_knots, z_start, z_active_end))
    ends = jnp.concatenate((jnp.asarray(z_start, dtype=jnp.float64)[None], knots))
    mid = 0.5 * (ends[:-1] + ends[1:])
    active = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]

    p_h = (ends[1:] - ends[:-1]) / steps_per_piece
    z0_flat = (ends[:-1, None] + jnp.arange(steps_per_piece)[None, :] * p_h[:, None]).ravel()
    h_flat = jnp.repeat(p_h, steps_per_piece)
    act_flat = jnp.repeat(active, steps_per_piece, axis=0)

    z_stages = z0_flat[:, None] + h_flat[:, None] * DP5_C[None, :]
    all_coeffs = jax.vmap(
        lambda zs, act: jax.vmap(
            lambda z: axial_magnetic_coeffs(
                z,
                lens_z_m,
                lens_hw_m,
                lens_peak_T,
                act,
                defl_z_m,
                defl_bxy_T,
                tail_cutoff=tail_cutoff,
                deflector_length_m=deflector_length_m,
                deflector_fringe_m=deflector_fringe_m,
            )
        )(zs)
    )(z_stages, act_flat)

    y0 = (
        jnp.zeros(4, dtype=jnp.float64),
        jnp.zeros((n_dirs, order, 4), dtype=jnp.float64).at[:, 0, :].set(jnp.asarray(dirs) * scales),
    )

    def step_fn(carry, xs):
        p0, d0 = carry
        h, sc = xs
        p_b = jnp.broadcast_to(p0, (n_dirs, 4))
        vals, d_outs = jet(
            lambda qb: _dp5_mag_step(qb, h, sc, eta_tm),
            (p_b,),
            (tuple(d0[:, k, :] for k in range(order)),),
            factorial_scaled=False,
        )
        return (vals[0], jnp.stack(d_outs, axis=1)), None

    (prim_mid, ders_mid), _ = jax.lax.scan(step_fn, y0, (h_flat, all_coeffs))
    drift_dist = z_end - z_active_end
    p_b = jnp.broadcast_to(prim_mid, (n_dirs, 4))
    v_end, d_end = jet(
        lambda qb: _free_drift_poly(qb, drift_dist),
        (p_b,),
        (tuple(ders_mid[:, k, :] for k in range(order)),),
        factorial_scaled=False,
    )
    prim_end, ders_end = v_end[0], jnp.stack(d_end, axis=1)
    coeffs4 = jnp.concatenate(
        [prim_end[None, :]] + [jnp.asarray(pinvs[n - 1]) @ ders_end[:, n - 1, :] for n in range(1, order + 1)],
        axis=0,
    )
    return RayMap(
        coefficients=jnp.pad(coeffs4, ((0, 0), (0, 1))),
        exponents=exps_tuple,
        object_half_width=object_half_width,
        half_angle=half_angle,
        voltage=voltage,
        frame_angle=0.0,
    )


def _em_knot_ends(
    z_start, z_end, lens_z_m, lens_hw_m, defl_z_m, e_steps, include_electrostatic: bool, tail_cutoff: float
):
    """Sorted piece boundaries ``ends`` (``n_pieces + 1``) of the graded integration mesh on ``[z_start, z_end]``."""
    cutoffs = jnp.concatenate((lens_z_m - tail_cutoff * lens_hw_m, lens_z_m + tail_cutoff * lens_hw_m))
    lens_offsets = jnp.array([-5.0, -2.0, -0.7, 0.0, 0.7, 2.0, 5.0])
    lens_knots = (lens_z_m[:, None] + lens_offsets[None, :] * lens_hw_m[:, None]).ravel()
    knot_parts = [cutoffs, lens_knots]

    if defl_z_m.shape[0] > 0:
        defl_offsets = jnp.array([-0.011, -0.004, 0.0, 0.004, 0.011])
        knot_parts.append((defl_z_m[:, None] + defl_offsets[None, :]).ravel())

    if include_electrostatic and e_steps is not None:
        e_arr = jnp.asarray(e_steps, dtype=jnp.float64)
        e_offsets = jnp.array([-6.0, -1.8, 0.0, 1.8, 6.0])
        knot_parts.append((e_arr[:, 0:1] + e_offsets[None, :] * e_arr[:, 1:2]).ravel())

    knots = jnp.sort(jnp.clip(jnp.concatenate(knot_parts), z_start, z_end))
    return jnp.concatenate(
        (jnp.asarray(z_start, dtype=jnp.float64)[None], knots, jnp.asarray(z_end, dtype=jnp.float64)[None])
    )


def _em_piece_steps(
    ends,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    e_steps,
    include_electrostatic: bool,
    steps_per_piece: int,
    tail_cutoff: float,
    deflector_length_m: float,
    deflector_fringe_m: float,
    drift_unenergised: bool,
    zero_runs: bool = False,
):
    """Integer steps each mesh piece needs: 0 if zero-length, 1 if exactly field-free, else ``steps_per_piece``.

    A field-free piece is a straight line in kinetic-slope coordinates, which one Runge-Kutta step
    integrates exactly. "Field-free" uses the same hard windows as :func:`axial_em_coeffs` (lens
    ``tail_cutoff``, deflector ``+- 8`` fringes, electrostatic ``+- k`` widths), tested on the whole piece.

    With ``zero_runs`` the first piece of every run of consecutive zero-length pieces gets one step (see
    ``pad_steps`` of :func:`em_multi_ray_map`).
    """
    lo, hi = ends[:-1, None], ends[1:, None]

    def overlaps(win_lo, win_hi):
        return (lo < win_hi[None, :]) & (hi > win_lo[None, :])

    lens_on = overlaps(lens_z_m - tail_cutoff * lens_hw_m, lens_z_m + tail_cutoff * lens_hw_m)
    if drift_unenergised:
        lens_on = lens_on & (lens_peak_T != 0.0)[None, :]
    has_field = jnp.any(lens_on, axis=1)
    if defl_z_m.shape[0] > 0:
        reach = deflector_length_m / 2.0 + 8.0 * deflector_fringe_m
        defl_on = overlaps(defl_z_m - reach, defl_z_m + reach)
        if drift_unenergised:
            defl_on = defl_on & jnp.any(defl_bxy_T != 0.0, axis=1)[None, :]
        has_field = has_field | jnp.any(defl_on, axis=1)
    if include_electrostatic and e_steps is not None:
        e_arr = jnp.asarray(e_steps, dtype=jnp.float64)
        reach = e_arr[:, 3] * e_arr[:, 1]
        has_field = has_field | jnp.any(overlaps(e_arr[:, 0] - reach, e_arr[:, 0] + reach), axis=1)
    steps = jnp.where(ends[1:] > ends[:-1], jnp.where(has_field, steps_per_piece, 1), 0)
    if zero_runs:
        zero = ends[1:] <= ends[:-1]
        steps = jnp.where(zero & jnp.concatenate((jnp.ones(1, dtype=bool), ~zero[:-1])), 1, steps)
    return steps.astype(jnp.int32)


def em_step_budget(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps: jnp.ndarray | None = None,
    steps_per_piece: int = 8,
    include_electrostatic: bool = True,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
    drift_unenergised: bool = False,
    pad_steps: bool = False,
):
    """Number of integrator steps :func:`em_multi_ray_map` needs on ``[z_start, z_end]`` with no wasted steps.

    Passing this value (or the maximum over a batch of settings) as ``n_steps`` reproduces the default
    mesh exactly, minus its zero-length pieces and with field-free pieces taken in a single step.
    Returns a scalar integer array, so it can be ``vmap``-ed over settings; convert with ``int(...)``
    outside ``jit`` because ``n_steps`` sets a static loop length. With ``pad_steps`` it counts the
    steps of ``pad_steps=True`` in :func:`em_multi_ray_map` (one more per run of zero-length pieces):
    any ``n_steps`` at least this value then works.
    """
    lens_z_m = jnp.asarray(lens_z_m, dtype=jnp.float64)
    lens_hw_m = jnp.asarray(lens_hw_m, dtype=jnp.float64)
    lens_peak_T = jnp.asarray(lens_peak_T, dtype=jnp.float64)
    defl_z_m = jnp.asarray(defl_z_m, dtype=jnp.float64)
    defl_bxy_T = jnp.asarray(defl_bxy_T, dtype=jnp.float64)
    ends = _em_knot_ends(z_start, z_end, lens_z_m, lens_hw_m, defl_z_m, e_steps, include_electrostatic, tail_cutoff)
    return jnp.sum(
        _em_piece_steps(
            ends, lens_z_m, lens_hw_m, lens_peak_T, defl_z_m, defl_bxy_T, e_steps, include_electrostatic,
            steps_per_piece, tail_cutoff, deflector_length_m, deflector_fringe_m, drift_unenergised, pad_steps,
        )
    )


def em_multi_ray_map(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    y0_chiefs,
    *,
    e_steps: jnp.ndarray | None = None,
    phi0_V: float = 0.0,
    voltage_V: float = 200e3,
    object_half_width: float = 1.2e-6,
    half_angle: float = 3e-3,
    order: int = 3,
    steps_per_piece: int = 8,
    include_electrostatic: bool = True,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
    n_steps: int | None = None,
    drift_unenergised: bool = False,
    n_dirs: int | None = None,
    compose_steps: bool = False,
    tangent_chunks: tuple[int, int] | None = None,
    pad_steps: bool = False,
    contract_lens: bool = False,
    chief_order_up: str | None = None,
    tangent_layout: str = "levels",
    value_chunks: int | None = None,
) -> jnp.ndarray:
    """Expand ``B`` chief rays ``y0_chiefs`` (shape ``(B, 4)``) across ``[z_start, z_end]`` simultaneously.

    All ``B`` bundles and ``n_dirs`` Taylor-jet directions share one axial field evaluation per
    Dormand-Prince RK5 stage. Returns polynomial coefficient tensor of shape ``(B, N_terms, 4)`` in
    kinetic-slope coordinates ``(x, y, dx/dz, dy/dz)``.

    Parameters
    ----------
    n_steps : int, optional
        Static total number of integrator steps. ``None`` (default) takes ``steps_per_piece`` steps on
        every mesh piece, including the zero-length pieces left by knots clipped to the interval. With
        a value, steps go only where they are needed: none on zero-length pieces, one on field-free
        pieces, ``steps_per_piece`` elsewhere. If ``n_steps`` equals :func:`em_step_budget` the default
        mesh is reproduced without the wasted steps. Other values scale the number of steps per piece
        proportionally (rounded to whole steps, so steps still end on the mesh knots): more steps
        than the budget refine the mesh, fewer coarsen it. The interval is always covered in full.
        With ``pad_steps`` it is an upper bound instead; see there.
    pad_steps : bool
        Only with ``n_steps``. Take exactly the steps of the default mesh that do something, plus one
        zero-length step per run of zero-length pieces, which carries their length tangent where a knot
        ties with an interval end (:func:`em_step_budget` with ``pad_steps=True`` counts them), and fill
        the rest of the ``n_steps`` with zero-length steps, which change neither the map nor its
        derivatives. Any ``n_steps`` at least that budget then gives the default mesh's map and
        derivatives up to rounding, so one static value serves a whole batch of settings whose budgets
        differ, for example under ``vmap``. A setting whose budget exceeds ``n_steps`` gets NaN.
    drift_unenergised : bool
        Only with ``n_steps``. Also treat lenses with ``lens_peak_T == 0`` and deflectors with zero
        field as absent when deciding which pieces are field-free. Their fields are exactly zero, but
        a derivative with respect to the peak field of such an element is then integrated on the
        single-step drift mesh and can be wrong at the percent level, so leave this off when
        differentiating through an excitation at zero.
    n_dirs : int, optional
        Number of Taylor-jet directions the map is recovered from. By default :func:`jet_basis`
        oversamples (28 directions for the 20 third-degree monomials) and fits by least squares.
        Any value down to ``comb(order + 3, 3)``, where the fit is exactly determined, gives the same
        map up to rounding at proportionally lower cost; the recovery matrices are then somewhat worse
        conditioned (about 4e2 instead of 4e1 at order 3 with the minimum of 20).
    compose_steps : bool
        Build the map as the composition of the Taylor maps of the individual steps instead of carrying
        the Taylor terms through the steps one after the other. Only the chief rays are then integrated
        step by step; the step maps are expanded for all steps at once and composed by a tree of matrix
        products. Same map up to rounding (agreement to about 1e-12 of the largest coefficient
        measured). Applies to values where the Pallas GPU backend is available and is ignored
        elsewhere; derivatives integrate step by step (see ``tangent_chunks``). The default takes a time that hardly depends
        on the number of bundles, whereas the work here grows with bundles times steps, including any
        batch added by an outer ``vmap``, which this function cannot see. So it is for long
        integrations of few bundles; measure before using it on many.
    tangent_chunks : (int, int) or (int, tuple of int), optional
        ``(n_chunks, n_active)``: how first derivatives are taken. By default every tangent is carried
        through all steps one after the other. With this the steps are split into ``n_chunks`` chunks
        that are integrated side by side and whose maps are then composed. A parameter acts on a chunk
        directly, through the step sizes and field coefficients there, or through the chief ray the
        chunk starts from; under ``jacfwd`` each chunk carries only the ``n_active`` tangents that act
        on it directly (chosen at run time) plus four chief-ray directions shared by all parameters.
        The derivatives agree with the default to rounding (about 1e-12 of the largest entry measured).
        **If more than** ``n_active`` **parameters act on one chunk the derivatives are NaN**, never
        silently wrong: raise ``n_active`` or ``n_chunks`` then. More chunks shorten the chain of
        steps and need fewer active tangents each, but multiply the work per step; what is fastest
        depends on the column and the batch, so measure. First derivatives in forward mode only.
        Where the Pallas GPU backend works and ``order`` is 1, each chunk's tangents are integrated in
        one kernel (one thread per chunk, tangent, bundle and jet direction); at higher orders in the
        step loop with one kernel per Runge-Kutta stage, and without that backend in the step loop of
        XLA operations. All give the same numbers up to rounding.
        ``n_active`` may be a descending tuple with one reservation per chunk (0 allowed): the chunk
        with the k-th most acting parameters, ranked at run time, carries the k-th reservation. When
        parameters act on a few chunks only (the region of the elements they belong to), most chunks
        then carry no parameter tangents at all; the NaN rule applies chunk by chunk. An optional third
        element ``on_activity(n_steps, counts)`` is called at run time with the per-chunk counts of
        acting parameters (one call per integration and batch element), to choose the reservations.
        A fourth element ``True`` (with ``on_activity``) makes the call only report those counts: under
        ``jvp`` the map and its derivatives are then zeros and nothing is integrated.
    contract_lens : bool
        Forward-mode derivatives of the field coefficients' sums over the lenses by contracting per-lens
        partial derivatives, formed once per point, with the tangents, instead of evaluating every lens's
        terms again for each tangent. The same map; derivatives agree to rounding. Pays off with many
        tangents (on the Titan lower column, Jacobian calls with 38-80 tangents ran 3-8 % faster) and costs
        with few (18 tangents: 4-6 % slower), so measure. No effect on undifferentiated calls.
    chief_order_up : {"kernel", "stages", "off"}, optional
        With ``tangent_chunks``: take each chunk's map and its sensitivity to the chunk's starting chief ray
        from the chunk's map one order higher (``"kernel"``: integrated by the one-kernel integrator,
        ``"stages"``: by the stage kernels) instead of four chief-ray tangents per chunk; see
        ``_CHIEF_ORDER_UP``, whose value applies when this is ``None``. Derivatives agree to rounding.
    tangent_layout : {"levels", "flat"}, optional
        With ``tangent_chunks`` per-chunk reservations (a tuple), chief sensitivities from the maps one order
        higher (``chief_order_up``) and the GPU kernels: ``"flat"`` integrates every (chunk, carried tangent)
        pair as one batch — one tangent kernel per Runge-Kutta stage for all of them (stage kernels), or one
        kernel for all of them (the one-kernel integrator, orders up to ``_TANGENT_KERNEL_MAX_ORDER``) —
        instead of one copy of the chunk integration per distinct reservation (``"levels"``). The same
        tangents; ignored where it does not apply.
    value_chunks : int, optional
        Without ``tangent_chunks`` and with the GPU kernels: the map in this many chunks of steps (the chief
        rays first, then every chunk's map around them side by side, then their composition) instead of one
        scan through all steps; equal up to rounding, derivatives those of the one-scan map. ``None``:
        :data:`_VALUE_CHUNKS`. Ignored with ``compose_steps``.
    """
    require_x64("em_multi_ray_map")
    if tangent_layout not in ("levels", "flat"):
        raise ValueError(f"tangent_layout={tangent_layout!r} must be 'levels' or 'flat'")
    if pad_steps and n_steps is None:
        raise ValueError("pad_steps needs n_steps (the static number of steps, at least the step budget)")
    if tangent_chunks is not None:
        ok = len(tangent_chunks) in (2, 3, 4) and int(tangent_chunks[0]) >= 1
        ok = ok and (len(tangent_chunks) == 2 or tangent_chunks[2] is None or callable(tangent_chunks[2]))
        ok = ok and (len(tangent_chunks) < 4 or (isinstance(tangent_chunks[3], bool) and (not tangent_chunks[3] or callable(tangent_chunks[2]))))
        n_act = tangent_chunks[1] if ok else None
        if isinstance(n_act, tuple):
            ok = len(n_act) > 0 and all(int(a) >= 0 for a in n_act) and list(n_act) == sorted(n_act, reverse=True)
        elif ok:
            ok = int(n_act) >= 1
        if not ok:
            raise ValueError(
                f"tangent_chunks={tangent_chunks!r} must be (n_chunks, n_active[, on_activity[, activity_only]]) with n_chunks >= 1 and "
                "n_active >= 1, or n_active a descending tuple of reservations >= 0 (one per chunk)"
            )
    if n_dirs is not None and n_dirs < math.comb(order + 3, 3):
        raise ValueError(f"n_dirs={n_dirs} is below the {math.comb(order + 3, 3)} needed at order {order}")
    dirs, pinvs, exps_tuple, _ = jet_basis(order=order, n_dirs=n_dirs)
    n_dirs = dirs.shape[0]
    y0_arr = jnp.asarray(y0_chiefs, dtype=jnp.float64)
    n_bundles = y0_arr.shape[0]
    scales = jnp.array([object_half_width, object_half_width, half_angle, half_angle], dtype=jnp.float64)

    lens_z_m = jnp.asarray(lens_z_m, dtype=jnp.float64)
    lens_hw_m = jnp.asarray(lens_hw_m, dtype=jnp.float64)
    lens_peak_T = jnp.asarray(lens_peak_T, dtype=jnp.float64)
    defl_z_m = jnp.asarray(defl_z_m, dtype=jnp.float64)
    defl_bxy_T = jnp.asarray(defl_bxy_T, dtype=jnp.float64)

    ends = _em_knot_ends(z_start, z_end, lens_z_m, lens_hw_m, defl_z_m, e_steps, include_electrostatic, tail_cutoff)
    pad = None  # (n_steps,) bool: zero-length padding steps of ``pad_steps``
    if n_steps is None:
        mid = 0.5 * (ends[:-1] + ends[1:])
        active = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]
        p_h = (ends[1:] - ends[:-1]) / steps_per_piece
        z0_flat = (ends[:-1, None] + jnp.arange(steps_per_piece)[None, :] * p_h[:, None]).ravel()
        h_flat = jnp.repeat(p_h, steps_per_piece)
        act_flat = jnp.repeat(active, steps_per_piece, axis=0)
    elif pad_steps:
        # The default mesh, step for step, without its no-op steps: a piece the field reaches gets its
        # ``steps_per_piece`` steps exactly as above, a field-free piece one step (exact for a straight
        # line). A zero-length piece changes no value, but its length can still have a tangent: where a
        # knot ties with an interval end, ``jnp.clip`` gives it the mean of both tangents, and the default
        # mesh then adds ``d(length) * rate`` there. Each run of consecutive zero-length pieces (all at
        # one point) therefore takes one step of zero length, from the run's first knot to its last, which
        # adds the same. The remaining steps up to ``n_steps`` have zero length at ``z_end``.
        want = _em_piece_steps(
            ends, lens_z_m, lens_hw_m, lens_peak_T, defl_z_m, defl_bxy_T, e_steps, include_electrostatic,
            steps_per_piece, tail_cutoff, deflector_length_m, deflector_fringe_m, drift_unenergised, True,
        )
        n_total = int(n_steps)
        n_pc = want.shape[0]
        mid = 0.5 * (ends[:-1] + ends[1:])
        active = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]
        cum = jnp.concatenate((jnp.zeros(1, dtype=jnp.int64), jnp.cumsum(want.astype(jnp.int64))))
        s_idx = jnp.arange(n_total, dtype=jnp.int64)
        # scan_unrolled (here and below): the binary search as straight-line code; the default is a while loop on the
        # GPU (~7 dependent iterations, each relaunched). Same indices. Saved calls: lower Jacobian 6.90 -> 6.52 ms,
        # lit and upper unchanged; compare_all (every step against every knot) cost the batched lit call +1.3 ms.
        piece = jnp.clip(jnp.searchsorted(cum, s_idx, side="right", method="scan_unrolled") - 1, 0, n_pc - 1)
        zero = ends[1:] <= ends[:-1]
        next_nonzero = jax.lax.cummin(jnp.where(zero, n_pc, jnp.arange(n_pc)), reverse=True)
        piece_end = jnp.where(zero, ends[next_nonzero], ends[1:])  # a zero-length run ends at its last knot
        p_h = (piece_end - ends[:-1]) / jnp.where(want == steps_per_piece, steps_per_piece, 1)
        pad = s_idx >= cum[-1]
        z0_flat = jnp.where(pad, ends[-1], ends[piece] + (s_idx - cum[piece]) * p_h[piece])
        # A setting that needs more steps than n_steps gets NaN rather than a truncated integration.
        h_flat = jnp.where(cum[-1] > n_total, jnp.nan, jnp.where(pad, 0.0, p_h[piece]))
        act_flat = active[piece]
    else:
        # Spend a static budget of n_steps where the mesh needs them. Each piece gets a whole number of
        # equal steps (cumulative rounding of its share of the budget, in integer arithmetic), so steps
        # always end on the knots: lens cut-offs switch the field off discontinuously in its higher
        # axial derivatives, and a step straddling one costs orders of magnitude in accuracy.
        want = _em_piece_steps(
            ends, lens_z_m, lens_hw_m, lens_peak_T, defl_z_m, defl_bxy_T, e_steps, include_electrostatic,
            steps_per_piece, tail_cutoff, deflector_length_m, deflector_fringe_m, drift_unenergised,
        )
        n_total = int(n_steps)
        cum_want = jnp.concatenate((jnp.zeros(1, dtype=jnp.int64), jnp.cumsum(want.astype(jnp.int64))))
        total = cum_want[-1]
        cum = (cum_want * n_total + total // 2) // jnp.maximum(total, 1)
        s_idx = jnp.arange(n_total + 1, dtype=jnp.int64)
        piece = jnp.clip(jnp.searchsorted(cum, s_idx, side="right", method="scan_unrolled") - 1, 0, want.shape[0] - 1)
        in_piece = jnp.maximum(cum[piece + 1] - cum[piece], 1)
        frac = jnp.clip((s_idx - cum[piece]).astype(jnp.float64) / in_piece.astype(jnp.float64), 0.0, 1.0)
        # Skipped pieces are absorbed by their neighbours. Pinning both end nodes to the interval ends
        # matters for derivatives: a clipped knot has the same value as the interval end it was clipped
        # to but not the same tangent with respect to the element positions.
        nodes = (ends[piece] + frac * (ends[piece + 1] - ends[piece])).at[0].set(ends[0]).at[-1].set(ends[-1])
        z0_flat = nodes[:-1]
        h_flat = nodes[1:] - nodes[:-1]
        mid = 0.5 * (nodes[:-1] + nodes[1:])
        act_flat = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]

    # On GPU the scan carry is struct-of-arrays (4 chief components (B,), 4 x order Taylor terms
    # (B, n_dirs)): XLA then fuses a step into about half as many kernels. On CPU the same layout makes
    # XLA's fusion and simplifier passes blow up at compile time, so the array-of-structs carry is kept.
    soa = jax.default_backend() != "cpu"
    uniform_potential = not (include_electrostatic and e_steps is not None)
    rate_soa = _slope_rate_mag_soa if uniform_potential else _slope_rate_em_soa

    def stage_coeffs(z0_s, h, act):
        return jax.vmap(
            lambda z: _axial_em_coeff_parts(
                z,
                lens_z_m,
                lens_hw_m,
                lens_peak_T,
                act,
                defl_z_m,
                defl_bxy_T,
                e_steps=e_steps,
                phi0_V=phi0_V,
                voltage_V=voltage_V,
                include_electrostatic=include_electrostatic,
                tail_cutoff=tail_cutoff,
                deflector_length_m=deflector_length_m,
                deflector_fringe_m=deflector_fringe_m,
                contract_lens=contract_lens,
            )
        )(z0_s + h * DP5_C)

    # The axial field does not depend on the ray state: evaluate the (n_steps, 6 stages, 11) table for
    # every step in one batched pass instead of as several small kernels inside each loop iteration.
    parts = jax.vmap(stage_coeffs)(z0_flat, h_flat, act_flat)  # 11 arrays (n_steps, 6)
    if _SPLIT_COEFF_TABLE:
        # Materialise the 11 coefficients separately, then interleave them. Built in one fusion, the table
        # (and, under jacfwd, its tangent for every parameter) puts 11 different expressions on adjacent
        # threads, which a GPU warp runs one after another (Nsight Compute: ~4 of 32 threads active, 6-9 ms
        # per Jacobian call for tables of a few hundred MB); separately each is one expression per thread
        # and the interleaving is a copy. The values are the same.
        parts = jax.lax.optimization_barrier(parts)
    sc_flat = jnp.stack(parts, axis=-1)
    if pad is not None:
        # Padding steps have zero length, so their coefficients never act; without tangents they are
        # not counted as parameters acting on a chunk by ``tangent_chunks`` either.
        sc_flat = jnp.where(pad[:, None, None], jax.lax.stop_gradient(sc_flat), sc_flat)

    # Values come from hand-written kernels where the Pallas GPU backend works; the CPU and any other
    # backend use the loop. Derivatives use the loop, or the chunked rule with ``tangent_chunks``, whose
    # chunks are differentiated by the integrator's tangent kernel where the kernels work.
    kernels = soa and _plgpu is not None and gpu_kernel_available()

    def order_maps(order, dirs, pinvs, exps_tuple):
        """The ray-map functions at one jet ``order``, with that order's directions and recovery matrices."""
        n_dirs = dirs.shape[0]
        dirs_j = jnp.asarray(dirs)

        def initial_state(chiefs, scales):
            if soa:
                zeros = jnp.zeros((n_bundles, n_dirs), dtype=jnp.float64)
                p_init = tuple(jnp.broadcast_to(chiefs[:, c, None], (n_bundles, n_dirs)) for c in range(4))
                d_init = tuple(
                    tuple(zeros + dirs_j[None, :, c] * scales[c] if k == 0 else zeros for k in range(order))
                    for c in range(4)
                )
                return p_init, d_init
            d_init = (
                jnp.zeros((n_bundles, n_dirs, order, 4), dtype=jnp.float64)
                .at[:, :, 0, :]
                .set(dirs_j[None, :, :] * scales[None, None, :])
            )
            return chiefs, d_init

        def step_fn(carry, xs):
            p0, d0 = carry
            h, sc = xs
            if soa:
                # The reference ray is carried already broadcast over the jet directions: slicing it back to
                # (B,) each step costs extra kernels and carry copies, and the loop is bound by kernel count.
                vals, d_outs = jet(
                    lambda x, y, xp, yp: _dp5_em_step_soa((x, y, xp, yp), h, sc, rate_soa),
                    p0,
                    tuple(tuple(dc) for dc in d0),
                    factorial_scaled=False,
                )
                return (tuple(vals), tuple(tuple(dc) for dc in d_outs)), None
            p_b = jnp.broadcast_to(p0[:, None, :], (n_bundles, n_dirs, 4)).reshape(n_bundles * n_dirs, 4)
            d_flat = d0.reshape(n_bundles * n_dirs, order, 4)
            vals, d_outs = jet(
                lambda qb: _dp5_em_step(qb, h, sc),
                (p_b,),
                (tuple(d_flat[:, k, :] for k in range(order)),),
                factorial_scaled=False,
            )
            p_next = vals.reshape(n_bundles, n_dirs, 4)[:, 0, :]
            d_next = jnp.stack(d_outs, axis=1).reshape(n_bundles, n_dirs, order, 4)
            return (p_next, d_next), None

        def integrate_scan(y_init, h_all, sc_all):
            with _cheap_jet_rules():
                return jax.lax.scan(step_fn, y_init, (h_all, sc_all))[0]

        def coefficients(state_end):
            prim_end, ders_end = state_end
            if soa:
                prim_end = jnp.stack([pc[:, 0] for pc in prim_end], axis=-1)
                ders_end = jnp.stack([jnp.stack(dc, axis=-1) for dc in ders_end], axis=-1)
            return jnp.concatenate(
                [prim_end[:, None, :]]
                + [
                    jnp.einsum("md,bdj->bmj", jnp.asarray(pinvs[n - 1]), ders_end[:, :, n - 1, :])
                    for n in range(1, order + 1)
                ],
                axis=1,
            )


        def map_via_loop(chiefs, h_all, sc_all, scales_a):
            return coefficients(integrate_scan(initial_state(chiefs, scales_a), h_all, sc_all))

        def map_via_kernels(chiefs, h_all, sc_all, scales_a):
            if compose_steps:
                return _map_by_composition(rate_soa, order, dirs_j, pinvs, exps_tuple, chiefs, h_all, sc_all, scales_a)
            state = initial_state(chiefs, scales_a)
            return coefficients(_integrate_in_one_kernel(integrate_scan, state, h_all, sc_all, rate_soa, order))

        def map_via_one_kernel(chiefs, h_all, sc_all, scales_a):
            state = initial_state(chiefs, scales_a)
            return coefficients(_integrate_in_one_kernel(integrate_scan, state, h_all, sc_all, rate_soa, order))

        def map_via_tangent_kernel(chiefs, h_all, sc_all, scales_a):
            state = initial_state(chiefs, scales_a)
            return coefficients(_integrate_in_one_kernel(integrate_scan, state, h_all, sc_all, rate_soa, order, tangent_kernel=True))

        def map_via_tangent_kernel_flat(chiefs, h_all, sc_all, dh_all, dsc_all, pos, scales_a):
            """Tangents of map_via_tangent_kernel in the flat layout (arguments as map_via_stage_kernels_flat)."""
            tile = 32
            n_el = n_bundles * n_dirs
            n_pad = -(-n_el // tile) * tile

            def pack(c0):
                p_init, d_init = initial_state(c0, scales_a)
                st = jnp.stack([pc.reshape(-1) for pc in p_init] + [dk.reshape(-1) for dc in d_init for dk in dc], axis=1)
                return jnp.pad(st, ((0, n_pad - n_el), (0, 0)))

            k, r = chiefs.shape[0], dh_all.shape[0]
            tan = _one_kernel_tangents_flat(jax.vmap(pack)(chiefs), h_all, sc_all.reshape(k, -1), dh_all, dsc_all.reshape(r, -1), pos, rate_soa, order, tile)

            def coef_one(flat):
                prim = tuple(flat[:, c].reshape(n_bundles, n_dirs) for c in range(4))
                ders = tuple(tuple(flat[:, 4 + c * order + kk].reshape(n_bundles, n_dirs) for kk in range(order)) for c in range(4))
                return coefficients((prim, ders))
            return jax.vmap(coef_one)(tan[:, :n_el])
        map_via_tangent_kernel.flat = map_via_tangent_kernel_flat

        def map_via_stage_kernels(chiefs, h_all, sc_all, scales_a):
            # map_via_loop with one kernel per stage; the state is packed, and padded to the kernels' tile,
            # once per run of steps instead of once per stage
            tile = 32
            stage = _stage_kernels(rate_soa, order, sc_all.shape[-1], tile)
            p_init, d_init = initial_state(chiefs, scales_a)
            n_el = n_bundles * n_dirs
            n_pad = -(-n_el // tile) * tile
            rows = [p_init[c].reshape(-1) for c in range(4)] + [d_init[c][k].reshape(-1) for c in range(4) for k in range(order)]
            packed = jnp.pad(jnp.stack(rows), ((0, 0), (0, n_pad - n_el)))
            step_end = _STAGE_STEP_END and (_STAGE_STEP_END_MAG or rate_soa is not _slope_rate_mag_soa)
            packed = jax.lax.scan(lambda q, xs: (_dp5_step_packed(q, *xs, stage, step_end), None), packed, (h_all, sc_all))[0]
            out = packed[:, :n_el].reshape(-1, n_bundles, n_dirs)
            prim = tuple(out[c] for c in range(4))
            ders = tuple(tuple(out[4 + c * order + k] for k in range(order)) for c in range(4))
            return coefficients((prim, ders))

        def map_via_stage_kernels_flat(chiefs, h_all, sc_all, dh_all, dsc_all, pos, scales_a, slots=None):
            """Tangents of map_via_stage_kernels in the flat layout: chunks ``chiefs`` ``(K, B, 4)``, ``h_all``
            ``(K, steps)``, ``sc_all`` ``(K, steps, 6, n_coef)``; pairs ``dh_all`` ``(R, steps)``, ``dsc_all``
            ``(R, steps, 6, n_coef)``, pair ``r`` of chunk ``pos[r]``, its starting ray's tangent zero. Returns the
            pairs' map tangents ``(R, B, terms, 4)`` (``coefficients`` is linear in the state).

            ``slots``: the first five arguments (and the result) carry a leading axis of that many independent
            runs (a ``vmap`` over them, :func:`_flat_slot_packing`), whose elements share one element axis of the
            kernels, packed one after the other, instead of each run's elements padded to whole tiles."""
            tile = 32
            n_el = n_bundles * n_dirs
            n_sl = 1 if slots is None else slots
            if slots is None:
                chiefs, h_all, sc_all, dh_all, dsc_all = (x[None] for x in (chiefs, h_all, sc_all, dh_all, dsc_all))
            n_tot = n_sl * n_el
            n_pad = -(-n_tot // tile) * tile
            value, tangent = _stage_kernels(rate_soa, order, sc_all.shape[-1], tile, flat=True, packed=None if slots is None else (n_sl, n_el))

            def pack(c0):
                p_init, d_init = initial_state(c0, scales_a)
                rows = [p_init[c].reshape(-1) for c in range(4)] + [d_init[c][k].reshape(-1) for c in range(4) for k in range(order)]
                return jnp.stack(rows)

            k_n, r_n = h_all.shape[1], dh_all.shape[1]
            q0 = jnp.moveaxis(jax.vmap(jax.vmap(pack))(chiefs), 0, 2).reshape(k_n, -1, n_tot)  # (K, comps, slots * n_el)
            q0 = jnp.pad(q0, ((0, 0), (0, 0), (0, n_pad - n_tot)))
            dq0 = jnp.zeros((r_n, *q0.shape[1:]), q0.dtype)
            step_end = _STAGE_STEP_END and (_STAGE_STEP_END_MAG or rate_soa is not _slope_rate_mag_soa)
            # rows slot-major: (slot, chunk) and (slot, pair)
            h_f, sc_f = h_all.reshape(n_sl * k_n, -1), sc_all.reshape(n_sl * k_n, -1)
            dh_f, dsc_f = dh_all.reshape(n_sl * r_n, -1), dsc_all.reshape(n_sl * r_n, -1)

            def step(carry, _):
                q, dq, i = carry
                q, dq = _dp5_step_packed_flat(q, dq, i, h_f, sc_f, dh_f, dsc_f, pos, value, tangent, step_end)
                return (q, dq, i + 1), None

            init = (q0, dq0, jnp.zeros((1,), jnp.int32))
            _, dq, _ = jax.lax.scan(step, init, None, length=h_all.shape[2], unroll=_FLAT_SCAN_UNROLL)[0]
            out = jnp.moveaxis(dq[:, :, :n_tot].reshape(r_n, -1, n_sl, n_bundles, n_dirs), 2, 0)  # (slots, R, comps, B, D)

            def coef_one(o):
                prim = tuple(o[c] for c in range(4))
                ders = tuple(tuple(o[4 + c * order + k] for k in range(order)) for c in range(4))
                return coefficients((prim, ders))
            out = jax.vmap(jax.vmap(coef_one))(out)
            return out[0] if slots is None else out

        n_el_flat = n_bundles * n_dirs
        idle = (-n_el_flat % 32) / (n_el_flat + (-n_el_flat % 32))  # lanes a run alone leaves idle in its tiles
        map_via_stage_kernels.flat = _flat_slot_packing(
            map_via_stage_kernels_flat,
            lambda: (_PACK_SLOTS and idle >= _PACK_SLOTS_MIN_IDLE and _STAGE_STEP_END
                     and (_STAGE_STEP_END_MAG or rate_soa is not _slope_rate_mag_soa)),
        )
        return map_via_loop, map_via_kernels, map_via_tangent_kernel, map_via_stage_kernels, map_via_one_kernel

    map_via_loop, map_via_kernels, map_via_tangent_kernel, map_via_stage_kernels, map_via_one_kernel = order_maps(order, dirs, pinvs, exps_tuple)

    if tangent_chunks is None and not (kernels and compose_steps):
        if kernels:
            n_vc = _VALUE_CHUNKS if value_chunks is None else value_chunks
            if n_vc:
                return _chunked_values(map_via_kernels, map_via_one_kernel, rate_soa, exps_tuple, n_vc)(y0_arr, h_flat, sc_flat, scales)
            return map_via_kernels(y0_arr, h_flat, sc_flat, scales)  # has its own tangent rule (the loop)
        return map_via_loop(y0_arr, h_flat, sc_flat, scales)

    if tangent_chunks is None:
        tangent_rule = partial(_jvp_flat, map_via_loop)
    else:
        if kernels and _TANGENT_KERNEL and order <= _TANGENT_KERNEL_MAX_ORDER:
            chunk_map = map_via_tangent_kernel
        elif kernels and soa and _STAGE_KERNELS:
            chunk_map = map_via_stage_kernels
        else:
            chunk_map = map_via_loop
        up_kw = {}
        chief_mode = _CHIEF_ORDER_UP if chief_order_up is None else (None if chief_order_up == "off" else chief_order_up)
        if chief_mode not in (None, "kernel", "stages"):
            raise ValueError(f"chief_order_up={chief_order_up!r} must be 'kernel', 'stages', 'off' or None")
        if chief_mode is not None:
            dirs_u, pinvs_u, exps_u, _ = jet_basis(order=order + 1)
            loop_u, _, _, stages_u, one_u = order_maps(order + 1, dirs_u, pinvs_u, exps_u)
            if kernels and chief_mode == "stages" and _STAGE_KERNELS:
                up_kw = {"chunk_map_up": stages_u, "exps_up": exps_u}
            else:
                up_kw = {"chunk_map_up": one_u if kernels else loop_u, "exps_up": exps_u}
            if tangent_layout == "flat" and chunk_map in (map_via_stage_kernels, map_via_tangent_kernel):
                up_kw["chunk_map_flat"] = chunk_map.flat
        tangent_rule = _chunked_tangent_rule(chunk_map, rate_soa, exps_tuple, *tangent_chunks, **up_kw)

    @jax.custom_jvp
    def ray_map(chiefs, h_all, sc_all, scales_a):
        return (map_via_kernels if kernels else map_via_loop)(chiefs, h_all, sc_all, scales_a)

    @ray_map.defjvp
    def ray_map_jvp(primals, tangents):
        return tangent_rule(*primals, *tangents)

    return ray_map(y0_arr, h_flat, sc_flat, scales)


def aperture_pupil_and_specimen_map(
    z_source,
    z_aperture,
    z_specimen,
    aperture_radius_m: float,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps: jnp.ndarray | None = None,
    phi0_V: float = 0.0,
    voltage_V: float = 200e3,
    source_half_width: float = 30e-9,
    source_half_angle: float = 2e-3,
    order_upper: int = 3,
    steps_per_piece: int = 8,
    n_steps_aperture: int | None = None,
    n_steps_specimen: int | None = None,
    drift_unenergised: bool = False,
    compose_steps: bool = False,
    n_dirs_specimen: int | None = None,
    tangent_chunks: tuple[int, int] | None = None,
    pad_steps: bool = False,
):
    """Expand source -> limiting aperture -> specimen and return ``(log_omega, m_ap, c_sp, m_sp)``.

    ``n_steps_aperture`` / ``n_steps_specimen`` and ``drift_unenergised`` are forwarded as ``n_steps`` /
    ``drift_unenergised`` to the source -> aperture and source -> specimen :func:`em_multi_ray_map` calls,
    ``compose_steps``, ``tangent_chunks`` and ``pad_steps`` to both, and ``n_dirs_specimen`` as ``n_dirs`` to the
    source -> specimen call.
    """
    ap_scales = jnp.array([source_half_width, source_half_width, 1e-4, 1e-4], dtype=jnp.float64)
    c_ap = em_multi_ray_map(
        z_source,
        z_aperture,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        jnp.zeros((1, 4), dtype=jnp.float64),
        e_steps=e_steps,
        phi0_V=phi0_V,
        voltage_V=voltage_V,
        object_half_width=source_half_width,
        half_angle=1e-4,
        order=1,
        steps_per_piece=steps_per_piece,
        include_electrostatic=e_steps is not None,
        n_steps=n_steps_aperture,
        drift_unenergised=drift_unenergised,
        compose_steps=compose_steps,
        tangent_chunks=tangent_chunks,
        pad_steps=pad_steps and n_steps_aperture is not None,
    )[0]
    fidx1 = jnp.asarray(first_degree_indices(1))
    ref_ap = c_ap[0]
    m_ap = c_ap[fidx1].T / ap_scales[None, :]
    det_mab = jnp.abs(m_ap[0, 2] * m_ap[1, 3] - m_ap[0, 3] * m_ap[1, 2])
    log_omega = math.log(math.pi * aperture_radius_m**2) - jnp.log(jnp.maximum(det_mab, 1e-30))

    t0_chief = -(safe_inv_2x2(m_ap[:2, 2:]) @ ref_ap[:2])
    y0_chief = jnp.array([[0.0, 0.0, t0_chief[0], t0_chief[1]]], dtype=jnp.float64)

    sp_scales = jnp.array([source_half_width, source_half_width, source_half_angle, source_half_angle], dtype=jnp.float64)
    c_sp = em_multi_ray_map(
        z_source,
        z_specimen,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        y0_chief,
        e_steps=e_steps,
        phi0_V=phi0_V,
        voltage_V=voltage_V,
        object_half_width=source_half_width,
        half_angle=source_half_angle,
        order=order_upper,
        steps_per_piece=steps_per_piece,
        include_electrostatic=e_steps is not None,
        n_steps=n_steps_specimen,
        drift_unenergised=drift_unenergised,
        compose_steps=compose_steps,
        n_dirs=n_dirs_specimen,
        tangent_chunks=tangent_chunks,
        pad_steps=pad_steps and n_steps_specimen is not None,
    )[0]
    fidx_u = jnp.asarray(first_degree_indices(order_upper))
    m_sp = c_sp[fidx_u].T / sp_scales[None, :]
    return log_omega, m_ap, c_sp, m_sp


def tilted_bundle_ray_maps(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    y0_base,
    slope_kicks_xy=None,
    *,
    voltage_V: float = 200e3,
    object_half_width: float = 25e-6,
    half_angle: float = 3e-3,
    order: int = 3,
    steps_per_piece: int = 8,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
    n_steps: int | None = None,
    drift_unenergised: bool = False,
    n_dirs: int | None = None,
    compose_steps: bool = False,
    tangent_chunks: tuple[int, int] | None = None,
    pad_steps: bool = False,
    contract_lens: bool = False,
    chief_order_up: str | None = None,
    tangent_layout: str = "levels",
    value_chunks: int | None = None,
) -> jnp.ndarray:
    """Expand ``B`` local Taylor maps around ``y0_base`` tilted by arbitrary angular kicks ``slope_kicks_xy``.

    Parameters
    ----------
    y0_base : array_like, shape ``(4,)``
        Base chief-ray state ``(x0, y0, dx0/dz, dy0/dz)`` at ``z_start``.
    slope_kicks_xy : array_like, shape ``(B, 2)``, optional
        Angular kicks ``(dx/dz, dy/dz)`` added to ``y0_base`` for each bundle (e.g. ``(0, 0)``
        plus diffracted reflections from :class:`~temgym_core.components.BraggSample`). If ``None``,
        expands a single bundle at ``y0_base``.
    n_steps, drift_unenergised, pad_steps, contract_lens, chief_order_up, tangent_layout, value_chunks
        Forwarded to :func:`em_multi_ray_map`; see there and :func:`em_step_budget`.
    n_dirs : int, optional
        Number of Taylor-jet directions; see :func:`em_multi_ray_map`.
    """
    base = jnp.asarray(y0_base, dtype=jnp.float64)
    if slope_kicks_xy is None:
        y0_chiefs = base[None, :]
    else:
        kicks_2d = jnp.asarray(slope_kicks_xy, dtype=jnp.float64)
        kicks_4d = jnp.pad(kicks_2d, ((0, 0), (2, 0)))
        y0_chiefs = base[None, :] + kicks_4d

    return em_multi_ray_map(
        z_start,
        z_end,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        y0_chiefs,
        voltage_V=voltage_V,
        object_half_width=object_half_width,
        half_angle=half_angle,
        order=order,
        steps_per_piece=steps_per_piece,
        include_electrostatic=False,
        tail_cutoff=tail_cutoff,
        deflector_length_m=deflector_length_m,
        deflector_fringe_m=deflector_fringe_m,
        n_steps=n_steps,
        drift_unenergised=drift_unenergised,
        n_dirs=n_dirs,
        compose_steps=compose_steps,
        tangent_chunks=tangent_chunks,
        pad_steps=pad_steps,
        contract_lens=contract_lens,
        chief_order_up=chief_order_up,
        tangent_layout=tangent_layout,
        value_chunks=value_chunks,
    )


@lru_cache(maxsize=16)
def aperture_source_quadrature(aperture_points: int, source_nodes: int):
    """Cached ``(u_all, s_all, base_weights, du)`` quadrature arrays on unit disk x 2D Gauss-Hermite source."""
    side = np.linspace(-1.0, 1.0, int(aperture_points))
    du = float(side[1] - side[0])
    uu, vv = np.meshgrid(side, side)
    inside = uu**2 + vv**2 <= 1.0
    ap_grid = np.c_[uu[inside], vv[inside]]

    if int(source_nodes) <= 1:
        src_grid = np.zeros((1, 2), dtype=np.float64)
        src_w = np.ones(1, dtype=np.float64)
    else:
        nodes, nw = np.polynomial.hermite_e.hermegauss(int(source_nodes))
        sx, sy = np.meshgrid(nodes, nodes)
        src_grid = np.c_[sx.ravel(), sy.ravel()]
        src_w = np.outer(nw, nw).ravel() / (2.0 * math.pi)

    u_all = np.repeat(ap_grid, len(src_grid), axis=0).astype(np.float64)
    s_all = np.tile(src_grid, (len(ap_grid), 1)).astype(np.float64)
    base_w = (np.tile(src_w, len(ap_grid)) / len(ap_grid)).astype(np.float64)
    return u_all, s_all, base_w, du


def periodic_grating_transmission_1d(u, sigma, period_m: float, hole_fraction: float, offset_m: float = 0.0):
    """All-scale 1D periodic square-bar grating open-hole probability for a Gaussian beamlet footprint.

    Smoothly blends an exact 5-period ``erf`` window (for sharp resolved bars) into the 2-harmonic
    periodic Fourier series (for wide multi-period beamlets), preserving average open fraction
    ``hole_fraction`` everywhere.
    """
    h_half = 0.5 * hole_fraction * period_m
    u_mod = jnp.mod(u - offset_m + 0.5 * period_m, period_m) - 0.5 * period_m
    sig = jnp.maximum(sigma, 1e-12)
    erf_5 = (
        normal_interval_probability((-h_half - u_mod) / sig, (h_half - u_mod) / sig)
        + normal_interval_probability((-h_half - (u_mod - period_m)) / sig, (h_half - (u_mod - period_m)) / sig)
        + normal_interval_probability((-h_half - (u_mod + period_m)) / sig, (h_half - (u_mod + period_m)) / sig)
        + normal_interval_probability((-h_half - (u_mod - 2.0 * period_m)) / sig, (h_half - (u_mod - 2.0 * period_m)) / sig)
        + normal_interval_probability((-h_half - (u_mod + 2.0 * period_m)) / sig, (h_half - (u_mod + 2.0 * period_m)) / sig)
    )
    s_rel = sig / period_m
    fourier_2 = (
        hole_fraction
        + (2.0 * jnp.sin(math.pi * hole_fraction) / math.pi)
        * jnp.exp(-2.0 * (math.pi * s_rel) ** 2)
        * jnp.cos(2.0 * math.pi * u_mod / period_m)
        + (jnp.sin(2.0 * math.pi * hole_fraction) / math.pi)
        * jnp.exp(-8.0 * (math.pi * s_rel) ** 2)
        * jnp.cos(4.0 * math.pi * u_mod / period_m)
    )
    w_wide = jax.nn.sigmoid((s_rel - 0.32) / 0.04)
    return (1.0 - w_wide) * erf_5 + w_wide * fourier_2


def fast_gaussian_splat(
    centres,
    variance,
    weights,
    dose: float = 1.0,
    background: float = 0.0,
    *,
    shape_yx: tuple[int, int],
    stencil_half: int = 4,
    tangent_kernel: bool = False,
) -> jnp.ndarray:
    """Local-stencil pixel-box Gaussian integrator matching :func:`~temgym_core.evaluate.gaussian_intensity_image`.

    With ``tangent_kernel`` and where the Pallas GPU backend works, forward-mode derivatives (``jax.jvp``,
    ``jax.linearize``, ``jax.jacfwd``) come from one kernel for all tangents of a ``vmap`` instead of a
    scatter-add of every tangent patch, and the image that goes with them from the same kernel's tiles; both
    agree with the default up to rounding. Reverse mode is not supported on that path.
    """
    if tangent_kernel and _splat_kernel_usable(shape_yx, stencil_half):
        f = _splat_with_tangent_kernel(tuple(int(n) for n in shape_yx), int(stencil_half))
        return f(centres, variance, weights, jnp.asarray(dose, jnp.float64), jnp.asarray(background, jnp.float64))
    return _gaussian_splat(centres, variance, weights, dose, background, shape_yx=shape_yx, stencil_half=stencil_half)


def _gaussian_splat(centres, variance, weights, dose, background, *, shape_yx, stencil_half):
    ny, nx = shape_yx
    k = 2 * stencil_half + 1
    width = jnp.sqrt(jnp.maximum(variance, 1e-12))
    cx = centres[:, 0] + nx / 2.0
    cy = centres[:, 1] + ny / 2.0

    ix0 = jnp.clip(jnp.floor(jax.lax.stop_gradient(cx)).astype(jnp.int32) - stencil_half, 0, nx - k)
    iy0 = jnp.clip(jnp.floor(jax.lax.stop_gradient(cy)).astype(jnp.int32) - stencil_half, 0, ny - k)
    offsets = jnp.arange(k + 1, dtype=jnp.float64)[None, :]
    xe = ix0[:, None] + offsets
    ye = iy0[:, None] + offsets

    # each pixel edge evaluated once (same values as normal_interval_probability of the edge pairs, bitwise)
    px = normal_edge_probabilities((xe - cx[:, None]) / width)
    py = normal_edge_probabilities((ye - cy[:, None]) / width)
    patches = (dose * weights)[:, None, None] * (py[:, :, None] * px[:, None, :])

    rr = iy0[:, None, None] + jnp.arange(k, dtype=jnp.int32)[None, :, None]
    cc = ix0[:, None, None] + jnp.arange(k, dtype=jnp.int32)[None, None, :]
    flat_idx = (rr * nx + cc).ravel()
    img = jnp.zeros(ny * nx, dtype=jnp.float64).at[flat_idx].add(patches.ravel()).reshape(ny, nx)
    return img + background


# Tangent kernel of fast_gaussian_splat. A spot's tangent patch is py (x) (dW px + W dpx) + (W dpy) (x) px with
# W = dose * weight and the profile derivatives dpx = gx dcx + hx dwidth (gx, hx: derivatives of the pixel
# probabilities with respect to the centre and the width), likewise for y. Spots are sorted by the cell of their
# window origin (cells of _SPLAT_CELL x _SPLAT_CELL origins, padded to whole chunks), so that all windows of a
# chunk lie in one tile of _splat_tile pixels: a program accumulates the tile for a few tangents with two small
# matrix products per block of spots and adds it to the image once, instead of one atomic add per patch pixel.
_SPLAT_CHUNK, _SPLAT_BLOCK, _SPLAT_WARPS = 256, 16, 2
_SPLAT_TANGENTS_PER_PROGRAM, _SPLAT_STAGES = (3, 2, 1), 1
_SPLAT_INDEX_LIMIT = 2**31 - 1  # tangents x slots per kernel call (int32 indices)
# The image itself (no derivatives taken) on the tangent-kernel path from the same layout and tiles as the image
# that goes with the tangents, instead of the scatter-add, whose atomics contend (81 per spot on a small image).
# Same patches, summed in another order: L3 value pixel pair (real spots, 64 x 64 crops, 20-100 k spots per
# shot) 12.7 -> 7.1 ms; images within 1.4e-13 of their largest pixel (sums of up to thousands of positive
# terms), loss and chi2 within 5e-15. Value and derivative paths then render images the same way.
_SPLAT_PRIMAL_KERNEL = True


def _splat_tile(k: int) -> tuple[int, int]:
    """Tile edge (a power of two) and the cell edge of window origins whose windows fit in it."""
    tile = 16
    while tile - k + 1 < 8:
        tile *= 2
    return tile, tile - k + 1


def _splat_kernel_usable(shape_yx, stencil_half) -> bool:
    k = 2 * int(stencil_half) + 1
    return (
        jax.default_backend() != "cpu"
        and _plgpu is not None
        and gpu_kernel_available()
        and min(int(n) for n in shape_yx) >= k
        and jax.config.read("jax_enable_x64")
    )


def _splat_residuals(centres, variance, shape_yx, stencil_half):
    """Window origins, d width / d variance, and per spot the (k,) profiles ``(py, gy, hy)``, ``(px, gx, hx)``:
    pixel probabilities and their derivatives with respect to the centre (g) and the width (h)."""
    ny, nx = shape_yx
    k = 2 * stencil_half + 1
    width, dwidth_dvar = jax.jvp(lambda v: jnp.sqrt(jnp.maximum(v, 1e-12)), (variance,), (jnp.ones_like(variance),))
    cx = centres[:, 0] + nx / 2.0
    cy = centres[:, 1] + ny / 2.0
    ix0 = jnp.clip(jnp.floor(cx).astype(jnp.int32) - stencil_half, 0, nx - k)
    iy0 = jnp.clip(jnp.floor(cy).astype(jnp.int32) - stencil_half, 0, ny - k)
    offsets = jnp.arange(k + 1, dtype=jnp.float64)[None, :]
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def profile(i0, c):
        a = (i0[:, None] + offsets - c[:, None]) / width
        p = normal_edge_probabilities(a)
        phi = jnp.exp(-0.5 * a * a) * inv_sqrt_2pi
        return p, (phi[:, :-1] - phi[:, 1:]) / width, (phi[:, :-1] * a[:, :-1] - phi[:, 1:] * a[:, 1:]) / width

    return iy0, ix0, dwidth_dvar, profile(iy0, cy), profile(ix0, cx)


def _splat_geometry(ny: int, nx: int, k: int, n_spots: int):
    """Tile and cell edge, cells per row, number of cells and of slots (spots sorted by cell, padded)."""
    tile, cell = _splat_tile(k)
    nbx = -(-(nx - k + 1) // cell)
    n_cells = -(-(ny - k + 1) // cell) * nbx
    n_slots = -(-(n_spots + n_cells * _SPLAT_CHUNK) // _SPLAT_CHUNK) * _SPLAT_CHUNK
    return tile, cell, nbx, n_cells, n_slots


def _splat_sorted(iy0, ix0, w, profiles, shape_yx, k):
    """Spots in the kernel's order: sorted by the cell of their window origin, each cell padded with empty
    slots to whole chunks. Returns the slot sources (``S`` for an empty slot), each chunk's cell, the number
    of chunks in use, and the origins within the cell, ``w`` and the flattened ``profiles`` per slot."""
    ny, nx = shape_yx
    n_spots = iy0.shape[0]
    _, cell, nbx, n_cells, n_slots = _splat_geometry(ny, nx, k, n_spots)
    ch = _SPLAT_CHUNK
    key = ((iy0 // cell) * nbx + ix0 // cell).astype(jnp.int32)
    # Counting sort (stable): a spot's rank among the earlier spots of its cell, from one-hot counts in blocks
    # of 256 spots and a prefix over the blocks. Neither a sort (a CUB custom call) nor a loop: either would
    # keep a lax.cond around this on the host (no CUDA-graph conditional), with a sync per call.
    blk_len = 256
    n_blk = -(-n_spots // blk_len)
    key_b = jnp.concatenate([key, jnp.full(n_blk * blk_len - n_spots, n_cells, jnp.int32)]).reshape(n_blk, blk_len)
    within = jnp.cumsum((key_b[..., None] == jnp.arange(n_cells, dtype=jnp.int32)).astype(jnp.int32), axis=1)
    blk_tot = within[:, -1, :]
    before = (within + (jnp.cumsum(blk_tot, axis=0) - blk_tot)[:, None, :]).reshape(n_blk * blk_len, n_cells)
    rank = jnp.take_along_axis(before[:n_spots], key[:, None], axis=1)[:, 0] - 1
    counts = jnp.sum(blk_tot, axis=0)
    padded = -(-counts // ch) * ch
    p_end = jnp.cumsum(padded)
    dest = (p_end - padded)[key] + rank
    src = jnp.full(n_slots, n_spots, jnp.int32).at[dest].set(jnp.arange(n_spots, dtype=jnp.int32))
    # compare_all: no loop, as above
    chunk_cell = jnp.searchsorted(p_end, jnp.arange(n_slots // ch) * ch, side="right", method="compare_all")
    chunk_cell = jnp.minimum(chunk_cell, n_cells - 1)
    n_used = (p_end[-1] // ch).astype(jnp.int32)[None]
    take = lambda a: jnp.concatenate([a, jnp.zeros((1, *a.shape[1:]), a.dtype)])[src]
    per_slot = (take(iy0 % cell), take(ix0 % cell), take(w), *(take(p).reshape(-1) for p in profiles))
    return src, chunk_cell.astype(jnp.int32), n_used, per_slot


@lru_cache(maxsize=None)
def _splat_tangent_call(ny: int, nx: int, k: int, n_spots: int, n_tan: int):
    """``f(sorted, dcx, dcy, dwd, dwid) -> (n_tan, ny, nx)`` tangent images, ``sorted`` from :func:`_splat_sorted`:
    ``dcx, dcy`` (n_tan, S) centre tangents in pixels, ``dwd`` (n_tan, S) tangents of W, ``dwid`` (n_tan,) width
    tangents."""
    tile, cell, nbx, _, n_slots = _splat_geometry(ny, nx, k, n_spots)
    ch, sb = _SPLAT_CHUNK, _SPLAT_BLOCK
    tg = next(g for g in _SPLAT_TANGENTS_PER_PROGRAM if n_tan % g == 0)

    def kern(cc_ref, nu_ref, iy_ref, ix_ref, w_ref, py_ref, gy_ref, hy_ref, px_ref, gx_ref, hx_ref,
             dcx_ref, dcy_ref, dwd_ref, dwid_ref, _init_ref, out_ref):
        g, j = pl.program_id(0), pl.program_id(1)

        @pl.when(j < nu_ref[0])
        def _():
            c = cc_ref[j]
            row0, col0 = (c // nbx) * cell, (c % nbx) * cell
            rows = jnp.arange(tile, dtype=jnp.int32)[:, None]
            cols = jnp.arange(tile, dtype=jnp.int32)[None, :]
            dws = [dwid_ref[g * tg + q] for q in range(tg)]

            def block(b, accs):
                s = j * ch + b * sb + jnp.arange(sb, dtype=jnp.int32)
                iy, ix, w = iy_ref[s], ix_ref[s], w_ref[s]
                jy = rows - iy[None, :]
                my = (jy >= 0) & (jy < k)
                fy = s[None, :] * k + jnp.clip(jy, 0, k - 1)
                jx = cols - ix[:, None]
                mx = (jx >= 0) & (jx < k)
                fx = s[:, None] * k + jnp.clip(jx, 0, k - 1)
                ld = lambda r, f, m: _plgpu.load(r.at[f], mask=m, other=0.0)
                py, gy, hy = ld(py_ref, fy, my), ld(gy_ref, fy, my), ld(hy_ref, fy, my)  # (tile, sb)
                px, gx, hx = ld(px_ref, fx, mx), ld(gx_ref, fx, mx), ld(hx_ref, fx, mx)  # (sb, tile)
                out = []
                for q in range(tg):
                    ts = (g * tg + q) * n_slots + s
                    a_cx, a_cy, a_w = dcx_ref[ts], dcy_ref[ts], dwd_ref[ts]
                    u = a_w[:, None] * px + w[:, None] * (gx * a_cx[:, None] + hx * dws[q])
                    v = w[None, :] * (gy * a_cy[None, :] + hy * dws[q])
                    out.append(accs[q] + _plgpu.dot(py, u) + _plgpu.dot(v, px))
                return tuple(out)

            zero = jnp.zeros((tile, tile), jnp.float64)
            accs = jax.lax.fori_loop(0, ch // sb, block, (zero,) * tg)
            inside = (row0 + rows < ny) & (col0 + cols < nx)
            for q in range(tg):
                idx = (g * tg + q) * ny * nx + (row0 + rows) * nx + (col0 + cols)
                _plgpu.atomic_add(out_ref, idx, accs[q], mask=inside)

    call = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((n_tan * ny * nx,), jnp.float64),
        grid=(n_tan // tg, n_slots // ch),
        input_output_aliases={15: 0},
        compiler_params=_plgpu.CompilerParams(num_warps=_SPLAT_WARPS, num_stages=_SPLAT_STAGES),
        name="splat_tangents",
    )

    def f(sorted_, dcx, dcy, dwd, dwid):
        src, chunk_cell, n_used, per_slot = sorted_
        f64 = lambda a: jnp.asarray(a, jnp.float64)
        take_t = lambda a: jnp.concatenate([f64(a), jnp.zeros((n_tan, 1), jnp.float64)], axis=1)[:, src].reshape(-1)
        out = call(
            chunk_cell, n_used, *per_slot[:2], *(f64(a) for a in per_slot[2:]), take_t(dcx), take_t(dcy), take_t(dwd),
            f64(dwid), jnp.zeros(n_tan * ny * nx, jnp.float64),
        )
        return out.reshape(n_tan, ny, nx)

    return f


@lru_cache(maxsize=None)
def _splat_primal_call(ny: int, nx: int, k: int, n_spots: int):
    """``f(sorted) -> (ny, nx)`` image ``sum_s W_s py_s (x) px_s`` from the layout of :func:`_splat_sorted`: the
    splat itself by the tangent kernel's tiles (one accumulator, no tangents) instead of one atomic add per patch
    pixel. Same patches up to the order of the products and of the sums."""
    tile, cell, nbx, _, n_slots = _splat_geometry(ny, nx, k, n_spots)
    ch, sb = _SPLAT_CHUNK, _SPLAT_BLOCK

    def kern(cc_ref, nu_ref, iy_ref, ix_ref, w_ref, py_ref, px_ref, _init_ref, out_ref):
        j = pl.program_id(0)

        @pl.when(j < nu_ref[0])
        def _():
            c = cc_ref[j]
            row0, col0 = (c // nbx) * cell, (c % nbx) * cell
            rows = jnp.arange(tile, dtype=jnp.int32)[:, None]
            cols = jnp.arange(tile, dtype=jnp.int32)[None, :]

            def block(b, acc):
                s = j * ch + b * sb + jnp.arange(sb, dtype=jnp.int32)
                iy, ix, w = iy_ref[s], ix_ref[s], w_ref[s]
                jy = rows - iy[None, :]
                fy = s[None, :] * k + jnp.clip(jy, 0, k - 1)
                jx = cols - ix[:, None]
                fx = s[:, None] * k + jnp.clip(jx, 0, k - 1)
                py = _plgpu.load(py_ref.at[fy], mask=(jy >= 0) & (jy < k), other=0.0)  # (tile, sb)
                px = _plgpu.load(px_ref.at[fx], mask=(jx >= 0) & (jx < k), other=0.0)  # (sb, tile)
                return acc + _plgpu.dot(py, w[:, None] * px)

            acc = jax.lax.fori_loop(0, ch // sb, block, jnp.zeros((tile, tile), jnp.float64))
            inside = (row0 + rows < ny) & (col0 + cols < nx)
            _plgpu.atomic_add(out_ref, (row0 + rows) * nx + (col0 + cols), acc, mask=inside)

    call = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((ny * nx,), jnp.float64),
        grid=(n_slots // ch,),
        input_output_aliases={7: 0},
        compiler_params=_plgpu.CompilerParams(num_warps=_SPLAT_WARPS, num_stages=1),
        name="splat_primal",
    )

    def f(sorted_):
        _, chunk_cell, n_used, per_slot = sorted_
        iy, ix, w, py, _, _, px = per_slot[:7]
        f64 = lambda a: jnp.asarray(a, jnp.float64)
        return call(chunk_cell, n_used, iy, ix, f64(w), f64(py), f64(px), jnp.zeros(ny * nx, jnp.float64)).reshape(ny, nx)

    return f


@lru_cache(maxsize=None)
def _splat_with_tangent_kernel(shape_yx: tuple[int, int], stencil_half: int):
    """:func:`fast_gaussian_splat` of ``(centres, variance, weights, dose, background)`` with the tangent kernel
    as its forward-mode rule."""
    ny, nx = shape_yx
    k = 2 * stencil_half + 1

    @jax.custom_jvp
    def splat(centres, variance, weights, dose, background):
        if _SPLAT_PRIMAL_KERNEL:
            iy0, ix0, _, prof_y, prof_x = _splat_residuals(centres, variance, shape_yx, stencil_half)
            sorted_ = _splat_sorted(iy0, ix0, dose * weights, (*prof_y, *prof_x), shape_yx, k)
            return _splat_primal_call(ny, nx, k, int(centres.shape[0]))(sorted_) + background
        return _gaussian_splat(centres, variance, weights, dose, background, shape_yx=shape_yx, stencil_half=stencil_half)

    def tangents(res, dc, dv, dw, ddose, dbg):
        """Tangent images (n, ny, nx) of n tangents (leading axis of every tangent) by the kernel."""
        sorted_, weights, dose, dwidth_dvar = res[0], res[3], res[4], res[5]
        n_tan, n_spots = int(dc.shape[0]), int(dc.shape[1])
        group = max(1, _SPLAT_INDEX_LIMIT // _splat_geometry(ny, nx, k, n_spots)[-1])  # int32 indices into the tangents
        dwd = ddose[:, None] * weights[None, :] + dose * dw
        parts = []
        for i in range(0, n_tan, group):
            f = _splat_tangent_call(ny, nx, k, n_spots, min(group, n_tan - i))
            sl = slice(i, i + group)
            parts.append(f(sorted_, dc[sl, :, 0], dc[sl, :, 1], dwd[sl], (dwidth_dvar * dv)[sl]))
        img = parts[0] if len(parts) == 1 else jnp.concatenate(parts)
        return img + dbg[:, None, None]

    def tangent_scatter(res, dc, dv, dw, ddose, dbg):
        """One tangent image by a scatter-add of its patches (where the primals are batched as well)."""
        _, iy0, ix0, weights, dose, dwidth_dvar, (py, gy, hy), (px, gx, hx) = res
        dwid = dwidth_dvar * dv
        w = dose * weights
        dpx = gx * dc[:, :1] + hx * dwid
        dpy = gy * dc[:, 1:] + hy * dwid
        dW = ddose * weights + dose * dw
        patches = py[:, :, None] * (dW[:, None, None] * px[:, None, :] + w[:, None, None] * dpx[:, None, :])
        patches = patches + (w[:, None] * dpy)[:, :, None] * px[:, None, :]
        rr = iy0[:, None, None] + jnp.arange(k, dtype=jnp.int32)[None, :, None]
        cc = ix0[:, None, None] + jnp.arange(k, dtype=jnp.int32)[None, None, :]
        img = jnp.zeros(ny * nx, jnp.float64).at[(rr * nx + cc).ravel()].add(patches.ravel())
        return img.reshape(ny, nx) + dbg

    @jax.custom_batching.custom_vmap
    def tangent_rule(res, dc, dv, dw, ddose, dbg):
        return tangents(res, dc[None], dv[None], dw[None], ddose[None], dbg[None])[0]

    @tangent_rule.def_vmap
    def tangent_rule_vmap(axis_size, in_batched, res, *tans):
        if any(jax.tree.leaves(in_batched[0])):
            # The primals are batched as well (not the jacfwd pattern): one scatter per element.
            axes = (jax.tree.map(lambda b: 0 if b else None, in_batched[0]), *(0 if b else None for b in in_batched[1:]))
            return jax.vmap(tangent_scatter, in_axes=axes)(res, *tans), True
        tans = [t if b else jnp.broadcast_to(t, (axis_size, *t.shape)) for t, b in zip(tans, in_batched[1:])]
        return tangents(res, *tans), True

    @splat.defjvp
    def splat_jvp(primals, tans):
        centres, variance, weights, dose, background = primals
        iy0, ix0, dwidth_dvar, prof_y, prof_x = _splat_residuals(centres, variance, shape_yx, stencil_half)
        sorted_ = _splat_sorted(iy0, ix0, dose * weights, (*prof_y, *prof_x), shape_yx, k)
        res = (sorted_, iy0, ix0, weights, dose, dwidth_dvar, prof_y, prof_x)
        # the primal from the same layout (the scatter's atomics contend: 81 per spot on a small image)
        image = _splat_primal_call(ny, nx, k, int(centres.shape[0]))(sorted_) + background
        return image, tangent_rule(res, *tans)

    return splat


__all__ = [
    "aperture_pupil_and_specimen_map",
    "aperture_source_quadrature",
    "axial_em_coeffs",
    "axial_magnetic_coeffs",
    "deflector_fields_T",
    "em_multi_ray_map",
    "em_step_budget",
    "eta_per_tesla_metre",
    "fast_gaussian_splat",
    "first_degree_indices",
    "jet_basis",
    "periodic_grating_transmission_1d",
    "safe_inv_2x2",
    "section_ray_map",
    "tilted_bundle_ray_maps",
]
