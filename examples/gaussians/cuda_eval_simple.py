import os
import time
os.environ['JAX_ENABLE_X64'] = '1'
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.1' 

import jax
import jax.numpy as jnp
import math
import cupy as cp
import numba

import numpy as np
from temgym_core.components import Detector
from temgym_core.run import run_to_end
from temgym_core.source import circular_input_wave
from temgym_core.evaluate import (
    evaluate_gaussians_gpu_kernel_wrapper,
    evaluate_gaussians_for,
    evaluate_gaussians_jax_scan
)

from temgym_core.utils import FresnelPropagator
from numba import cuda
import numba

jax.config.update("jax_enable_x64", True)


def ensure_batch(x, sample_shape=(), dtype=None):
    """
    Ensure x has shape (B, *sample_shape), collapsing any existing leading dims into
    a batch dimension. If sample_shape == (), treat x as per-beam scalars and ensure
    shape (B,).

    Args:
        x: array-like
        sample_shape: tuple, the desired trailing shape
        dtype: optional dtype conversion

    Returns:
        JAX array with leading batch axis.
    """
    x = jnp.asarray(x, dtype=dtype)
    sample_shape = tuple(sample_shape)

    # Scalar case → produce (B,)
    if len(sample_shape) == 0:
        if x.ndim == 0:
            return x[None]           # scalar → (1,)
        if x.ndim == 1:
            return x                 # already (B,)
        return x.reshape((-1,))      # collapse all dims → (B,)

    # Non-scalar case
    s = len(sample_shape)

    # If trailing dims already match sample_shape → collapse leading dims to batch
    if x.ndim >= s and tuple(x.shape[-s:]) == sample_shape:
        return x.reshape((-1,) + sample_shape)

    # Exact match to sample_shape → add leading batch axis
    if tuple(x.shape) == sample_shape:
        return x[None, ...]

    # Fallback: add leading axis
    return x[None, ...]


def _prepare_gaussian_params(gaussian_ray):
    r = ensure_batch(gaussian_ray.r_xy, (2,), jnp.float64)
    dr = ensure_batch(gaussian_ray.d_xy, (2,), jnp.float64)
    amplitude = ensure_batch(gaussian_ray.amplitude, (), jnp.complex128)
    pathlength = ensure_batch(gaussian_ray.pathlength, (), jnp.float64)
    Q_inv = ensure_batch(gaussian_ray.Q_inv,  (2, 2), jnp.complex128)
    k = ensure_batch(gaussian_ray.k, (), jnp.float64)

    return r, dr, amplitude, pathlength, Q_inv, k

# Block dims are compile-time constants so cuda.shared.array can use them
_OPT_TPB_BEAM = 8
_OPT_TPB_PIX  = 128


@cuda.jit(cache=True, fastmath=True, lineinfo=True)
def _beam_field_cuda_opt(x_det, y_det, r, dr, amp, pl, Qi_r, Qi_i, k, out_r, out_i):
    beam_idx, pix_idx = cuda.grid(2)
    loc_beam = cuda.threadIdx.x
    loc_pix  = cuda.threadIdx.y

    # Each thread writes its contribution into shared memory —
    # one reduce-then-atomic per pixel per block instead of tpb_beam atomics.
    #  sh_r = cuda.shared.array((_OPT_TPB_BEAM, _OPT_TPB_PIX), dtype=numba.float32)
    #  sh_i = cuda.shared.array((_OPT_TPB_BEAM, _OPT_TPB_PIX), dtype=numba.float32)

    sh_r = cuda.shared.array((_OPT_TPB_PIX, _OPT_TPB_BEAM), dtype=numba.float32)
    sh_i = cuda.shared.array((_OPT_TPB_PIX, _OPT_TPB_BEAM), dtype=numba.float32)
    sh_r[loc_pix, loc_beam] = 0.0
    sh_i[loc_pix, loc_beam] = 0.0
    cuda.syncthreads()

    if beam_idx < r.shape[0] and pix_idx < x_det.size:
        dx = x_det[pix_idx] - r[beam_idx, 0]
        dy = y_det[pix_idx] - r[beam_idx, 1]

        linear = dx * dr[beam_idx, 0] + dy * dr[beam_idx, 1]

        quad_r = (
            Qi_r[beam_idx, 0, 0] * dx * dx
            + (Qi_r[beam_idx, 0, 1] + Qi_r[beam_idx, 1, 0]) * dx * dy
            + Qi_r[beam_idx, 1, 1] * dy * dy
        )
        quad_i = (
            Qi_i[beam_idx, 0, 0] * dx * dx
            + (Qi_i[beam_idx, 0, 1] + Qi_i[beam_idx, 1, 0]) * dx * dy
            + Qi_i[beam_idx, 1, 1] * dy * dy
        )

        s_real = pl[beam_idx] + linear + 0.5 * quad_r
        s_imag = 0.5 * quad_i

        phase = k[beam_idx] * s_real
        atten = math.exp(-k[beam_idx] * s_imag)
        c = math.cos(phase)
        s = math.sin(phase)

        ar = amp[beam_idx].real
        ai = amp[beam_idx].imag

        sh_r[loc_pix, loc_beam] = atten * (ar * c - ai * s)
        sh_i[loc_pix, loc_beam] = atten * (ar * s + ai * c)

    cuda.syncthreads()

    # One thread per pixel reduces the beam dimension → one global atomic per block per pixel
    if loc_beam == 0 and pix_idx < x_det.size:
        acc_r = 0.0
        acc_i = 0.0
        for b in range(_OPT_TPB_BEAM):
            acc_r += sh_r[loc_pix, b]
            acc_i += sh_i[loc_pix, b]
        cuda.atomic.add(out_r, pix_idx, acc_r)
        cuda.atomic.add(out_i, pix_idx, acc_i)


def evaluate_gaussians_cuda_gpu_kernel_wrapper_opt(gaussian_ray, grid):
    r, dr, amp, pl, Q_inv, k = _prepare_gaussian_params(gaussian_ray)

    x_det = np.ascontiguousarray(grid.coords[:, 0], dtype=np.float32)
    y_det = np.ascontiguousarray(grid.coords[:, 1], dtype=np.float32)

    n_beams = r.shape[0]
    n_pix   = x_det.size

    Qi = np.asarray(Q_inv, dtype=np.complex64)

    d_x    = cuda.to_device(x_det)
    d_y    = cuda.to_device(y_det)
    d_r    = cuda.to_device(np.asarray(r,   dtype=np.float32))
    d_dr   = cuda.to_device(np.asarray(dr,  dtype=np.float32))
    d_amp  = cuda.to_device(np.asarray(amp, dtype=np.complex64))
    d_pl   = cuda.to_device(np.asarray(pl,  dtype=np.float64))
    d_Qi_r = cuda.to_device(np.ascontiguousarray(Qi.real, dtype=np.float32))
    d_Qi_i = cuda.to_device(np.ascontiguousarray(Qi.imag, dtype=np.float32))
    d_k    = cuda.to_device(np.asarray(k,   dtype=np.float32))

    d_out_r = cp.zeros(n_pix, dtype=np.float32)
    d_out_i = cp.zeros(n_pix, dtype=np.float32)

    blocks = (math.ceil(n_beams / _OPT_TPB_BEAM), math.ceil(n_pix / _OPT_TPB_PIX))
    t0 = time.time()
    _beam_field_cuda_opt[blocks, (_OPT_TPB_BEAM, _OPT_TPB_PIX)](
        d_x, d_y, d_r, d_dr, d_amp, d_pl, d_Qi_r, d_Qi_i, d_k, d_out_r, d_out_i
    )

    ret = (d_out_r.get() + 1j * d_out_i.get()).reshape(grid.shape)
    t1 = time.time()
    print(f"kernel only: {t1-t0}")
    return ret



if __name__ == "__main__":
    W = 10e-6  # Width of the simulation cell in nm

    Nx = Ny = 256
    center_idx = Nx // 2
    dx = W/Nx
    dy = W/Ny
    grid = Detector(z=1e-1, pixel_size=(dx, dy), shape=(Nx, Ny))
    coords = grid.coords
    X, Y = coords[:,0].reshape(grid.shape), coords[:,1].reshape(grid.shape)
    x, y = X[0,:], Y[:,0]
    extent = (x[0], x[-1], y[0], y[-1])

    voltage = 100e3  # in volts
    components = (grid,)

    rays_in = circular_input_wave(
        voltage=voltage,
        aperture_radius=W/4,
        waist=2e-8
    )
    print(f"number of rays: {rays_in.x.size}")
    rays_in = rays_in.to_vector()

    r, dr, amp, pathlength, Q_inv, k = _prepare_gaussian_params(rays_in)
    r2 = grid.coords
    n = r.shape[0]
    total_field = jnp.zeros((r2.shape[0],), dtype=jnp.complex128)
    evaluate_gaussians_cuda_gpu_kernel_wrapper_opt(rays_in, grid)

    t0 = time.time()
    evaluate_gaussians_cuda_gpu_kernel_wrapper_opt(rays_in, grid)
    t1 = time.time()
    print(f"time w/ transfers: {t1-t0}")
