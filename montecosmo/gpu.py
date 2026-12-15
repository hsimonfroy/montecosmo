"""
GPU memory settings for JAX, for field-level runs on NERSC A100 nodes.

A GPU holds two kinds of memory. JAX's pool holds every array a computation creates. Outside it, the
CUDA driver holds each loaded compiled program (CUBIN) with the constants baked into it, CUDA graphs
("command buffers") and library workspaces. "Failed to load in-memory CUBIN ... out of memory" is
the outside part running out. The settings below keep it small or give it room:

- allocator 'cuda_async' (CUDA's stream-ordered allocator, `XLA_PYTHON_CLIENT_ALLOCATOR`) with a
  preallocated pool of MEM_FRACTION = 0.95: the pool is reserved once (so each call does not pay for
  allocating and releasing tens of GB), and unlike XLA's 'bfc' pool it can grow past that fraction
  when a program needs it and give memory back for programs to load.
  Benchmark (2026-11-23, A100 80 GB, 2LPT order 2, oversampling 3/2, `infer_abacushuge_box.py
  benchstep`; seconds per field-only value_and_grad / per MCLMC McLachlan step):
      setting                              N = 160         N = 192
      bfc, preallocate 0.99 (old default)  CUBIN OOM       CUBIN OOM
      bfc, preallocate 0.90 or 0.95        0.31 / 0.62     0.53 / OOM (step needs 79.5 GB)
      bfc, grown on demand                 0.31 / OOM      OOM / OOM   (fragmentation)
      cuda_async, no preallocation         0.46 / 1.13     1.29 / 3.04 (each call allocates afresh)
      cuda_async, preallocate 0.95         0.31 / 0.62     0.53 / 1.07 (default)
  'platform' (no pool) is ~1.7x slower per gradient (thesis-desi-cmb-fli).
- constant folding off (`--xla_disable_hlo_passes=constant_folding`): XLA otherwise evaluates at
  compile time whatever depends only on constants (particle lattice, Fourier kernels) and stores the
  result in every program, outside the pool. A pure optimisation pass: turning it off changes no
  result, only recomputes those grids at each call (cheap next to the FFTs). Expensive fixed inputs
  (e.g. systematics templates) should be computed once outside `jit` and passed as arguments anyway.
- command buffers off (`--xla_gpu_enable_command_buffer=`): CUDA graphs accumulate outside the pool
  over long loops; turning them off costs kernel-launch overhead only (microseconds per kernel).

`setup_gpu` must run before the first JAX computation (the backend reads these variables when it
starts); variables already set in the shell win. `free_gpu` drops the compiled programs JAX keeps
cached, which otherwise stay loaded on the GPUs from one pipeline phase to the next.
"""
import os


def setup_gpu(allocator='cuda_async', preallocate=True, mem_fraction=.95, constant_folding=False, command_buffer=False):
    """
    Set JAX/XLA GPU memory environment variables (see module docstring). Return the settings in use.

    allocator: 'cuda_async' (default), 'bfc', 'platform', or None to leave JAX's default.
    preallocate, mem_fraction: pool reserved at start ('platform' has no pool).
    """
    if allocator is not None:
        os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', allocator)
        if allocator == 'platform':
            preallocate, mem_fraction = False, None
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'true' if preallocate else 'false')
    if mem_fraction is not None:
        os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', str(mem_fraction))
    flags = os.environ.get('XLA_FLAGS', '').split()
    if not constant_folding and not any(f.startswith('--xla_disable_hlo_passes') for f in flags):
        flags.append('--xla_disable_hlo_passes=constant_folding')
    if not command_buffer and not any(f.startswith('--xla_gpu_enable_command_buffer') for f in flags):
        flags.append('--xla_gpu_enable_command_buffer=')
    os.environ['XLA_FLAGS'] = ' '.join(flags)
    keys = ('XLA_PYTHON_CLIENT_ALLOCATOR', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'XLA_PYTHON_CLIENT_MEM_FRACTION', 'XLA_FLAGS')
    return {k: os.environ[k] for k in keys if k in os.environ}


def free_gpu():
    """Drop JAX's cached compiled programs (loaded on the GPUs outside the pool) and collect garbage."""
    import gc
    import jax
    jax.clear_caches()
    gc.collect()


def cpu_device():
    """The host CPU as a JAX device, for one-off computations: `with jax.default_device(cpu_device()): ...`"""
    import jax
    return jax.devices('cpu')[0]
