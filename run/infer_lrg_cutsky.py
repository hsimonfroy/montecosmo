#!/usr/bin/env python
"""
Field-level inference of local PNG on a cut-sky LRG light-cone mock (DESI DR2 NGC-like), with the configuration that gave
unbiased fNL on the 12 AbacusSummit huge LRG mocks at k_max = 0.1 h/Mpc (see README, "Cut-sky LRG inference").

The register is a whitened one (lik_type='white_gauss'): besides the usual register fields, it holds
    white_count_mesh  objects painted with weight nbar^-1/2, plus a unit white-noise fill outside the footprint,
    sqrt_selec_mesh   sqrt(nbar) on the paint mesh,
    white_E0_mesh     V S_N[sqrt(nbar)] on the final mesh,
    white_cov_mesh    the footprint indicator, Fejer-smoothed on the final mesh (observed cells: > white_edge).

Usage, on a GPU node (one chain per GPU):
    python -u infer_lrg_cutsky.py <register.h5> <save_dir> [freeic|fixic] [n_runs] [thinning] [n_samples]
    python -u infer_lrg_cutsky.py <register.h5> <save_dir> check     # build, one log-density and gradient, on any device
"""
import os
import sys
from pathlib import Path

import numpy as np

# Light-cone bias evolution around z_eff (DESI b(z) shape), slopes fitted on the whole-box HOD and fixed
Z_EFF = 0.80
B1_FID_ZEFF = 1.1347   # b1^L(z_eff), reference of the evolution of b2, bs2 and PNG biases
SLOPES = {'b1p': 0.2445, 'b2p': 0.5771, 'bs2p': 0.0670}

# Fiducial values (starting points and preconditioning); noise fixed to its value measured on the HOD thinned to the
# cut-sky density, at the nbar^2-weighted z_eff (s_e: Poisson = 1; s_ed: relative modulation of the variance)
FIDUC = {'b1': 1.135, 'b2': 0.328, 'bs2': -0.099, 'b3': 0., 'bds2': 0., 'bs3': 0., 'bn2': 0., 'bnpar': -8.0,
         'fNL': 0., 'fNL_bp': 0., 'fNL_bpd': 0., 'pp': 1.0, 'fNL_bpd2': 0., 'fNL_bps2': 0., 'fNL_bn2p': 0.,
         's_e': 0.83, 's_k2e': 9.2, 's_ed': 0.59, 'alpha_iso': 1., 'alpha_ap': 1.} | SLOPES
# Expected posterior stds at k_max = 0.1 h/Mpc (sample-space scaling)
SCALE_FID = {'b1': 1.8e-2, 'b2': 5e-2, 'bs2': 8.5e-2, 'bn2': 1., 'bnpar': 3.4, 'fNL_bp': 55., 'fNL_bpd': 140.}
# Fixed parameters (besides the observed counts, and the ICs for fixic)
FIXED = ['alpha_iso', 'alpha_ap', 'Omega_m', 'sigma8', 'fNL', 'pp', 'ngbars', *SLOPES,
         'b3', 'bds2', 'bs3', 'fNL_bpd2', 'fNL_bps2', 'fNL_bn2p', 's_e', 's_k2e', 's_ed', 's_e2', 's_ep', 's_kmu2e']


def build(register):
    from montecosmo.model import FieldLevelModel, default_config
    latents = default_config['latents'] | {
        'b1p': {'group': 'bias', 'label': r"{b}_1'", 'loc': 0., 'scale': 1e3, 'scale_fid': 0.1},
        'b2p': {'group': 'bias', 'label': r"{b}_2'", 'loc': 0., 'scale': 1e3, 'scale_fid': 0.1},
        'bs2p': {'group': 'bias', 'label': r"{b}_{s^2}'", 'loc': 0., 'scale': 1e3, 'scale_fid': 0.1},
    }
    latents = {k: v | ({'scale_fid': SCALE_FID[k]} if k in SCALE_FID else {}) for k, v in latents.items()}
    latents = FieldLevelModel.new_latents_from_loc(latents, {k: v for k, v in FIDUC.items() if k in latents}, update_prior=True)
    # EFT naturalness prior on the higher-derivative bias, b_nabla2 ~ N(0, 1) (Mpc/h)^2; FoG b_npar left free
    latents['bn2'] = latents['bn2'] | {'loc': 0., 'loc_fid': 0., 'scale': 1., 'scale_fid': 1.}

    model = FieldLevelModel(**default_config | {
        'register': register, 'latents': latents, 'n_rbins': 1,
        'evolution': 'lpt', 'lpt_order': 2, 'evol_oversamp': 1.5, 'ptcl_oversamp': 1.5,
        'png_type': 'fNL_bias', 'add_ic_png': False,
        'b1_zeff': Z_EFF, 'b1_fid_zevol': B1_FID_ZEFF, 'a_fid': 1. / (1. + Z_EFF),
        'lik_type': 'white_gauss', 'white_kmin': 0.002, 'kaiser_band_limit': True,
    })
    model.white_kmax = float(model.k_nyquist) # likelihood on |k| < k_Nyq: drop the corners of the cubic band
    return model


def obs_dict(model, fixic):
    params = model.fiduc | {'white_mesh': model.white_mesh, 'count_mesh': model.count_mesh}
    fixed = ['count_mesh', *FIXED] + (['white_mesh'] if fixic else [])
    return {k: params[k] for k in fixed if k in params}


def check(register):
    import jax, jax.random as jr
    model = build(register)
    print(model)
    model.substitute(obs_dict(model, fixic=False), from_base=True)
    model.block()
    x = model.kaiser_post(jr.key(45))
    v, g = jax.jit(jax.value_and_grad(model.logpdf))(x)
    print('sampled:', sorted(x), '\nlogpdf:', float(v), '\nfinite gradient:', all(bool(np.all(np.isfinite(gi))) for gi in g.values()))


def infer(register, save_dir, fixic=False, n_runs=8, thinning=16, n_samples=64,
          n_steps_field=4096, dev_field=1e-5, n_steps_full=4096, dev_full=1e-7, overdisp=1.5):
    from montecosmo.gpu import setup_gpu
    setup_gpu()
    from jax import config as jconfig, devices
    from montecosmo.utils import h5save
    from montecosmo.script import field_warmup, plot_field_warmup, full_warmup, full_run, make_chains

    save_dir = Path(save_dir)
    chains_dir = save_dir / 'chains'
    chains_dir.mkdir(parents=True, exist_ok=True)
    jconfig.update('jax_compilation_cache_dir', str(save_dir.parent / 'jax_cache'))
    jconfig.update('jax_persistent_cache_min_entry_size_bytes', -1)
    jconfig.update('jax_persistent_cache_min_compile_time_secs', 10)
    n_chains = len(devices())

    model = build(register)
    print(model)
    model.save(save_dir / 'model.yaml')
    obs = obs_dict(model, fixic)
    h5save(save_dir / 'obs.h5', obs)

    state = None
    if not fixic:
        state, _, params_start = field_warmup(model, chains_dir, n_steps=n_steps_field, desired_energy_var=dev_field, n_chains=n_chains)
        plot_field_warmup(model, params_start, state, save_dir)
    state, config = full_warmup(model, obs, state, chains_dir, n_steps=n_steps_full, desired_energy_var=dev_full,
                                n_chains=n_chains, tune_mass=True, overdisp_scalars=0. if fixic else overdisp)
    full_run(model, state, config, chains_dir, n_samples=n_samples, n_runs=n_runs, n_chains=n_chains, thinning=thinning)
    make_chains(save_dir, start=1, end=n_runs)


if __name__ == '__main__':
    from jax import config as jconfig
    jconfig.update('jax_enable_x64', True)
    register, save_dir, mode = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else 'freeic')
    if mode == 'check':
        check(register)
    else:
        kw = {k: int(v) for k, v in zip(('n_runs', 'thinning', 'n_samples'), sys.argv[4:7])}
        infer(register, save_dir, fixic=(mode == 'fixic'), **kw)
