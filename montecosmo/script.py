
import numpy as np
from functools import partial
import matplotlib.pyplot as plt
from scipy.stats import norm
from jax import numpy as jnp, random as jr, jit, vmap, pmap, tree, local_device_count
from pathlib import Path
import os


from montecosmo.model import FieldLevelModel
from montecosmo.utils import h5save, h5load, h5save_tree, h5load_tree
from montecosmo.gpu import free_gpu


def map_chains(fn, n_chains):
    """
    Map `fn` over the `n_chains` leading axis. When the node has >= n_chains GPUs, use `pmap`
    to run one chain per GPU (a NERSC GPU node has 4 -> set n_chains=4 and salloc --gpus 4 to
    get a ~n_chains speedup on the heavy chains); otherwise fall back to jit+vmap (all chains
    batched on a single device), so the same script still runs on a 1-GPU allocation.
    """
    return pmap(fn) if local_device_count() >= n_chains else jit(vmap(fn))


# ---------------------------------------------------------------------------
# Inference steps
#
# The three phases share one model and a fiducial location dict `loc_fid`
# (base params + 'white_mesh' true field + 'count_mesh' observed counts), as
# built and saved (loc_fid.h5) by run/infer.py. Sampler states/configs are
# saved as HDF5 (h5save_tree); per-run samples as HDF5 (h5save). Each phase is
# skipped (loaded) if its files already exist, unless `overwrite` is True.
# ---------------------------------------------------------------------------
def field_warmup(model, chains_dir, n_steps, desired_energy_var, n_chains,
                 scale_field=7/8, seed=43, overwrite=False):
    """
    Field-only warmup: sample the initial density field while every other latent is
    fixed to its fiducial value. Return (state, config, params_start), where params_start
    are the Kaiser-posterior starting points (also reused by `plot_field_warmup`).
    The model is left conditioned on the fixed params and observed counts.
    """
    from montecosmo.samplers import get_mclmc_warmup
    from blackjax.mcmc.integrators import IntegratorState
    from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
    chains_dir = Path(chains_dir)
    state_path, conf_path = chains_dir / "field_warm_state.h5", chains_dir / "field_warm_conf.h5"

    # Fix every latent except the initial field, and condition on the observed counts.
    model.reset()
    model.substitute(model.fiduc | {'count_mesh': model.count_mesh}, from_base=True)
    model.block()

    # one chain per GPU (not all chains on GPU 0, which the warmup then needs whole)
    params_start = map_chains(partial(model.kaiser_post,
                                    # delta_obs=model.count2delta(model.count_mesh),
                                    scale_field=scale_field), n_chains)(jr.split(jr.key(45), n_chains))
    print('\nField warmup params:', list(params_start))

    if not state_path.exists() or overwrite:
        print("Field warmup...")
        warmup_fn = map_chains(get_mclmc_warmup(model.logpdf, n_steps=n_steps, config=None,
                                                desired_energy_var=desired_energy_var,
                                                diagonal_preconditioning=False), n_chains)
        state, config = warmup_fn(jr.split(jr.key(seed), n_chains), params_start)
        del warmup_fn
        h5save_tree(state_path, state)
        h5save_tree(conf_path, config)
    else:
        print("Loading field warmup...")
        state = h5load_tree(state_path, IntegratorState)
        config = h5load_tree(conf_path, MCLMCAdaptationState)
    free_gpu()   # unload the warmup programs before the next phase
    return state, config, params_start


def plot_field_warmup(model, params_start, state, save_dir, prob=(0.68, 0.95)):
    """
    Plot power, transfer and coherence of the field-warmup chains against the true initial
    field `loc_fid['white_mesh']`. Must be called right after `field_warmup` (model still
    conditioned on the fixed params, so `reparam` can recover the base fields).
    """
    from montecosmo.plot import plot_pow, plot_trans, plot_powtranscoh
    from montecosmo.bricks import lin_power_interp
    save_dir = Path(save_dir)

    white_mesh = model.white_mesh
    kpow_true = model.spectrum(white_mesh)
    n_chains = len(tree.leaves(state.position)[0])
    kptc_fn = map_chains(lambda x: model.powtranscoh(white_mesh, model.reparam(x)['white_mesh']), n_chains)
    kptcs_start = tree.map(np.asarray, kptc_fn(params_start))   # one chain per GPU, results on the host
    kptcs_warm = tree.map(np.asarray, kptc_fn(state.position))
    del kptc_fn
    free_gpu()
    # ICs are whitened -> theoretical reference is white noise: flat power = cell volume
    kpow_fid = kptcs_warm[0][0], jnp.ones_like(kptcs_warm[0][0])
    # kpow_fid = kptcs_warm[0][0], lin_power_interp(model.cosmo_fid, kpow=model.lin_kpow)(kptcs_warm[0][0])

    plt.figure(figsize=(12, 4), layout='constrained')
    def plot_kptcs(kptcs, label=None):
        plot_powtranscoh(*kptcs, fill=prob)
        plot_powtranscoh(*tree.map(lambda x: jnp.median(x, 0), kptcs), label=label)
    plot_kptcs(kptcs_start, label='start')
    plot_kptcs(kptcs_warm, label='warm')

    plt.subplot(131)
    plot_pow(*kpow_true, 'k:', label='true')
    plot_pow(*kpow_fid, 'k--', alpha=0.5, label='fiducial')
    plt.legend()
    plt.subplot(132)
    plt.axhline(1., linestyle=':', color='k', alpha=0.5)
    plot_trans(kpow_true[0], (kpow_fid[1] / kpow_true[1])**.5, 'k--', alpha=0.5, label='fiducial')
    plt.subplot(133)
    plt.axhline(model.selec_mesh.mean(), linestyle=':', color='k', alpha=0.5)
    plt.savefig(save_dir / 'field_warm.png', dpi=300)
    plt.close()


def full_warmup(model, obs, state_field, chains_dir, n_steps, desired_energy_var,
                n_chains, tune_mass, eval_per_ess=1e3, seed=43, overwrite=False, overdisp_scalars=0.):
    """
    Full warmup: fix the `obs` params (dict of base values, incl. the observed 'count_mesh' field)
    and sample every other latent, seeding the field from the field-warmup `state_field`. The tuned
    config is collapsed to a single (median) config shared across chains, with trajectory length
    L set from the step size and the target `eval_per_ess`. Leaves the model conditioned on `obs`.
    `overdisp_scalars` > 0 offsets every sampled scalar of the chain starts by a stratified, permuted value in
    [-overdisp_scalars, overdisp_scalars] (in units of scale_fid), so that chains start overdispersed and a stalled
    chain cannot fake R-hat ~ 1.
    """
    from montecosmo.samplers import get_mclmc_warmup
    from blackjax.mcmc.integrators import IntegratorState
    from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
    chains_dir = Path(chains_dir)
    state_path, conf_path = chains_dir / "full_warm_state.h5", chains_dir / "full_warm_conf.h5"

    model.reset()
    model.substitute(obs | {'count_mesh': model.count_mesh}, from_base=True)
    model.block()

    if not state_path.exists() or overwrite:
        print("\nFull warmup...")
        params_warm = map_chains(partial(model.kaiser_post,
                            # delta_obs=model.count2delta(model.count_mesh)
                            ), n_chains)(jr.split(jr.key(45), n_chains))   # one chain per GPU
        params_warm |= state_field.position if 'white_mesh' not in model.data else {}
        if overdisp_scalars > 0:
            rng = np.random.default_rng(seed + 1001)
            offsets = np.linspace(-overdisp_scalars, overdisp_scalars, n_chains)
            for k in sorted(params_warm):
                if k != 'white_mesh_':
                    off = rng.permutation(offsets).reshape((n_chains,) + (1,) * (params_warm[k].ndim - 1))
                    params_warm[k] = params_warm[k] + jnp.asarray(off, dtype=params_warm[k].dtype)
            print(f'Overdispersed scalar starts by +-{overdisp_scalars} scale_fid across {n_chains} chains')
        print('Full warmup params:', list(params_warm))

        warmup_fn = map_chains(get_mclmc_warmup(model.logpdf, n_steps=n_steps, config=None,
                                                desired_energy_var=desired_energy_var,
                                                diagonal_preconditioning=tune_mass), n_chains)
        state, config = warmup_fn(jr.split(jr.key(seed), n_chains), params_warm)
        del warmup_fn
        print_mclmc_config(config, state)

        ss = jnp.median(config.step_size)
        config = MCLMCAdaptationState(L=0.4 * eval_per_ess / 2 * ss, step_size=ss,
                                      inverse_mass_matrix=jnp.median(config.inverse_mass_matrix, 0))
        config = tree.map(lambda x: np.broadcast_to(x, (n_chains, *np.shape(x))), config)
        print_mclmc_config(config, state)

        h5save_tree(state_path, state)
        h5save_tree(conf_path, config)
    else:
        print("\nLoading full warmup...")
        state = h5load_tree(state_path, IntegratorState)
        config = h5load_tree(conf_path, MCLMCAdaptationState)
    free_gpu()   # unload the warmup programs before sampling
    return state, config


def full_run(model, state, config, chains_dir, n_samples, n_runs, n_chains,
             thinning=32, seed=42, overwrite=False):
    """
    Full run: sample `n_runs` runs of `n_samples` (thinned) samples each, saving each run as
    `run_{i}.h5` and the latest state as `run_last_state.h5`. If a previous `run_last_state.h5`
    exists (and not `overwrite`), resume from it at the first missing run. The model must already
    be conditioned on `obs` (as left by `full_warmup`).
    """
    from tqdm import tqdm
    from montecosmo.samplers import get_mclmc_run
    from blackjax.mcmc.integrators import IntegratorState
    chains_dir = Path(chains_dir)
    last_path = chains_dir / "run_last_state.h5"

    start = 1
    if last_path.exists() and not overwrite:
        state = h5load_tree(last_path, IntegratorState)
        while (chains_dir / f"run_{start}.h5").exists() and start <= n_runs:
            start += 1
        print(f"Resuming at run {start}...")

    print("Running...")
    run_fn = map_chains(get_mclmc_run(model.logpdf, n_samples, thinning=thinning, progress_bar=False), n_chains)
    key = jr.key(seed)
    for _ in range(1, start): # advance key so resumed runs use fresh randomness
        key, _ = jr.split(key, 2)

    for i_run in tqdm(range(start, n_runs + 1)):
        print(f"run {i_run}/{n_runs}")
        key, run_key = jr.split(key, 2)
        state, samples = run_fn(jr.split(run_key, n_chains), state, config)

        print("MSE per dim:", jnp.mean(samples['mse_per_dim'], 1), '\n')
        h5save(chains_dir / f"run_{i_run}.h5", {k: np.asarray(v) for k, v in samples.items()})
        h5save_tree(last_path, state)
    del run_fn
    free_gpu()   # unload the sampling program before postprocessing
    return state


# ---------------------------------------------------------------------------
# Chains post-processing
# ---------------------------------------------------------------------------
def make_chains(save_dir, start=1, end=100, thinning=1, reparb=False, prefix=""):
    from montecosmo.chains import Chains
    from montecosmo.plot import plot_pow, plot_trans, plot_coh, plot_powtranscoh, theme, SetDark2
    from getdist import plots
    import sys
    save_dir = Path(save_dir)
    sys.stdout = sys.stderr = open(save_dir / "run.out", "a", buffering=1)
    chains_dir = save_dir / "chains"

    model = FieldLevelModel.load(save_dir / "model.yaml")
    obs = h5load(save_dir / "obs.h5")
    white_mesh = model.white_mesh
    infer_init = 'white_mesh' not in obs # init field sampled (self) vs fixed (fixedic)
    markers = {k: float(np.squeeze(v)) for k, v in model.fiduc.items() if np.ndim(np.squeeze(v)) == 0}
    model.substitute(obs, from_base=True) # reparam override the sampled ones
    # mask_chains = np.array([0,2,3])
    mask_chains = ...

    transforms = [
                #   lambda x: x[:,30:],
                  lambda x: x[mask_chains],
                partial(Chains.thin, thinning=thinning),                     # thin the chains
                model.reparam_chains,                                 # reparametrize sample variables into base variables
                # model.reparam_bias if reparb else lambda x: x,        # reparametrize bias parameters
                partial(model.powtranscoh_chains, names='white_mesh' if infer_init else [], mesh0=white_mesh),   # compute mesh statistics
                partial(Chains.choice, n=10, names=['init','init_']), # subsample mesh
                ]
    chains = model.load_runs(chains_dir, start, end, transforms=transforms, batch_ndim=2)
    chains.save(chains_dir / f"{prefix}chains.h5")
    print(chains.shape, '\n')

    # gdsamp = chains.prune()[list(model.groups)+['~white_mesh']].flatten().to_getdist()
    try: # getdist KDE can choke on too-few/degenerate samples; never let a plot kill postprocessing
        gdsamp = chains.prune()[list(model.groups) + (['~white_mesh'] if infer_init else [])].to_getdist()
        gdplt = plots.get_subplot_plotter(width_inch=7)
        gdplt.triangle_plot(roots=[gdsamp],
                        title_limit=1,
                        filled=True,
                        markers=markers,
                        contour_colors=[SetDark2(0)],)
        plt.savefig(save_dir / f"{prefix}triangle.png", dpi=300)
    except Exception as e:
        print(f"WARNING: triangle plot skipped ({type(e).__name__}: {e})")



    if infer_init: # init-field reconstruction plot only when the init field is sampled
        from montecosmo.bricks import lin_power_interp
        from montecosmo.utils import chreshape, r2chshape
        mesh_obs = jnp.fft.rfftn(model.count2delta(obs['count_mesh']))
        mesh_obs = jnp.fft.irfftn(chreshape(mesh_obs, r2chshape(model.init_shape)))
        kptc_obs = model.powtranscoh(white_mesh, mesh_obs)

        kpow_ref = model.spectrum(white_mesh)
        # ICs are whitened -> theoretical reference is white noise: flat power = cell volume
        kpow_fid = kptc_obs[0], jnp.ones_like(kptc_obs[0])
        # kpow_fid = kptc_obs[0], lin_power_interp(model.cosmo_fid, kpow=model.lin_kpow)(kptc_obs[0])
        plt.figure(figsize=(12, 4), layout='constrained')
        def plot_kptcs(kptcs, label=None, i_color=0):
            plot_powtranscoh(*kptcs, fill=(0.68, 0.95), color=SetDark2(i_color))
            plot_powtranscoh(*tree.map(lambda x: jnp.median(x, 0), kptcs),
                             color=SetDark2(i_color), label=label)

        plt.subplot(131)
        plot_pow(*kpow_ref, 'k:', label='true')
        plot_pow(*kpow_fid, 'k--', alpha=0.5, label='fiducial')
        plt.subplot(132)
        plt.axhline(1., linestyle=':', color='k', alpha=0.5)
        plot_trans(kpow_ref[0], (kpow_fid[1] / kpow_ref[1])**.5, 'k--', alpha=0.5, label='fiducial')
        plt.subplot(133)
        plt.axhline(model.selec_mesh.mean(), linestyle=':', color='k', alpha=0.5)
        plot_coh(kptc_obs[0], kptc_obs[3], 'k--', alpha=0.5, label='obs')

        kptcs = tree.map(jnp.concatenate, chains['kptc_white_mesh'])
        plot_kptcs(kptcs, label='post')
        plt.subplot(131)
        plt.legend()
        plt.savefig(save_dir / f"{prefix}kptc.png", dpi=300)



    transforms = [
                  lambda x: x[mask_chains],
                partial(Chains.thin, thinning=thinning),                     # thin the chains
                partial(Chains.choice, n=10, names=['init','init_']), # subsample mesh
                ]
    chains = model.load_runs(chains_dir, 1, 100, transforms=transforms, batch_ndim=2)
    chains.save(chains_dir / f"{prefix}chains_.h5")
    print(chains.shape, '\n')

    plt.figure(figsize=(12,12))
    chains.print_summary()
    chains.prune().flatten().plot(list(model.groups_)+['logdensity'])
    # chains.prune().flatten().plot(['fNL_','fNL_bp_', 'fNL_bpd_'])
    plt.savefig(save_dir / f"{prefix}chains_.png", dpi=300)



    if infer_init: # per-mode mesh statistics chains only when the init field is sampled
        transforms = [
                    partial(Chains.thin, thinning=64),
                    model.reparam_chains,
                    # model.reparam_bias if reparb else lambda x: x,
                    partial(model.powtranscoh_chains, names='white_mesh', mesh0=white_mesh),
                    ]
        chains = model.load_runs(chains_dir, 1, 100, transforms=transforms, batch_ndim=2)
        chains.save(chains_dir / f"{prefix}chains_mesh.h5")
        print(chains.shape, '\n')




def make_logdf_mesh(save_dir, start=1, end=100, thinning=1, prefix="", site='count_mesh', n_chunk=None):
    """
    Per-voxel likelihood of the observed `site` (default 'count_mesh') over the chains.

    Reload the model and condition it exactly as during sampling: observe the counts and fix every
    base param (and the init field) to its fiducial value -- the chains, in sample space, override
    the inferred sites when passed to `logdf_mesh`. Thin the chains by `thinning`, then for each
    (chain, sample) evaluate model.logdf_mesh -> (logpdf, logcdf) of `site`, and save both mesh
    chains to chains/{prefix}logdf_mesh.h5. Chains are distributed with `map_chains` (one per GPU
    when enough are allocated). Raise `thinning` if the file gets too big.
    """
    from montecosmo.chains import Chains
    import sys
    save_dir = Path(save_dir)
    sys.stdout = sys.stderr = open(save_dir / "run.out", "a", buffering=1)
    chains_dir = save_dir / "chains"

    model = FieldLevelModel.load(save_dir / "model.yaml")
    obs = h5load(save_dir / "obs.h5")

    model.reset()
    # condition as during sampling: observe base params, white_mesh, count_mesh;
    # the chains (sample space) override the inferred sites when passed to logdf_mesh.
    model.substitute(obs, from_base=True)
    model.block()

    chains = model.load_runs(chains_dir, start, end,
                             transforms=[partial(Chains.thin, thinning=thinning)], batch_ndim=2)
    samp_names = set().union(*model.groups_.values()) # sample-space latent site names
    params = {k: chains.data[k] for k in samp_names if k in chains.data} # drop diagnostics (logdensity, ...)
    print(f"logdf_mesh on { {k: jnp.shape(v) for k, v in params.items()} }")

    n_chains = jnp.shape(next(iter(params.values())))[0]
    per_chain = vmap(lambda p: model.logdf_mesh(p, site=site)) # vmap over samples within a chain
    mapped = map_chains(per_chain, n_chains) # pmap over chains, one per GPU
    if n_chunk is None:
        logpdf_mesh, logcdf_mesh = mapped(params)
        logpdf_mesh, logcdf_mesh = np.asarray(logpdf_mesh), np.asarray(logcdf_mesh)
    else:
        # Evaluate `n_chunk` samples at a time and accumulate on the host, so device memory scales
        # with n_chunk instead of with the whole chain. The last (smaller) chunk costs one recompile.
        n_samp = jnp.shape(next(iter(params.values())))[1]
        logpdf_mesh = logcdf_mesh = None
        for i in range(0, n_samp, n_chunk):
            sub = {k: v[:, i:i + n_chunk] for k, v in params.items()}
            p_, c_ = mapped(sub)
            p_, c_ = np.asarray(p_), np.asarray(c_)
            if logpdf_mesh is None:
                logpdf_mesh = np.empty((n_chains, n_samp, *p_.shape[2:]), dtype=p_.dtype)
                logcdf_mesh = np.empty_like(logpdf_mesh)
            logpdf_mesh[:, i:i + n_chunk] = p_
            logcdf_mesh[:, i:i + n_chunk] = c_
            print(f"  logdf_mesh samples {i}-{i + p_.shape[1]}/{n_samp}", flush=True)
            del p_, c_
    h5save(chains_dir / f"{prefix}logdf_mesh.h5",
           {'logpdf_mesh': logpdf_mesh, 'logcdf_mesh': logcdf_mesh})
    print(f"saved {prefix}logdf_mesh.h5: logpdf/logcdf shape {tuple(logpdf_mesh.shape)}\n")
    sys.stdout.flush()



def make_posterior_pred(save_dir, start=1, end=100, thinning=1, n_chunk=32, prefix=""):
    """
    Posterior predictive of the observed counts over the chains.

    Reload the model and condition it as during sampling EXCEPT on 'count_mesh', so the likelihood
    draws fresh counts. For each (chain, sample), rerun the model conditioned on the chain latents
    (sample space), exposing only 'intens_mesh' (the expected counts) and 'count_mesh' (a fresh
    likelihood draw), and save both mesh chains to chains/{prefix}pred_mesh.h5. Chains are
    distributed with `map_chains` (one per GPU when enough are allocated). Thin the chains by
    `thinning` (the file grows fast: 2 x final_shape meshes per kept sample) and predict by chunks
    of `n_chunk` samples to bound memory.
    """
    from montecosmo.chains import Chains
    import sys
    save_dir = Path(save_dir)
    sys.stdout = sys.stderr = open(save_dir / "run.out", "a", buffering=1)
    chains_dir = save_dir / "chains"

    model = FieldLevelModel.load(save_dir / "model.yaml")
    obs = h5load(save_dir / "obs.h5")

    model.reset()
    # condition as during sampling but do NOT observe the counts: count_mesh is resampled.
    # No model.block() here: blocking the instance would hide sites from predict's conditioning.
    model.substitute({k: v for k, v in obs.items() if k != 'count_mesh'}, from_base=True)

    chains = model.load_runs(chains_dir, start, end,
                             transforms=[partial(Chains.thin, thinning=thinning)], batch_ndim=2)
    samp_names = set().union(*model.groups_.values()) # sample-space latent site names
    params = {k: chains.data[k] for k in samp_names if k in chains.data} # drop diagnostics (logdensity, ...)
    print(f"posterior_pred on { {k: jnp.shape(v) for k, v in params.items()} }")

    n_chains, n_samples = jnp.shape(next(iter(params.values())))[:2]
    # map_chains: pmap one chain per GPU (batch_ndim=1 -> vmap over samples within a chain);
    # still chunk over samples and offload each chunk to host to bound device memory.
    pred_chunk = map_chains(lambda seed, chunk: model.predict(
        seed=seed, samples=chunk, batch_ndim=1, expose=['intens_mesh', 'count_mesh']), n_chains)
    preds = []
    for i in range(0, n_samples, n_chunk):
        chunk = tree.map(lambda v: v[:, i:i + n_chunk], params) # (n_chains, <=n_chunk, ...)
        pred = pred_chunk(jr.split(jr.fold_in(jr.key(46), i), n_chains), chunk)
        preds.append({k: np.asarray(v) for k, v in pred.items()})
    preds = {k: np.concatenate([p[k] for p in preds], axis=1) for k in preds[0]}
    h5save(chains_dir / f"{prefix}pred_mesh.h5", preds)
    print(f"saved {prefix}pred_mesh.h5: intens/count shape {np.shape(preds['count_mesh'])}\n")
    sys.stdout.flush()


def plot_posterior_pred(save_dir, prefix="", prob=(0.68, 0.95), n_max_pdf=2**13):
    """
    Posterior-predictive checks from chains/{prefix}pred_mesh.h5 (see make_posterior_pred)
    against the observed counts:

    * {prefix}pred_count.png : posterior count_mesh draws vs observed counts, as delta
      (count2delta). Row 1: power / transfer / coherence (plot_powtranscoh, fill over draws,
      observed spectrum dotted). Row 2: quadrupole and hexadecapole (fill, observed dotted)
      and value pdf (kde, fill, observed dotted).
    * {prefix}pred_noise.png : data noise intens_mesh - observed count_mesh (draws over the
      intens_mesh posterior), compared with the model's own noise intens_mesh - predicted
      count_mesh. Subplots: noise power (mse_wave), density-dependence (mse_value binned by
      intens_mesh value, Poisson reference dotted), and noise pdf (kde, fill).
    """
    from montecosmo.plot import plot_pow, plot_trans, plot_coh, plot_powtranscoh, plot_pdf, SetDark2, theme
    from montecosmo.bdec import credint
    import sys
    theme(usetex=True, font_size=15)
    save_dir = Path(save_dir)
    sys.stdout = sys.stderr = open(save_dir / "run.out", "a", buffering=1)
    chains_dir = save_dir / "chains"

    model = FieldLevelModel.load(save_dir / "model.yaml")
    obs = h5load(save_dir / "obs.h5")
    delta_obs = obs['count_mesh']
    pred = h5load(chains_dir / f"{prefix}pred_mesh.h5")
    # flatten (chain, sample) into a single draw axis
    delta_intens = pred['intens_mesh'].reshape(-1, *pred['intens_mesh'].shape[2:])
    delta = pred['count_mesh'].reshape(-1, *pred['count_mesh'].shape[2:])
    delta_obs = model.count2delta(delta_obs)
    delta = jit(vmap(model.count2delta))(delta)
    delta_intens = jit(vmap(model.count2delta))(delta_intens)
    print(f"posterior pred plots on {len(delta)} draws")

    # 1. Posterior predictive counts vs observed counts
    kptcs = jit(vmap(lambda m: model.powtranscoh(delta_obs, m)))(delta)
    kpow_obs = model.spectrum(delta_obs)
    kpoles_obs = model.spectrum(delta_obs, ells=(0, 2, 4))
    kpoles = jit(vmap(lambda m: model.spectrum(m, ells=(0, 2, 4))))(delta)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout='constrained')
    plot_powtranscoh(*kptcs, fill=prob, color=SetDark2(0), axes=axes[0])
    plot_powtranscoh(*tree.map(lambda x: jnp.median(x, 0), kptcs), color=SetDark2(0), label='Pred', axes=axes[0])
    plt.sca(axes[0, 0])
    plot_pow(*kpow_obs, 'k:', label='Obs')
    plt.legend()
    plt.sca(axes[0, 1]), plt.axhline(1., linestyle=':', color='k', alpha=0.5)
    plt.sca(axes[0, 2]), plt.axhline(1., linestyle=':', color='k', alpha=0.5)

    kpoles_med = tree.map(lambda x: jnp.median(x, 0), kpoles[1]) # spectrum with ells returns {ell: pow}
    for i_ell, ell in enumerate((2, 4)):
        plt.sca(axes[1, i_ell])
        plot_pow(kpoles[0], kpoles[1], ell=ell, fill=prob, color=SetDark2(0))
        plot_pow(kpoles[0][0], kpoles_med, ell=ell, color=SetDark2(0), label='Pred')
        plot_pow(kpoles_obs[0], kpoles_obs[1], 'k:', ell=ell, label='Obs')
        # if i_ell == 0:
        #     plt.legend()
    plt.sca(axes[1, 2])
    plot_pdf(delta, fill=prob, vlim=1e-4, n_max=n_max_pdf, color=SetDark2(0))
    plot_pdf(delta_obs, 'k:', vlim=1e-4, n_max=n_max_pdf)
    plt.yscale('log'),
    plt.xlabel(r"$\delta$"), plt.ylabel(r"$\mathrm{p}(\delta)$")
    plt.savefig(save_dir / f"{prefix}pred_count.pdf", dpi=300)
    plt.close()


    # 2. Noise: intens_mesh - counts, for observed counts (data noise) vs predicted counts
    # (the noise the likelihood assumes). Both binned/evaluated per intens_mesh draw.
    noise_obs = delta_intens - delta_obs   # (n_draws, *final_shape)
    noise_pred = delta_intens - delta

    kmses = {}
    kmses['Obs'] = jit(vmap(lambda m1: model.mse_wave(delta_obs, m1)[1:]))(jnp.asarray(delta_intens))
    kmses['Pred'] = jit(vmap(lambda m0, m1: model.mse_wave(m0, m1)[1:]))(jnp.asarray(delta), jnp.asarray(delta_intens))

    # common value-space bin edges from the pooled intens draws (quantile-spaced)
    vmses = {}
    for lab, ms0 in [('Obs', len(delta_intens) * [delta_obs]), ('Pred', delta)]:
        vcurves = [model.mse_value(m1, m0, vedges=32, min_count=None)[1:]
                   for m0, m1 in zip(ms0, delta_intens)]
        vmses[lab] = tree.map(lambda *xs: np.stack(xs), *vcurves)

    plt.figure(figsize=(12, 4), layout='constrained')
    plt.subplot(131)
    for i, lab in enumerate(kmses):
        plot_trans(*kmses[lab], fill=prob, color=SetDark2(i))
        plt.plot(kmses[lab][0][0], jnp.median(kmses[lab][1], 0), color=SetDark2(i), label=lab)
    plt.axhline(model.cell_length**3 / model.count_fid, linestyle=':', color='k', label='Shot')
    plt.ylabel(r"$\sigma^2[\Delta](k)$ [Mpc/$h$]$^3$")
    plt.yscale('log')
    plt.legend()

    plt.subplot(132)
    for i, lab in enumerate(vmses):
        vmean, mse = vmses[lab]
        plot_trans(vmean, mse, fill=prob, color=SetDark2(i))
        plt.plot(vmean[0], np.median(mse, 0), color=SetDark2(i), label=lab)
    plt.ylim(plt.ylim())
    plt.plot(vmean[0], (1 + vmean[0]) * model.cell_length**3 / model.count_fid, 'k:', label='Shot')
    # plt.xscale('log'), 
    plt.yscale('log')
    plt.xlabel(r"$\delta$"), plt.ylabel(r"$\sigma^2[\Delta](\delta)$ [Mpc/$h$]$^3$")
    # plt.legend()

    plt.subplot(133)
    for i, (lab, noise) in enumerate([('Obs', noise_obs), ('Pred', noise_pred)]):
        plot_pdf(noise, fill=prob, vlim=1e-4, n_max=n_max_pdf, color=SetDark2(i))
    xlim = plt.xlim()
    plt.xlim(xlim)
    xs = np.linspace(*xlim, 100)
    pdfs = norm.pdf(xs, loc=0., scale=(1 / model.count_fid)**.5)
    plt.plot(xs, pdfs, 'k:', label='Shot')
    plt.xlabel(r"$\Delta$"), plt.ylabel(r"$\mathrm{p}(\Delta)$")
    plt.yscale('log')
    # plt.legend()
    plt.savefig(save_dir / f"{prefix}pred_noise.pdf", dpi=300)
    plt.close()
    print(f"saved {prefix}pred_count.pdf and {prefix}pred_noise.pdf\n")
    sys.stdout.flush()


def compare_chains(load_dirs, labels, save_dir="./"):
    from montecosmo.chains import Chains
    from montecosmo.plot import plot_pow, plot_trans, plot_coh, plot_powtranscoh, theme, SetDark2
    from getdist import plots

    save_dir = Path(save_dir)
    chainss = []
    gdsamps = []
    for load_dir, label in zip(load_dirs, labels):
        model = FieldLevelModel.load(load_dir / "model.yaml")
        obs = h5load(load_dir / 'obs.h5')
        chains = Chains.load(load_dir / "chains/chains.h5")
        print('\n', chains.shape)
        gdsamp = chains.prune()[list(model.groups)+['~white_mesh']].to_getdist(label)
        # gdsamp = chains.prune()[['bias','png']+['~white_mesh']].to_getdist(label)
        chainss.append(chains)
        gdsamps.append(gdsamp)


    gdplt = plots.get_subplot_plotter(width_inch=7)
    gdplt.triangle_plot(roots=gdsamps,
                    title_limit=1,
                    # filled=True,
                    filled=3*[True]+3*[False],
                    # markers=loc_fid,
                    # markers={k:v for k,v in loc_fid.items() if k in ['fNL', 'fNL_bp', 'fNL_bpd']},
                    contour_colors=[SetDark2(i) for i in range(3)]+[SetDark2(i) for i in range(3)],
                    contour_ls=3*['-']+3*['--']+3*[':']+3*['-.'],
                    )
    plt.savefig(save_dir / f"triangle_{'_'.join(labels)[:200]}.png", dpi=300)



    mesh_ref = model.white_mesh
    kpow_ref = model.spectrum(mesh_ref)
    plt.figure(figsize=(12, 4), layout='constrained')
    def plot_kptcs(kptcs, label=None, i_color=0):
        color = SetDark2(i_color)
        plot_powtranscoh(*kptcs, fill=0.68, color=color)
        plot_powtranscoh(*kptcs, fill=0.95, color=color)
        plot_powtranscoh(*tree.map(lambda x: jnp.median(x, 0), kptcs), color=color, label=label)

    plt.subplot(131)
    plot_pow(*kpow_ref, 'k:', label='true')
    plt.subplot(132)
    plt.axhline(1., linestyle=':', color='k', alpha=0.5)
    plt.subplot(133)
    plt.axhline(model.selec_mesh.mean(), linestyle=':', color='k', alpha=0.5)

    for i, (chains, label) in enumerate(zip(chainss, labels)):
        kptcs = tree.map(jnp.concatenate, chains['kptc'])
        plot_kptcs(kptcs, label=label, i_color=i)
    plt.subplot(131)
    plt.legend()
    plt.savefig(save_dir / f"kptc_{'_'.join(labels)[:200]}.png", dpi=300)



def print_mclmc_config(config, state):

    print("\nss: ", config.step_size)
    print("L: ", config.L)

    from jax.flatten_util import ravel_pytree
    _, unrav_fn = ravel_pytree(tree.map(lambda x:x[0], state.position))
    invmm = vmap(unrav_fn)(config.inverse_mass_matrix)
    print("invmm mean:", tree.map(lambda x: x.mean(range(1, x.ndim)), invmm))
    if 'white_mesh_' in invmm:
        print("invmm white_mesh_ std:", tree.map(lambda x: x.std(range(1, x.ndim)), invmm)['white_mesh_'])
    # print("invmm nan count:", tree.map(lambda x: jnp.isnan(x).sum(range(1, x.ndim)), invmm))
