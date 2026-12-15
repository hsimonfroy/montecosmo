from functools import partial
import numpy as np
from jax import numpy as jnp, random as jr, grad, vmap, lax
from jax.scipy.spatial.transform import Rotation

from jax_cosmo import Cosmology, background, constants, power
# from scipy.interpolate import SmoothSphereBivariateSpline

from montecosmo.utils import std2trunc, trunc2std, rg2cgh, cgh2rg, ch2rshape, r2chshape, safe_div, nvmap, cart2radecrad, radecrad2cart, chreshape, scale_shape
from montecosmo.nbody import rfftk, invlaplace_hat, gradient_hat, a2g, g2a, a2f, a2chi, chi2a, paint, read, nufft
from montecosmo.metrics import naive_mu2_delta, optim_mu2_delta

#############
# Cosmology #
#############
# [Planck2015 XIII](https://arxiv.org/abs/1502.01589) Table 4 final column (best fit)
Planck15 = partial(Cosmology,
    Omega_c=0.2589,
    Omega_b=0.0486,
    Omega_k=0.0,
    h=0.6774,
    n_s=0.9667,
    sigma8=0.8159,
    w0=-1.0,
    wa=0.0,)

# [Planck 2018 VI](https://arxiv.org/abs/1807.06209) Table 2 final column (best fit)
Planck18 = partial(Cosmology,
    # Omega_m = 0.3111
    Omega_c=0.2607,
    Omega_b=0.0490,
    sigma8=0.8102,
    Omega_k=0.0,
    h=0.6766,
    n_s=0.9665,
    w0=-1.0,
    wa=0.0,)

# from cosmoprimo.fiducial import AbacusSummit; AbacusSummit(0).get_params('cosmology')
AbacusSummit0 = partial(Cosmology,
    # Omega_m = 0.3151917236644108
    # Omega_cb = 0.3137721
    Omega_c=0.26447041,
    Omega_b=0.04930169,
    sigma8=0.8076353990239834,
    Omega_k=0.0,
    h=0.6736,
    n_s=0.9649,
    w0=-1.0,
    wa=0.0,)


def get_cosmology(**cosmo) -> Cosmology:
    """
    Return full cosmology object from cosmological params.
    """
    ref_cosmo = AbacusSummit0
    return ref_cosmo(Omega_c=cosmo['Omega_m'] - ref_cosmo.keywords['Omega_b'], 
                    sigma8=cosmo['sigma8'])
    # return ref_cosmo(Omega_c=cosmo['Omega_c'], Omega_b=cosmo['Omega_b'], 
    #                 sigma8=cosmo['sigma8'])



#########
# Power #
#########
def lin_power(cosmo=Cosmology, a=1., kpow=None, n_interp=256):
    """
    Return the linear matter power spectrum.
    """
    if kpow is None:
        ks = jnp.logspace(-4, 1, n_interp)
        pows = power.linear_matter_power(cosmo, ks, a=a)
    else:
        ks, pows = kpow
        pows = pows * cosmo.sigma8**2
    return ks, pows

def lin_power_interp(cosmo=Cosmology, a=1., kpow=None, n_interp=256):
    """
    Return a light emulation of the linear matter power spectrum.
    The interpolation is either based on `kpow` tabulation (k, pow) normalized to sigma8=1,
    or on Eiseinstein&Hu emulation if `kpow` is None.
    """
    # Interpolate in semilogy space with logspaced k values, correctly handles k==0,
    # as interpolation in loglog space can produce nan gradients
    # logpows = jnp.log(power.linear_matter_power(cosmo, ks, a=a))
    # pow_fn = lambda x: jnp.exp(jnp.interp(x.reshape(-1), ks, logpows, left=-jnp.inf, right=-jnp.inf)).reshape(x.shape)

    # Interpolate in linlin space with logspaced k values, correctly handles k==0,
    ks, pows = lin_power(cosmo, a=a, kpow=kpow, n_interp=n_interp)
    pow_fn = lambda x: jnp.interp(x.reshape(-1), ks, pows, left=0., right=0.).reshape(x.shape)
    return pow_fn

def lin_power_mesh(cosmo:Cosmology, mesh_shape:tuple, box_size, a=1., kpow=None, n_interp=256):
    """
    Return linear matter power spectrum mesh.
    Based on `kpow` tabulation (k, pow) normalized to sigma8=1,
    or on Eiseinstein&Hu emulation if `kpow` is None.
    """
    pow_fn = lin_power_interp(cosmo, a=a, kpow=kpow, n_interp=n_interp)
    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5
    # return pow_fn(kmesh) * np.divide(mesh_shape, box_size).prod() # from [Mpc/h]^3 to cell units
    return pow_fn(kmesh)

def trans_phi2delta_interp(cosmo:Cosmology, a=1.,kpow=None, n_interp=256):
    """
    Return a light emulation of the transfer function from primordial potential to linear matter density field.
    The interpolation is either based on `kpow` tabulation (k, pow) normalized to sigma8=1,
    or on Eiseinstein&Hu emulation if `kpow` is None.
    """
    # NOTE: we could do as in
    # https://github.com/cosmodesi/desilike/blob/52f52698f7d901881724cd10f3bdd446e79a19f3/desilike/theories/galaxy_clustering/primordial_non_gaussianity.py#L84
    # but jax_cosmo has no A_s, so fallback on https://arxiv.org/pdf/1904.08859
    ks, pow_lin = lin_power(cosmo, kpow=kpow, n_interp=n_interp)
    pow_large = ks**cosmo.n_s # primordial power spectrum on large scales
    lin_trans = (pow_lin / pow_large / (pow_lin[0] / pow_large[0]))**.5

    z_md = 10. # in matter-dominated era
    a_md = 1. / (1. + z_md)
    growth_factor_md = a2g(cosmo, a_md) / a_md # constant during matter-dominated era
    normalized_growth_factor = a2g(cosmo, a) / growth_factor_md
    trans = 2. * constants.rh**2 * ks**2 * lin_trans * normalized_growth_factor / (3. * cosmo.Omega_m)
    trans_fn = lambda x: jnp.interp(x.reshape(-1), ks, trans, left=0., right=0.).reshape(x.shape)
    return trans_fn

def add_png(cosmo:Cosmology, fNL, lin_mesh, box_size, kpow=None):
    """
    Add Primordial Non-Gaussianity (PNG) to the linear matter density field (Fourier spaces).
    """
    mesh_shape = ch2rshape(lin_mesh.shape)
    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5
    trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)

    phi = jnp.fft.irfftn(safe_div(lin_mesh, trans_phi2delta))
    phi2 = phi**2
    phi += fNL * (phi2 - phi2.mean())
    return trans_phi2delta * jnp.fft.rfftn(phi)

def white_noise(seed, mesh_shape, box_size):
    """
    Generate a unit-power white noise field, in fourier space, in physical units.
    """
    if isinstance(seed, int):
        seed = jr.key(seed)
    white_mesh = rg2cgh(jr.normal(seed, mesh_shape))
    return white_mesh * np.divide(mesh_shape, box_size).prod()**.5

def white2lin(cosmo:Cosmology, white_mesh, init_shape, box_size, kpow=None):
    """
    Transfer a white noise mesh into a linear matter mesh (Fourier spaces).
    """
    pmesh = lin_power_mesh(cosmo, init_shape, box_size, kpow=kpow)
    return white_mesh * pmesh**.5
    
def lin2white(cosmo:Cosmology, lin_mesh, init_shape, box_size, kpow=None):
    """
    Transfer a linear matter mesh into a white noise mesh (Fourier spaces).
    """
    pmesh = lin_power_mesh(cosmo, init_shape, box_size, kpow=kpow)
    return safe_div(lin_mesh, pmesh**.5)

def lin2phi(cosmo:Cosmology, lin_mesh, box_size, kpow=None):
    """
    Transfer a linear matter mesh into a primordial potential mesh (Fourier spaces).
    """
    mesh_shape = ch2rshape(lin_mesh.shape)
    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5
    trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)
    return safe_div(lin_mesh, trans_phi2delta)

def phi2lin(cosmo:Cosmology, phi_mesh, box_size, kpow=None):
    """
    Transfer a primordial potential mesh into a linear matter mesh (Fourier spaces).
    """
    mesh_shape = ch2rshape(phi_mesh.shape)
    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5
    trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)
    return phi_mesh * trans_phi2delta


##########
# Kaiser #
##########
def kaiser_boost(cosmo:Cosmology, a, mesh_shape, box_size, b1E, fNL_bp=0., png_type=None, los=(0.,0.,0.), kpow=None):
    """
    Return Eulerian Kaiser boost including linear growth, Eulerian linear bias, RSD, and PNG.
    """
    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5
    mumesh = sum(ki * losi for ki, losi in zip(kvec, los))
    mumesh = safe_div(mumesh, kmesh)

    boost = b1E + a2f(cosmo, a) * mumesh**2
    boost = a2g(cosmo, a) * boost
    if png_type is not None:
        trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)
        boost += safe_div(fNL_bp, trans_phi2delta)
    return boost

def kaiser_model(cosmo:Cosmology, a, lin_mesh, box_size, b1E, fNL_bp=0., png_type=None, los=(0.,0.,0.), kpow=None):
    """
    Kaiser model, i.e. growth, Eulerian bias, RSD, and PNG are linear.
    For flat-sky with no light-cone, this linear model is moreover diagonal in Fourier space.
    """
    mesh_shape = ch2rshape(lin_mesh.shape)
    los = jnp.asarray(los)

    if los.shape == (3,) and jnp.shape(a) == (): # flat-sky, no light-cone
        lin_mesh *= kaiser_boost(cosmo, a, mesh_shape, box_size, 
                                  b1E=b1E, fNL_bp=fNL_bp, png_type=png_type, 
                                  los=los, kpow=kpow)
        delta = jnp.fft.irfftn(lin_mesh)
    
    elif los.shape == (3,): # flat-sky, light-cone
        kvec = rfftk(mesh_shape, box_size) # in h/Mpc
        kmesh = sum(ki**2 for ki in kvec)**.5
        mumesh = sum(ki * losi for ki, losi in zip(kvec, los))
        mumesh = safe_div(mumesh, kmesh)

        delta = b1E * jnp.fft.irfftn(lin_mesh) + a2f(cosmo, a) * jnp.fft.irfftn(mumesh**2 * lin_mesh)
        delta = a2g(cosmo, a) * delta
        if png_type is not None:
            trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)
            phi = jnp.fft.irfftn(safe_div(lin_mesh, trans_phi2delta))
            delta += fNL_bp * phi # TODO: fNL_bp(a)?

    else: # curved-sky
        # # 8 FFTs
        # mu2_delta = naive_mu2_delta(lin_mesh, los)
        # delta = jnp.fft.irfftn(lin_mesh)

        # 6 FFTs
        delta, mu2_delta = optim_mu2_delta(lin_mesh, los)

        delta = b1E * delta + a2f(cosmo, a) * mu2_delta
        delta = a2g(cosmo, a) * delta
        if png_type is not None:
            kvec = rfftk(mesh_shape, box_size) # in h/Mpc
            kmesh = sum(ki**2 for ki in kvec)**.5

            trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)
            phi = jnp.fft.irfftn(safe_div(lin_mesh, trans_phi2delta))
            delta += fNL_bp * phi # TODO: fNL_bp(a)

    return 1 + delta


def kaiser_posterior(delta_obs, cosmo:Cosmology, a, box_size, var_noise, b1E, los=(0.,0.,0.)):
    """
    Return posterior mean and std fields of the linear matter field (at a=1) given the observed field,
    by assuming Kaiser model. All fields are in fourier space.
    """
    # Compute linear matter power spectrum
    mesh_shape = ch2rshape(delta_obs.shape)
    pmesh = lin_power_mesh(cosmo, mesh_shape, box_size)
    pmesh *= np.divide(mesh_shape, box_size).prod() # power in cell units
    boost = kaiser_boost(cosmo, a, mesh_shape, box_size, b1E, los=los)

    stds = (pmesh / (1 + boost**2 / var_noise * pmesh))**.5
    means = stds**2 * boost / var_noise * delta_obs
    return means, stds




#####################
# Reparametrization #
#####################
def samp2base(params:dict, config, inv=False, temp=1.) -> dict:
    """
    Transform sample params into base params.
    """
    out = {}
    for in_name, value in params.items():
        name = in_name if inv else in_name[:-1]
        out_name = in_name+'_' if inv else in_name[:-1]

        conf = config[name]
        low, high = conf.get('low', -jnp.inf), conf.get('high', jnp.inf)
        loc_fid, scale_fid = conf['loc_fid'], conf['scale_fid']
        scale_fid = scale_fid * temp**.5

        # Reparametrize
        if not inv:
            if np.any(low != -jnp.inf) or np.any(high != jnp.inf):
                push = lambda x, loc_fid, scale_fid, low, high: \
                    std2trunc(x, loc_fid, scale_fid, low, high)
            else:
                push = lambda x, loc_fid, scale_fid, low, high: \
                    x * scale_fid + loc_fid
        else:
            if np.any(low != -jnp.inf) or np.any(high != jnp.inf):
                push = lambda x, loc_fid, scale_fid, low, high: \
                    trunc2std(x, loc_fid, scale_fid, low, high)
            else:
                push = lambda x, loc_fid, scale_fid, low, high: \
                    (x - loc_fid) / scale_fid
                
        value = jnp.broadcast_to(value, np.shape(loc_fid))
        out[out_name] = nvmap(push, np.ndim(loc_fid))(value, loc_fid, scale_fid, low, high)
    return out


def samp2base_mesh(init:dict, precond, transfer, inv=False, temp=1.) -> dict:
    """
    Transform sample mesh into base mesh, i.e. inital wavevector coefficients.
    """
    assert len(init) <= 1, "init dict should only have one or zero key"
    for in_name, mesh in init.items():
        out_name = in_name+'_' if inv else in_name[:-1]
        transfer *= temp**.5

        # Reparametrize
        if not inv:
            if precond=='real':
                # Sample in real space
                mesh = jnp.fft.rfftn(mesh)

            elif precond in ['fourier','kaiser']:
                # Sample in fourier space
                mesh = rg2cgh(mesh)

            mesh *= transfer # ~ CN(0, Vcell^-1), unit-power white noise
        else:
            mesh = safe_div(mesh, transfer)
            
            if precond=='real':
                mesh = jnp.fft.irfftn(mesh)

            elif precond in ['fourier','kaiser']:
                mesh = cgh2rg(mesh)

        return {out_name:mesh}
    return {}



########
# Bias #
########
def lagrangian_bias(cosmo:Cosmology, pos, a, box_size, lin_mesh, bias, png, 
                       png_type=None, kpow=None, read_order:int=2, a_eff=None, b1_fid_zevol=None,
                       on_grid:bool=False, include_o3:bool=True, include_bn2p:bool=True,
                       return_delta2_lpt:bool=False):
    """
    Return Lagrangian bias expansion weights as in 
    [Assassi+2015](https://arxiv.org/pdf/1510.03723), 
    [Abidi+2018](https://arxiv.org/pdf/1802.07622), 
    [Modi+2020](http://arxiv.org/abs/1910.07097).
    .. math::
        
        w = 1 + b_1 \\delta_L + b_2 \\left(\\delta_L^2 - \\braket{\\delta_L^2}\\right) 
        + b_{s^2} \\left(s^2 - \\braket{s^2}\\right) + b_{\\nabla^2} \\nabla^2 \\delta_L
        + b_{\\phi} f_\\mathrm{NL} \\phi + b_{\\phi \\delta} f_\\mathrm{NL} (\\phi \\delta_L - \\braket{\\phi \\delta_L})

    The mean of each quadratic operator is subtracted per particle growth, <O_0> D(z)^n, with <O_0> the empirical
    mean of the z=0 operator, so that each redshift shell of a light cone is mean-free.

    Light-cone bias evolution, when the effective scale factor `a_eff` is given (fixed slopes bias['b1p', 'b2p', 'bs2p']):
        b_1^L(z) = b_1 + b_1' [(1+z)^2 - (1+z_eff)^2],
        b_2^L(z) = b_2 + b_2' [(b_1^L(z))^2 - (b_1^L(z_eff))^2],
        b_{s^2}^L(z) = b_{s^2} + b_{s^2}' [(b_1^L(z))^2 - (b_1^L(z_eff))^2],
    with b_1^L(z_eff) = `b1_fid_zevol` if given, else the sampled b_1. The PNG biases follow the universal mass function,
    b_phi = 2 delta_c (b_1 - p + 1) and b_phidelta = 2 (delta_c b_2 - b_1), at the fNL given by fNL b_phi(z_eff).

    `on_grid`: particles sit on the mesh nodes (fields are read by reshape). `include_o3` and `include_bn2p` skip
    the third-order and primordial higher-derivative operators when their biases are zero.
    `return_delta2_lpt`: also return the 2LPT source sum_{i<j}(h_ii h_jj - h_ij^2) = delta^2/3 - s^2/2, built from
    the same Hessian FFTs, so that 2LPT does not recompute them.
    """    
    # XXX: Smooth field to mitigate negative weights or use gaussian lagrangian biases?
    b1 = bias['b1'] # 1st
    b2, bs2 = bias['b2'], bias['bs2'] # 2nd
    b3, bds2, bs3 = bias['b3'], bias['bds2'], bias['bs3'] # 3rd
    bn2, bnpar = bias['bn2'], bias['bnpar'] # higher-derivative
    fNL_bp = png['fNL_bp'] # PNG 1st
    fNL_bpd = png['fNL_bpd'] # PNG 2nd
    fNL_bpd2, fNL_bps2 = png['fNL_bpd2'], png['fNL_bps2'] # PNG 3rd
    fNL_bn2p = png['fNL_bn2p'] # PNG higher-derivative

    # Compute utils
    delta = jnp.fft.irfftn(lin_mesh)
    a_ptcl = jnp.squeeze(a)
    growths = a2g(cosmo, a)
    g_sq = growths.squeeze()
    mesh_shape = delta.shape
    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5
    _read_ptcl = (lambda m: m.reshape(-1)) if on_grid else (lambda m: read(pos, m, read_order))

    # Light-cone evolution of b_1, b_2, b_s2 from z_eff
    db1 = db2 = dbs2 = 0.
    if a_eff is not None:
        dz2 = (1.0 / jnp.maximum(a_ptcl, 0.20))**2 - (1.0 / a_eff)**2
        db1 = bias['b1p'] * dz2
        b1_ref = b1 if b1_fid_zevol is None else b1_fid_zevol
        db1sq = db1 * (2.0 * b1_ref + db1)
        if 'b2p' in bias:
            db2 = bias['b2p'] * db1sq
        if 'bs2p' in bias:
            dbs2 = bias['bs2p'] * db1sq

    # Init weights
    weights = 1.

    # Apply b1 and b2, local terms
    delta0_pos = _read_ptcl(delta)
    delta_pos = delta0_pos * g_sq
    delta2_pos = delta_pos**2
    sigma2 = (delta0_pos**2).mean() * g_sq**2
    # delta2_pos -= sigma2 * (1 + 4 * fNL * phi_pos) # if expansion is based on PNGed fields
    delta2_pos -= sigma2
    weights += (b1 + db1) * delta_pos + (b2 + db2) * delta2_pos / 2

    # Employ 5 FFTs to compute shear
    pot = lin_mesh * invlaplace_hat(kvec)
    shear = {}
    for i in range(2):
        nabi = gradient_hat(kvec, i)
        shear[(i, i)] = jnp.fft.irfftn(nabi**2 * pot - lin_mesh / 3)
        for j in range(i+1, 3):
            nabj = gradient_hat(kvec, j)
            shear[(i, j)] = jnp.fft.irfftn(nabi * nabj * pot)
    shear[(2, 2)] = -(shear[(0, 0)] + shear[(1, 1)]) # use traceless condition
    sa, sb, sc = shear[(0, 0)], shear[(1, 1)], shear[(2, 2)]
    sd, se, sf = shear[(0, 1)], shear[(0, 2)], shear[(1, 2)]

    # Apply bshear2, non-local term
    shear2 = sa**2 + sb**2 + sc**2 + 2*(sd**2 + se**2 + sf**2)
    shear20_pos = _read_ptcl(shear2)
    shear2_pos = shear20_pos * g_sq**2
    # shear2_pos -= 2 / 3 * sigma2 * (1 + 4 * fNL * phi_pos) # if expansion is based on PNGed fields
    shear2_pos -= shear20_pos.mean() * g_sq**2 # empirical <s_0^2> (= 2/3 <delta_0^2> in expectation)
    weights += (bs2 + dbs2) * shear2_pos

    if include_o3:
        # Apply b3, local term
        delta3_pos = delta_pos**3
        # delta3_pos -= 3 * sigma2 * delta_pos * (1 + 4 * fNL * phi_pos) # if expansion is based on PNGed fields
        delta3_pos -= 3 * sigma2 * delta_pos
        weights += b3 * delta3_pos / 6

        # Apply bdeltashear2, non-local term
        delta_shear2_pos = delta_pos * shear2_pos
        # delta_shear2_pos -= 2 / 3 * sigma2 * delta_pos # if shear2_pos not already renormalized
        weights += bds2 * delta_shear2_pos

        # Apply bshear3, non-local term
        shear3 = 3 * (sa*(sb*sc - sf**2) - sd*(sd*sc - se*sf) + se*(sd*sf - sb*se)) # = 3 det(shear), using Sarrus rule 3 \diags - 3 /diags
        shear3_pos = _read_ptcl(shear3) * g_sq**3
        weights += bs3 * shear3_pos

    # Apply bnabla2, higher-derivative term
    delta_nab2 = jnp.fft.irfftn( - kmesh**2 * lin_mesh)
    delta_nab2_pos = _read_ptcl(delta_nab2) * g_sq
    weights += bn2 * delta_nab2_pos

    if png_type is not None:
        trans_phi2delta = trans_phi2delta_interp(cosmo, kpow=kpow)(kmesh)
        phi = jnp.fft.irfftn(safe_div(lin_mesh, trans_phi2delta))

        # Light-cone evolution of the PNG biases, at fixed fNL
        if a_eff is not None:
            delta_c = 1.686
            fNL = png['fNL_bp'] / b_phi(b1_ref, pp=png['pp'])
            fNL_bp = fNL_bp + fNL * 2 * delta_c * db1
            fNL_bpd = fNL_bpd + fNL * (2 * delta_c * db2 - 2 * db1)

        # Apply bphi, primordial local term
        phi_pos = _read_ptcl(phi)
        weights += fNL_bp * phi_pos
        
        # Apply bphidelta, primordial local term
        phi_delta_pos = phi_pos * delta_pos
        sigma_pd = (phi_pos * delta0_pos).mean() * g_sq
        phi_delta_pos -= sigma_pd
        weights += fNL_bpd * phi_delta_pos

        if include_o3:
            # Apply bphidelta2, primordial local term
            phi_delta2_pos = phi_pos * delta2_pos
            # phi_delta2_pos -= sigma2 * phi_pos + 2 * sigma_pd * delta_pos # if delta2_pos not already renormalized
            phi_delta2_pos -= 2 * sigma_pd * delta_pos
            weights += fNL_bpd2 * phi_delta2_pos

            # Apply bphishear2, primordial non-local term
            phi_shear2_pos = phi_pos * shear2_pos
            # phi_shear2_pos -= 2 / 3 * sigma2 * phi_pos # if shear2_pos not already renormalized
            weights += fNL_bps2 * phi_shear2_pos

        if include_bn2p:
            # Apply bnabla2phi, primordial higher-derivative term
            phi_nab2 = jnp.fft.irfftn( - kmesh**2 * safe_div(lin_mesh, trans_phi2delta))
            phi_nab2_pos = _read_ptcl(phi_nab2)
            weights += fNL_bn2p * phi_nab2_pos
    else: 
        phi = 0. ###XXX

    # Compute separately bnablapar, higher-derivative velocity term 
    # similar but better than a (kmu)^2 delta higher-derivative term.
    delta_nabpar_pos = jnp.stack([
                _read_ptcl(jnp.fft.irfftn(gradient_hat(kvec, i) * lin_mesh))
                for i in range(len(kvec))], axis=-1) # in h/Mpc 
    dvel = bnpar * delta_nabpar_pos * growths

    if return_delta2_lpt:
        delta2_lpt = (1.0 / 3.0) * delta**2 - 0.5 * shear2
        return weights, dvel, phi, delta2_lpt
    return weights, dvel, phi



def b1_L2E(b1):
    return 1 + b1

def b1_E2L(b1):
    return b1 - 1

def b2_L2E(b2, b1L):
    return b2 + 8 / 21 * b1L

def b2_E2L(b2, b1L):
    return b2 - 8 / 21 * b1L

def bs2_L2E(bs2, b1L):
    return bs2 - 2 / 7 * b1L

def bs2_E2L(bs2, b1L):
    return bs2 + 2 / 7 * b1L

def bpd_L2E(bpd, bp):
    return bpd + bp / 2

def bpd_E2L(bpd, bp):
    return bpd - bp / 2

def b_phi(b1, pp=1., delta_c=1.686):
    """
    Primordial scale-dependant bias parameter.
    See [Giannantonio&Porciani](http://arxiv.org/abs/0911.0017), [Barreira2022](https://arxiv.org/pdf/2107.06887).
    """
    # bp = 2 dc (b1 + 1 - p)
    # b1E = 1 + b1
    # bpE = bp = 2 dc (b1E - p)
    # p=1 for halos, p=1+1/dc~1.6 for recent mergers, maybe p=0.55 for stellar mass selected samples.
    return 2 * delta_c * (b1 + 1 - pp)

def b_phi_delta(b1, b2, delta_c=1.686):
    """
    Primordial-density scale-dependant bias parameter. 
    See [Giannantonio&Porciani](http://arxiv.org/abs/0911.0017), [Barreira2022](https://arxiv.org/pdf/2107.06887).
    """
    # bpd = 2 (dc b2 - b1)
    # b2E = b2 + 8/21 * b1
    # bpdE = bp + bpd / 2 = bpE + dc (b2E - 8/21 (b1E - 1)) - (b1E - 1)
    return 2 * (delta_c * b2 - b1)

def fNL_bias(png, bias, png_type=None, bias_type='lagrangian', add_ic_png=True):
    fNL, fNL_bp, fNL_bpd = png['fNL'], png['fNL_bp'], png['fNL_bpd']
    b1, b2 = bias['b1'], bias['b2']

    if png_type == 'fNL':
        fNL_bp = fNL * b_phi(b1, pp=png['pp'])
        fNL_bpd = fNL * b_phi_delta(b1, b2)

    else:
        assert png_type == 'fNL_bias', "png_type must be 'fNL' or 'fNL_bias'"
        # Absorb the fNL <-> fNL_bpd degeneracy:
        # - lagrangian: the matter PNG (add_png) enters the displacement only, the weights use the
        #   Gaussian field, contributing a squeezed 2*fNL*(phi delta) -> sampling fNL_bpd + 2*fNL
        #   (coefficient ~2 verified independent of b1 by FD operator regression at N32).
        # - eulerian: the expansion is based on the PNGed evolved field, so the squeezed matter
        #   coupling comes with b1E -> sampling fNL_bpd + 2*b1E*fNL (coefficient to be FD-verified).
        # When add_ic_png=False, the displacement is Gaussian, so the sampled fNL_bpd directly is fNL*(2 + b_phidelta).
        if add_ic_png:
            fNL_bpd = fNL_bpd - 2 * fNL * (b1_L2E(b1) if bias_type == 'eulerian' else 1.) # XXX

    png['fNL_bp'], png['fNL_bpd'] = fNL_bp, fNL_bpd
    return png




def eulerian_bias(matter_mesh, phi_mesh, box_size,
                    bias, png, png_type=None, los=(0.,0.,0.), oversamp=3/2):
    """
    Return second-order Eulerian bias expansion weights based on the evolved
    (redshift-space) matter field, as in [Stopyra+2026](http://arxiv.org/abs/2603.20855).
    Renormalization of Eulerian operators in eq. 3.38, 7.10, 7.11
    of [Desjacques+2016](http://arxiv.org/abs/1611.09787).

    .. math::

        1 + \\delta_g = 1 + b_1^E \\delta_m + \\frac{b_2^E}{2} [\\delta_m^2] + b_{s^2}^E [s^2]
        + b_{\\nabla^2} \\nabla^2 \\delta_m + b_{\\nabla_\\parallel} (\\vec k \\cdot \\hat n)^2 \\delta_m
        + b_{\\phi} f_\\mathrm{NL} \\tilde\\phi + b_{\\phi \\delta} f_\\mathrm{NL} [\\tilde\\phi \\delta_m]

    Both input meshes are in Fourier space, band-limited to the final band:
    * `matter_mesh`: PNGed evolved (redshift-space) matter field.
    * `phi_mesh`: advected mass-weighted primordial potential, i.e. phi is evaluated in
      Lagrangian space. Its second-order part phi*delta_m carries the +b_phi contribution
      to b_phidelta of the L->E conversion, so fNL_bp and fNL_bpd need no conversion.
    Quadratic products are computed on an `oversamp`-padded grid (3/2 Orszag rule),
    so they are alias-free on the final band.
    Since the evolved field is already in redshift space, bnablapar applies as the
    first-order equivalent (k.los)^2 term (velocity-like higher-derivative term).

    NOTE: in redshift space this scheme boosts the Kaiser mu^2 term by b1E instead of
    leaving it at f (b1E*(1+f mu^2)delta vs (b1E + f mu^2)delta)
    """
    b1, b2, bs2 = bias['b1'], bias['b2'], bias['bs2'] # 1st, 2nd
    bn2, bnpar = bias['bn2'], bias['bnpar'] # higher-derivative
    fNL, fNL_bp, fNL_bpd = png['fNL'], png['fNL_bp'], png['fNL_bpd'] # PNG 1st, 2nd
    # Lagrangian to Eulerian conversion (phi operators unchanged, cf. advected phi above)
    # fNL_bpd = fNL * bpd_L2E(fNL_bpd / fNL, fNL_bp / fNL) # if unadvected phi
    b1, b2, bs2 = b1_L2E(b1), b2_L2E(b2, b1), bs2_L2E(bs2, b1)

    # Zero-pad to the product grid (Orszag rule) and ensure zero mean
    final_shape = ch2rshape(matter_mesh.shape)
    mesh_shape = scale_shape(final_shape, oversamp)
    matter_mesh = chreshape(matter_mesh, r2chshape(mesh_shape)).at[0,0,0].set(0.)
    phi_mesh = chreshape(phi_mesh, r2chshape(mesh_shape)).at[0,0,0].set(0.)
    delta = jnp.fft.irfftn(matter_mesh)
    phi = jnp.fft.irfftn(phi_mesh)

    kvec = rfftk(mesh_shape, box_size) # in h/Mpc
    kmesh = sum(ki**2 for ki in kvec)**.5

    # Init weights
    weights = 1.

    # Apply b1, local term
    weights += b1 * delta

    # Apply b2, local term
    delta2 = delta**2
    sigma2 = delta2.mean()
    delta2 -= sigma2 * (1 + 68 / 21 * delta + 4 * fNL * phi) # expansion is based on the PNGed field
    weights += b2 * delta2 / 2

    # Apply bshear2, non-local term
    pot = matter_mesh * invlaplace_hat(kvec)
    dims = range(len(kvec))
    shear2 = 0.

    for i in dims:
        # Add diagonal terms
        nabi = gradient_hat(kvec, i)
        shear2 += jnp.fft.irfftn(nabi**2 * pot - matter_mesh / 3)**2
        for j in dims[i+1:]:
            # Add strict-up-triangle terms (counted twice)
            nabj = gradient_hat(kvec, j)
            shear2 += 2 * jnp.fft.irfftn(nabi * nabj * pot)**2

    shear2 -= 2 / 3 * sigma2 * (1 + 68 / 21 * delta + 4 * fNL * phi) # <s^2> = 2/3 <delta^2>
    weights += bs2 * shear2

    if png_type is not None:
        # Apply bphi, primordial local term
        weights += fNL_bp * phi

        # Apply bphidelta, primordial local term
        phi_delta = phi * delta
        weights += fNL_bpd * (phi_delta - phi_delta.mean())

    # Apply bnabla2, higher-derivative term
    delta_nab2 = jnp.fft.irfftn( - kmesh**2 * matter_mesh)
    weights += bn2 * delta_nab2

    # Apply bnablapar, higher-derivative velocity term: first-order equivalent of the
    # lagrangian_bias dvel term, since the evolved field is already in redshift space.
    kpar = sum(ki * losi for ki, losi in zip(kvec, jnp.asarray(los)))
    weights += bnpar * jnp.fft.irfftn(kpar**2 * matter_mesh)

    return weights



##############################
# Distance and Line-Of-Sight #
##############################
def regular_pos(mesh_shape:tuple, ptcl_shape:tuple=None):
    """
    Return regularly spaced positions in cell coordinates (generated on-device,
    avoiding baking a multi-hundred-MB NumPy constant into the compiled XLA CUBIN).
    """
    if ptcl_shape is None:
        ptcl_shape = mesh_shape

    pos = [jnp.linspace(0., float(m), int(p), endpoint=False) for m, p in zip(mesh_shape, ptcl_shape)]
    pos = jnp.stack(jnp.meshgrid(*pos, indexing='ij'), axis=-1).reshape(-1, 3)
    return pos

def unif_pos(mesh_shape:tuple, ptcl_shape:tuple=None, seed=42):
    """
    Return uniformly distributed positions in cell coordinates.
    """
    if ptcl_shape is None:
        ptcl_shape = mesh_shape

    if isinstance(seed, int):
        seed = jr.key(seed)
    pos = jr.uniform(seed, shape=(np.prod(ptcl_shape), 3), minval=0., maxval=np.array(mesh_shape))
    return pos

def sobol_pos(mesh_shape:tuple, ptcl_shape:tuple=None, seed=42):
    """
    Return Sobol sequence of positions in cell coordinates.
    """
    if ptcl_shape is None:
        ptcl_shape = mesh_shape

    from scipy.stats import qmc
    sampler = qmc.Sobol(d=3, scramble=True, seed=seed)
    return jnp.array(sampler.random(n=np.prod(ptcl_shape)) * np.array(mesh_shape))

def cell2phys_pos(pos, box_center:tuple, box_rot:Rotation, box_size:tuple, mesh_shape:tuple):
    """
    Cell positions to physical positions.
    """
    pos = pos * np.divide(box_size, mesh_shape) # not in-place: do not mutate the input
    pos -= np.asarray(box_size) / 2
    pos = box_rot.apply(pos)
    pos += np.asarray(box_center)
    return pos

def phys2cell_pos(pos, box_center:tuple, box_rot:Rotation, box_size:tuple, mesh_shape:tuple):
    """
    Physical positions to cell positions.
    """
    pos = pos - np.asarray(box_center) # not in-place: do not mutate the input
    pos = box_rot.apply(pos, inverse=True)
    pos += np.asarray(box_size) / 2
    pos /= np.divide(box_size, mesh_shape)
    return pos

def cell2phys_vel(vel, box_rot:Rotation, box_size:tuple, mesh_shape:tuple):
    """
    Cell velocities to physical velocities.
    """
    vel = vel * np.divide(box_size, mesh_shape) # not in-place: do not mutate the input
    vel = box_rot.apply(vel)
    return vel

def phys2cell_vel(vel, box_rot:Rotation, box_size:tuple, mesh_shape:tuple):
    """
    Physical velocities to cell velocities.
    """
    vel = box_rot.apply(vel, inverse=True)
    vel /= np.divide(box_size, mesh_shape)
    return vel


def radius_mesh(box_center:tuple, box_rot:Rotation, box_size:tuple, mesh_shape:tuple, curved_sky=True):
    """
    Return physical distances of the mesh cells.
    """
    # Only Nx*Ny*Nz memory instead of naive Nx*Ny*Nz*3 obtained from mesh of positions 
    rx = np.arange(mesh_shape[0]).reshape([-1, 1, 1])
    ry = np.arange(mesh_shape[1]).reshape([1, -1, 1])
    rz = np.arange(mesh_shape[2]).reshape([1, 1, -1])
    rvec = rx, ry, rz

    box_center = box_rot.apply(box_center, inverse=True)
    if curved_sky:
        # Use that ||Rx + c|| = ||x + R^T c|| to avoid computing Rx
        rvec = [r * b / m - b / 2 + c for r, m, b, c in zip(rvec, mesh_shape, box_size, box_center)]
        rmesh = sum(ri**2 for ri in rvec)**.5
    else:
        # Use that l^T (Rx + c) = (R^T l)^T (x + R^T c) to avoid computing Rx
        # Here l = c / ||c|| so R^T l = R^T c / ||R^T c|| 
        los = safe_div(box_center, jnp.linalg.norm(box_center))
        rvec = [(r * b / m - b / 2 + c) * l for r, m, b, c, l in zip(rvec, mesh_shape, box_size, box_center, los)]
        rmesh = jnp.abs(sum(ri for ri in rvec))
    return rmesh

def pos_mesh(box_center:tuple, box_rot:Rotation, box_size:tuple, mesh_shape:tuple):
    """
    Return a mesh of the physical positions of the mesh cells.
    """
    pos = np.indices(mesh_shape, dtype=float).reshape(3,-1).T
    pos = cell2phys_pos(pos, box_center, box_rot, box_size, mesh_shape)
    return pos.reshape(tuple(mesh_shape) + (3,))


def redges_and_scalefactors(cosmo:Cosmology, rmin:float, rmax:float, n_shells:int):
    """
    Return radius shell edges and their effective scale factors.
    Shell edges are linearly spaced in growth factor.
    """
    gmin, gmax = a2g(cosmo, chi2a(cosmo, rmax)), a2g(cosmo, chi2a(cosmo, rmin))
    gs = np.linspace(gmin, gmax, n_shells+1)
    redges = a2chi(cosmo, g2a(cosmo, gs)) # decreasing distance
    a = g2a(cosmo, (gs[:-1] + gs[1:]) / 2)
    return redges, a

def scale_pos(pos, los, scale_par, scale_perp):
    """
    Scale positions in parallel and perpendicular directions.
    """
    pos_par = (pos * los).sum(-1, keepdims=True) * los
    pos_perp = pos - pos_par
    pos_par *= scale_par
    pos_perp *= scale_perp
    return pos_par + pos_perp

def parperp2isoap(alpha_par, alpha_perp):
    """
    Convert parallel and perpendical scaling into isotropic and anisotropic scaling.
    """
    alpha_iso = (alpha_par * alpha_perp**2)**(1/3)
    alpha_ap = alpha_par / alpha_perp
    return alpha_iso, alpha_ap

def isoap2parperp(alpha_iso, alpha_ap):
    """
    Convert isotropic and anisotropic scaling into parallel and perpendical scaling.
    """
    alpha_par = alpha_iso * alpha_ap**(2/3)
    alpha_perp = alpha_iso * alpha_ap**(-1/3)
    return alpha_par, alpha_perp




################################
# Cell to Physical to Redshift #
################################
def los_scalefactor_pos(pos, box_center, box_rot:Rotation, box_size, mesh_shape, 
               cosmo:Cosmology, a_obs=None, curved_sky=True):
    """
    Return line-of-sight(s) and scale factor(s)
    for the different configurations of light-cone and sky.
    """
    pos = cell2phys_pos(pos, box_center, box_rot, box_size, mesh_shape)
    if curved_sky:
        rpos = jnp.linalg.norm(pos, axis=-1, keepdims=True)
        los = safe_div(pos, rpos)
    else:
        los = safe_div(box_center, np.linalg.norm(box_center))
        rpos = jnp.abs((pos * los).sum(-1, keepdims=True))

    if a_obs is None:
        a = chi2a(cosmo, rpos)
    else:
        a = a_obs
    return los, a

def los_scalefactor_mesh(box_center, box_rot:Rotation, box_size, mesh_shape, 
                    cosmo:Cosmology, a_obs=None, curved_sky=True):
    """
    Return line-of-sight and scale factor mesh 
    for the different configurations of light-cone and sky.
    """
    if curved_sky:
        pos = pos_mesh(box_center, box_rot, box_size, mesh_shape)
        los = safe_div(pos, jnp.linalg.norm(pos, axis=-1, keepdims=True))
        rmesh = jnp.linalg.norm(pos, axis=-1)
    else:
        los = safe_div(box_center, np.linalg.norm(box_center))
        rmesh = radius_mesh(box_center, box_rot, box_size, mesh_shape, curved_sky)

    if a_obs is None:
        a = chi2a(cosmo, rmesh)
    else:
        a = a_obs
    return los, a
    

def rsd(cosmo:Cosmology, vel, los, a, box_rot, box_size, mesh_shape, dvel=0.):
    """
    Redshift-Space Distortions.
    """
    # Growth-time integrator vel := dq / dg = v / (H * g * f), so Dq := v / H = vel * g * f
    # v in (Mpc/h)*(km/s/(Mpc/h)) = km/s, so Dq in Mpc/h
    vel = cell2phys_vel(vel, box_rot, box_size, mesh_shape) 
    # TODO: check with AP if it is necessary to work in physical units
    vel *= a2g(cosmo, a) * a2f(cosmo, a)
    vel += dvel
    dpos = (vel * los).sum(-1, keepdims=True) * los
    return dpos


def ap_auto(pos, los, cosmo:Cosmology, cosmo_fid:Cosmology, curved_sky=True):
    """
    Automatic Alcock-Paczynski effect.
    """
    def alpha_fn(rpos):
        rpos_new = a2chi(cosmo_fid, chi2a(cosmo, rpos))
        return safe_div(rpos_new, rpos)
        
    # def alpha_fn(rpos):
    #     alpha = (1 + 0.2 * (cosmo.Omega_c - 0.2607))
    #     return alpha
    
    if curved_sky:
        rpos = jnp.linalg.norm(pos, axis=-1, keepdims=True)
        alpha = alpha_fn(rpos) # curved remains curved
    else:
        rpos = jnp.abs((pos * los).sum(-1, keepdims=True))
        alpha = alpha_fn(rpos) # flat remains flat
        # pos = scale_pos(pos, los, alpha, 1)
    return pos * alpha

def ap_auto_absdetjac(pos, los, cosmo:Cosmology, cosmo_fid:Cosmology, curved_sky=True):
    """
    Automatic Alcock-Paczynski effect.
    """
    def alpha_fn(rpos):
        rpos_new = a2chi(cosmo_fid, chi2a(cosmo, rpos))
        return safe_div(rpos_new, rpos)
        
    # def alpha_fn(rpos):
    #     alpha = (1 + 0.2 * (cosmo.Omega_c - 0.2607))
    #     return alpha
    
    if curved_sky:
        rpos = jnp.linalg.norm(pos, axis=-1, keepdims=True)
        alpha = alpha_fn(rpos) # curved remains curved
    else:
        rpos = jnp.abs((pos * los).sum(-1, keepdims=True))
        alpha = alpha_fn(rpos) # flat remains flat
        # pos = scale_pos(pos, los, alpha, 1)
    pos = pos * alpha

    def absdetjac_fn(rpos):
        # NOTE: jac(alpha(r) * q) = alpha I + alpha' / r * q q^T
        # => absdetjac(alpha(r) * q) = alpha**(d-1) * (alpha + r * alpha')
        alpha = alpha_fn(rpos)
        absdetjac = alpha + rpos * grad(alpha_fn)(rpos)
        if curved_sky:
            absdetjac *= alpha**2
        return absdetjac

    return pos, vmap(absdetjac_fn)(rpos.squeeze())

def ap_param(pos, los, alphas, curved_sky=True):
    """
    Parametrized Alcock-Paczynski effect.
    """
    if curved_sky:
        pos *= alphas['alpha_iso']
    else:
        alpha_par, alpha_perp = isoap2parperp(alphas['alpha_iso'], alphas['alpha_ap'])
        pos = scale_pos(pos, los, alpha_par, alpha_perp)
    return pos

def rsd_ap_auto(pos, vel, rpos, los, a, cosmo:Cosmology, cosmo_fid:Cosmology, curved_sky=True):
    """
    Redshift-Space Distortions and automatic Alcock-Paczynski effect.
    """
    vel_los = (vel * los).sum(-1, keepdims=True)
    if not curved_sky: # handle positions behind line-of-sight
        vel_los *= jnp.sign((pos * los).sum(-1, keepdims=True))

    # Use that a_obs = 1 / (1 + z + v/c) = 1 / (1/a + v/H * H/c)
    a = (1 / a + vel_los * background.Esqr(cosmo, a)**.5 / constants.rh)**-1
    rpos_new = a2chi(cosmo_fid, a)
    alpha = safe_div(rpos_new, rpos)
    if curved_sky:
        pos *= alpha
    else:
        pos = scale_pos(pos, los, alpha, 1.)
    return pos



######################
# Mask and Selection #
######################
def radecz2cart(cosmo:Cosmology, radecz:dict):
    """
    Convert RA, DEC, Z dictionary (in degrees) to cartesian array (in Mpc/h).
    """
    ra = jnp.array(radecz['RA'])
    dec = jnp.array(radecz['DEC'])
    radius = a2chi(cosmo, 1 / jnp.array(1 + radecz['Z']))
    cart = radecrad2cart(ra, dec, radius)
    return cart

def cart2radecz(cosmo:Cosmology, cart:jnp.ndarray):
    """
    Convert cartesian array (in Mpc/h) to RA, DEC, Z dictionary (in degrees).
    """
    ra, dec, radius = cart2radecrad(cart)
    z = 1 / chi2a(cosmo, radius) - 1
    radecz = {'RA': ra, 'DEC': dec, 'Z': z}
    return radecz

# def radec_interp(ra, dec, value, w=None, s=0., eps=1e-16):
#     """
#     Return an interpolator of a spherical field.
#     """
#     phi = np.deg2rad(ra).reshape(-1)
#     theta = np.deg2rad(90. - dec).reshape(-1)
#     value = value.reshape(-1)
#     interp_fn = SmoothSphereBivariateSpline(theta, phi, value, w=w, s=s, eps=eps)

#     def radec_interp_fn(ra, dec):
#         shape = ra.shape
#         phi = np.deg2rad(ra).reshape(-1)
#         theta = np.deg2rad(90. - dec).reshape(-1)
#         return interp_fn(theta, phi, grid=False).reshape(shape)
#     return radec_interp_fn

# def radec_interp_mesh(ra, dec, value, w=None, s=0., eps=1e-16):
#     interp = radec_interp(ra, dec, value, w=w, s=s, eps=eps)

#     los = model.pos_mesh()
#     # los = pos_mesh(box_center, box_rot, box_size, mesh_shape)
#     los = los / jnp.linalg.norm(los, axis=-1, keepdims=True)
#     ra_mesh, dec_mesh, _ = cart2radecrad(los)
#     val_mesh = interp(ra_mesh, dec_mesh)
#     return val_mesh

def count2delta(mesh, selec_mesh):
    """
    Count mesh to delta mesh, by imposing global integral constraint.
    """
    # NOTE: equivalent to:
    # mesh = mesh2masked(mesh)
    # mesh = (mesh / mesh.mean() - mesh2masked(selec_mesh))
    # return masked2mesh(mesh) / (selec_mesh**2).mean()**.5

    alpha_selec = selec_mesh * mesh.mean(axis=(-3, -2, -1)) / selec_mesh.mean()
    return (mesh - alpha_selec) / (alpha_selec**2).mean()**.5


def top_hat_selection(mesh_shape, padding=0., norm_order:float=np.inf, pow_order:float=np.inf):
    """
    Return an `ord-norm ball binary selection mesh, with a `padding` 1D padded fraction.
    Therefore, `1/(1+padding)` is the mesh axes to ball axes ratio.
    """
    norm_order = float(norm_order)
    rx = np.abs((np.arange(mesh_shape[0]) + .5) * 2 / mesh_shape[0] - 1)
    ry = np.abs((np.arange(mesh_shape[1]) + .5) * 2 / mesh_shape[1] - 1)
    rz = np.abs((np.arange(mesh_shape[2]) + .5) * 2 / mesh_shape[2] - 1)

    rx = rx.reshape([-1, 1, 1])
    ry = ry.reshape([1, -1, 1])
    rz = rz.reshape([1, 1, -1])
    rvec = rx, ry, rz

    if norm_order == np.inf:
        rmesh = np.maximum(np.maximum(rvec[0], rvec[1]), rvec[2])
    elif norm_order == -np.inf:
        rmesh = np.minimum(np.minimum(rvec[0], rvec[1]), rvec[2])
    else:
        rmesh = sum(ri**norm_order for ri in rvec)**(1 / norm_order)

    # selec_mesh = (rmesh < 1 / (1 + padding)).astype(float)
    r_scale = 1 / (1 + padding)
    selec_mesh = jnp.exp(- (rmesh / r_scale)**pow_order)
    # NOTE: normalize selection to unit mean within its support.
    selec_mesh /= selec_mesh[selec_mesh > 0].mean()
    return selec_mesh

def gen_gauss_selection(box_center, box_rot, box_size, mesh_shape, curved_sky,
                       r_loc=None, r_scale=None, order:float=2.):
    """
    Return a generalized Gaussian selection mesh.
    * if r_loc is None, it is set to the distance of the box center.
    * if r_scale is None, it is set to a 4th of the box length along the line-of-sight of the box center.
    * the order is in [0, +\\infty].
    """
    rmesh = radius_mesh(box_center, box_rot, box_size, mesh_shape, curved_sky)
    if r_loc is None:
        r_loc = jnp.linalg.norm(box_center)
    if r_scale is None:
        if r_loc == 0.:
            r_scale = box_size.min() / 4 # 4th of the min box length
        else: 
            los = safe_div(box_center, jnp.linalg.norm(box_center))
            los = box_rot.apply(los, inverse=True) # cell los
            r_scale = box_size @ jnp.abs(los) / 4 # 4th of the box length along los 

    selec_mesh = jnp.exp(- jnp.abs((rmesh - r_loc) / r_scale)**order)
    # NOTE: normalize selection to unit mean within its support.
    selec_mesh /= selec_mesh[selec_mesh > 0].mean()
    return selec_mesh

def minmax_box(pos):
    """
    Return box configuration (center, rotvec, size) for a given set of positions.
    The box is simply computed from the min and max of the positions along each axis.
    """
    low_corner, high_corner = pos.min(0), pos.max(0)
    center = (low_corner + high_corner) / 2
    size = high_corner - low_corner
    rotvec = jnp.zeros(jnp.shape(pos)[-1])
    return size, center, rotvec

def get_mesh_shape(box_size:tuple, cell_budget, padding=0.):
    """
    Return mesh shape (tuple) and cell length from a given box size and cell budget, with optional
    padding. Mesh shape is rounded to the nearest even integers.
    """
    box_size = np.multiply(box_size, 1 + padding) # not in-place: do not mutate the input
    cell_length = float((box_size.prod() / cell_budget)**(1/3))
    mesh_shape = 2 * np.rint(box_size / cell_length / 2).astype(int)
    return tuple(map(int, mesh_shape)), cell_length


def cutsky2config(data, cosmo:Cosmology, cell_budget:float, padding:float=0.,
                   box_size:tuple=None, box_center:tuple=None, box_rotvec:tuple=None):
    # import fitsio
    # data = fitsio.read(path, columns=['RA','DEC','Z','WEIGHT'])
    pos = radecz2cart(cosmo, data)
    computed = minmax_box(pos)
    provided = [box_size, box_center, box_rotvec]
    box_size, box_center, box_rotvec = (np.array(prov) if prov is not None else comp for prov, comp in zip(provided, computed))

    final_shape, cell_length = get_mesh_shape(box_size, cell_budget, padding)
    # NOTE: box_size might update due to rounding and padding as box_size = final_shape * cell_length
    return final_shape, cell_length, box_center, box_rotvec

def cutsky2selection(data, cosmo:Cosmology, mask_shape:tuple, selec_shape:tuple, paint_shape:tuple|float, 
                      box_size:tuple, box_center:tuple, box_rotvec:tuple,
                      paint_order:int=2, interlace_order:int=2, paint_deconv:bool=True,):
    """
    Return painted selection mesh and box configuration from a given path to RA, DEC, Z data.
    """
    # import fitsio
    # data = fitsio.read(path, columns=['RA','DEC','Z','WEIGHT'])
    pos = radecz2cart(cosmo, data)
    box_rot = Rotation.from_rotvec(box_rotvec)

    pos = phys2cell_pos(pos, box_center, box_rot, box_size, selec_shape)
    selec_mesh = nufft(pos, selec_shape, paint_shape, weights=jnp.array(data['WEIGHT']), 
                        paint_order=paint_order, interlace_order=interlace_order, paint_deconv=paint_deconv)
    selec_mesh = jnp.fft.irfftn(selec_mesh)

    # NOTE: normalize selection to unit mean within its support.
    mask_mesh = paint(pos, selec_shape, weights=jnp.array(data['WEIGHT']), order=paint_order) > 0
    selec_mesh /= selec_mesh[mask_mesh].mean()

    # Then save the mask at the desired mask_shape
    pos *= np.divide(mask_shape, selec_shape)
    mask_mesh = paint(pos, mask_shape, weights=jnp.array(data['WEIGHT']), order=paint_order) > 0
    return selec_mesh, mask_mesh


def cutsky2count(data, cosmo:Cosmology, count_shape:tuple, paint_shape:tuple|float,
                 box_size:tuple, box_center:tuple, box_rotvec:tuple,
                 paint_order:int=2, interlace_order:int=2, paint_deconv:bool=True,):
    """
    Return painted count from a given path to RA, DEC, Z data.
    """
    # import fitsio
    # data = fitsio.read(path, columns=['RA','DEC','Z'])
    pos = radecz2cart(cosmo, data)
    box_rot = Rotation.from_rotvec(box_rotvec)

    pos = phys2cell_pos(pos, box_center, box_rot, box_size, count_shape)
    count_mesh = nufft(pos, count_shape, paint_shape, weights=jnp.array(data['WEIGHT']),
                        paint_order=paint_order, interlace_order=interlace_order, paint_deconv=paint_deconv)
    count_mesh = jnp.fft.irfftn(count_mesh)
    return count_mesh


def fullsky2count(data, cosmo:Cosmology, a_obs:float, los:tuple, 
                box_size:tuple, box_center:tuple, box_rotvec:tuple, 
                final_shape:tuple, paint_shape:tuple|float,
                paint_order:int=2, interlace_order:int=2, paint_deconv:bool=True,):
    """
    Return painted count mesh at final_shape and weighted object number from cartesian particle
    positions (full-sky periodic box). `data` is a dict with a cartesian 'pos' (and optional 'vel',
    'WEIGHT'), or an iterable of such dicts streamed and accumulated in Fourier space (e.g. the
    abacus matter field over many files). If 'vel' is present, redshift-space distortion is applied
    along the box line of sight (box_center direction) using `cosmo` at scale factor `a_obs`.
    """
    box_rot = Rotation.from_rotvec(np.asarray(box_rotvec))
    los = np.asarray(los)

    chunks = [data] if isinstance(data, dict) else data # a dict, or an iterable of dicts
    count_mesh = jnp.zeros(r2chshape(tuple(int(s) for s in final_shape)), dtype=complex)
    n_tracers = 0.
    for chunk in chunks:
        pos = np.asarray(chunk['pos'], dtype=float) # phys2cell_pos no longer mutates in place
        if 'vel' in chunk:
            E = background.Esqr(cosmo, a_obs)**.5
            vel = np.asarray(chunk['vel'], dtype=float) / (a_obs * 100 * E) # peculiar vel -> Mpc/h
            pos = pos + (vel * los).sum(-1, keepdims=True) * los
        weights = jnp.asarray(chunk['WEIGHT']) if 'WEIGHT' in chunk else 1.
        pos = phys2cell_pos(pos, box_center, box_rot, box_size, final_shape)
        count_mesh = count_mesh + nufft(pos, final_shape, paint_shape, weights=weights,
                        paint_order=paint_order, interlace_order=interlace_order, paint_deconv=paint_deconv)
        n_tracers += jnp.sum(weights) if 'WEIGHT' in chunk else len(pos)
    count_mesh = jnp.fft.irfftn(count_mesh)
    # nufft applies the final->paint units jacobian, so count_mesh.sum() == n_tracers.
    assert jnp.allclose(count_mesh.sum(), n_tracers), f"Count mesh sum {count_mesh.sum()} does not match number of tracers {n_tracers}."
    return count_mesh


def set_radial_count(mesh, rmesh, redges, rcounts):
    """
    Multiply mesh by radial counts
    where radiuses are given by rmesh and radial bins are given by redges.
    """
    assert len(redges) == len(rcounts) + 1
    xs = jnp.stack((rcounts, redges[:-1], redges[1:]), axis=-1)

    def step(carry, x):
        count, low, high = x
        rmask = (low < rmesh) & (rmesh <= high)
        # carry = carry.at[rmask].multiply(count / (carry * rmask).mean())
        # NOTE: normalize by the mean over the SHELL, i.e. sum/n_shell, not (carry * rmask).mean()
        # = sum/n_total: the latter left each shell inflated by n_total/n_shell (5-16x for 8 shells on
        # the HalfDome octant), which cancels only for n_rbins = 1. Could divide by zero for small shells.
        mean_shell = safe_div((carry * rmask).sum(), rmask.sum())
        carry = jnp.where(rmask, carry / mean_shell * count, carry)
        # carry = jnp.where(rmask, carry * count, carry)
        return carry, None

    mesh = lax.scan(step, mesh, xs)[0]
    return mesh