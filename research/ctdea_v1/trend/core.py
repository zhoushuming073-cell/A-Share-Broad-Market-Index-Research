"""Shape, paired inference, and conditional two-horizon identification.

All rows are ordered returns, never physical time. The covariance denominator
is the number of centered observations, not df. No PSD clipping of results.
"""
import numpy as np

H = 21
METRICS = ('psi', 'q')


def windows(r, h):
    """All h-day sums, no padding or artificial returns across seams."""
    cs = np.vstack([np.zeros(r.shape[1]), np.cumsum(r, axis=0)])
    return (cs[h:] - cs[:-h]) / np.sqrt(h)


def cov(z):
    z = z - z.mean(0)
    return z.T @ z / len(z)


def shape(c):
    """Last two axes of c are covariance dimensions; output ...,2."""
    tr = np.trace(c, axis1=-1, axis2=-2)
    lam = np.linalg.eigvalsh(c)[..., -1]
    if np.any(tr <= 0):
        raise ValueError('Undefined concentration at zero total variance')
    return np.stack((1 - lam / tr,
                     1 - c.sum(axis=(-2, -1)) / (c.shape[-1] * tr)), axis=-1)


def paired(r):
    return np.stack((r[H-1:], windows(r, H)), axis=1)


def paired_cov(z):
    return np.array([cov(z[:, j]) for j in (0, 1)])


def difference(c):
    m = shape(c)
    return m[..., 1, :] - m[..., 0, :]


def bootstrap(z, rng, reps, length, starts=None):
    """Exact circular endpoint block resampling via prefix sufficient stats.

    Means re-estimated within every replicate. A single index sequence is
    used for both scales and every asset; truncate final block to length n.
    """
    n, _, p = z.shape
    if not (0 < length < n):
        raise ValueError('Bad block length')
    count = (n + length - 1) // length
    lengths = np.full(count, length)
    lengths[-1] = n - (count - 1) * length
    if starts is None:
        starts = rng.integers(n, size=(reps, count))
    assert starts.shape == (reps, count)
    i, j = np.triu_indices(p)
    z = np.concatenate((z, z[:length]), axis=0)
    stats = np.concatenate((z, z[:, :, i] * z[:, :, j]), axis=2)
    prefix = np.concatenate((np.zeros_like(stats[:1]), np.cumsum(stats, 0)))
    # Accumulate one block at a time; memory O((n+reps) * p^2).
    m = np.zeros((reps, 2, stats.shape[-1]))
    for s, k in zip(starts.T, lengths):
        m += prefix[s+k] - prefix[s]
    m /= n
    est = np.empty((reps, 2, p, p))
    est[:, :, i, j] = est[:, :, j, i] = m[:, :, p:]
    est -= m[:, :, :p, None] * m[:, :, None, :p]
    return difference(est)


def bands(z, rng, reps, length):
    d = difference(paired_cov(z))
    draws = bootstrap(z, rng, reps, length)
    width = np.quantile(np.abs(draws - d).max(axis=1), 0.95, method='higher')
    return d, width, draws.std(axis=0, ddof=1)


def g(rho, h=H):
    if not 0 <= rho < 1 or h < 2:
        raise ValueError('Require 0 <= rho < 1 and h >= 2')
    return np.mean(rho ** np.arange(h))


def identify(c1, ch, R, h=H):
    """Exact model at population moments. Sample checks are NOT tests."""
    assert 0 < R < 1
    a, b = g(0., h), g(R, h)
    D = c1 - ch
    U = c1 - D / (1 - a)
    L = c1 - D / (1 - b)
    ld = np.linalg.eigvalsh(D)
    lu, vec = np.linalg.eigh(U)
    ll = np.linalg.eigvalsh(L)
    scale = np.trace(c1)
    tol = scale * 1e-10
    feasible = ld[0] >= -tol and lu[0] >= -tol
    # For operator norm errors <= delta on EACH covariance, these are
    # necessary lower bounds on delta. They need not be jointly sharp.
    miss = max(0., -ld[0]/2, -lu[0]*(1-a)/(1+a))
    p = len(D)
    lb_rank1 = max(miss, ll[-2] * (1-b)/(1+b))
    e = np.ones(p) / np.sqrt(p)
    P = np.eye(p) - np.outer(e, e)
    lb_equal = max(lb_rank1, np.linalg.eigvalsh(P @ L @ P)[-1] * (1-b)/(1+b))
    minrank = int(np.sum(ll > tol)) if feasible else None
    equal = None
    if feasible:
        v = vec.T @ e
        ok = lu > tol
        equal = False
        if np.linalg.norm(v[~ok]) < 1e-8:
            alpha = 1. / np.sum(v[ok]**2 / lu[ok])
            equal = np.linalg.eigvalsh(alpha*np.outer(e,e) - L)[0] >= -tol
    report = dict(rho_max=R, g_max=b, min_D=ld[0], min_U=lu[0],
                  second_L=ll[-2], feasible=int(feasible), min_rank=minrank,
                  equal_possible=None if equal is None else int(equal),
                  lower_error=miss/scale, lower_rank1_error=lb_rank1/scale,
                  lower_equal_error=lb_equal/scale)
    return report, L, U
