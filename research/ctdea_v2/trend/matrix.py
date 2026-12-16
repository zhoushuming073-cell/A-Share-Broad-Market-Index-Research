"""Exact population formulas, floating-point implementation for moderate order.

Pencil outside-range compatibility and eigenvalue decisions use a documented
numerical tolerance. Floating-point classifications near a boundary are not
analytic certificates and do not supply statistical confidence sets.
"""
import numpy as np
from scipy.linalg import null_space


class Incompatible(ValueError):
    pass


def covariances(weights, nodes, H):
    """C_h from positive semidefinite masses; includes node 1 if present."""
    w = np.array(weights)
    nodes = np.array(nodes)
    values = np.cumsum(nodes[None, :] ** np.arange(H)[:, None], axis=0)
    return np.einsum('ha,aij->hij', values/np.arange(1,H+1)[:,None], w)


def hankel(d,n,offset):
    return np.block([[d[i+j+offset] for j in range(n)] for i in range(n)])


def schur(A, p, tol):
    """Short A to span(ones) x R^p, or fail on its invariant complement."""
    n = len(A)//p
    if n==1:
        return A
    q=np.ones((n,1))/np.sqrt(n)
    rot=np.column_stack((q,null_space(q.T)))
    z=np.kron(rot,np.eye(p))
    f=z.T@A@z
    ev,V=np.linalg.eigh(f[p:,p:])
    cross=f[:p,p:]@V
    active=ev>tol
    if ev[0] < -tol or np.linalg.norm(cross[:,~active])>tol:
        raise Incompatible("Constraint cannot be repaired on the orthogonal complement")
    return f[:p,:p]-(cross[:,active]/ev[active])@cross[:,active].T


def interval(c,R,tol=1e-10):
    """Return (lower,upper) B Loewner endpoints, or raise Incompatible.

    0 <= B is always a separate constraint. Lower=None for one horizon.
    """
    c=np.asarray(c,dtype=float)
    if c.ndim!=3 or c.shape[0]<1 or c.shape[1]!=c.shape[2] or c.shape[1]<1:
        raise ValueError("Expected H symmetric (p,p) matrices")
    if not 0<R<1 or not np.isfinite(c).all():
        raise ValueError("Expected finite C with 0<R<1")
    scale=max(np.linalg.norm(c[0],2),np.finfo(float).tiny)
    abs_tol=tol*scale
    if np.max(np.abs(c-c.transpose(0,2,1)))>abs_tol:
        raise ValueError("Symmetric inputs required")
    c=(c+c.transpose(0,2,1))/2
    H,p,_=c.shape
    d=np.diff(np.concatenate((np.zeros_like(c[:1]),c*np.arange(1,H+1)[:,None,None])),axis=0)
    k=H-1
    if k==0:
        U=c[0].copy()
        L=None
    else:
        m=k//2
        if k%2:
            A=hankel(d,m+1,1)
            F=R*hankel(d,m+1,0)-A
            j=m+1
        else:
            A=hankel(d,m+1,0)
            F=R*hankel(d,m,1)-hankel(d,m,2)
            j=m
        U=schur(A,p,abs_tol)/(m+1)
        L=-schur(F,p,abs_tol)/(j*(1-R))
    U=(U+U.T)/2
    if L is not None:
        L=(L+L.T)/2
    if np.linalg.eigvalsh(U)[0]<-abs_tol or (L is not None and np.linalg.eigvalsh(U-L)[0]<-abs_tol):
        raise Incompatible("Empty Loewner interval intersected with the PSD cone")
    return L,U


def gaussian_temporal_covariance(c):
    """Block Toeplitz covariance of H consecutive returns under the class."""
    H=len(c)
    p=c.shape[1]
    d=np.diff(np.concatenate((np.zeros_like(c[:1]),c*np.arange(1,H+1)[:,None,None])),axis=0)
    gamma=np.concatenate((d[:1],np.diff(d,axis=0)/2))
    return np.block([[gamma[abs(i-j)] for j in range(H)] for i in range(H)]).reshape(H*p,H*p)
