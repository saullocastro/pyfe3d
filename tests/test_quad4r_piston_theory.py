r"""Panel flutter of a simply supported plate modelled with Quad4R, piston
theory with aerodynamic damping, against the analytical relation between
the damped and the undamped eigenvalues

"""
import sys
sys.path.append('..')

import numpy as np
from numpy import isclose
from scipy.sparse.linalg import eigs
from scipy.sparse import coo_matrix

from structfea.shellprop_utils import isotropic_plate
from structfea import Quad4R, Quad4RData, Quad4RProbe, INT, DOUBLE, DOF
from structfea.solver import natural_frequency, complex_frequency


def test_quad4r_piston_theory(plot=False, refinement=1):
    r"""Panel flutter of a simply supported flat plate in a supersonic flow
    along `X`, with the piston theory, see ``update_KA_beta`` of
    :class:`.Quad4R`, and the aerodynamic damping

    Verified: the aerodynamic damping matrix equals the mass matrix on `w`
    times `a = \mu/(\rho h)`; at each Mach number the damped eigenvalues
    `\lambda` of :func:`.complex_frequency` agree with those obtained
    analytically from the undamped ones; the modes decay with
    `Re(\lambda) = -a/2` before the coalescence and grow where `\mu < 0`;
    and the flutter onset with the damping, found by bisection, lies at a
    higher Mach number than the coalescence of the undamped analysis, with
    `\lambda` purely imaginary there.

    Notes
    -----
    The equations of motion are `\boldsymbol{M} \ddot{\boldsymbol{u}} + \boldsymbol{C} \dot{\boldsymbol{u}} +
    \boldsymbol{K} \boldsymbol{u} = \boldsymbol{0}`, with `\boldsymbol{K} = \boldsymbol{K}_{C0} - \beta \boldsymbol{K}_{A_\beta} - \gamma
    \boldsymbol{K}_{A_\gamma}` and the damping matrix `\boldsymbol{C} = -\mu \boldsymbol{C}_A`. For this plate
    in the `XY` plane, `\boldsymbol{C}_A` acts on `w` only and `-\rho h \boldsymbol{C}_A` is the
    block of `w` of the mass matrix, such that `\boldsymbol{C} = a \boldsymbol{M}` on `w`, `a =
    \mu/(\rho h)`, which is asserted. Neglecting the rotary inertia, the
    damped eigenvalues follow from the undamped ones, `\omega^2` of `(\boldsymbol{K} -
    \omega^2 \boldsymbol{M}) \boldsymbol{u} = \boldsymbol{0}`: `\lambda^2 + a \lambda + \omega^2 = 0`,
    i.e. `\lambda = -a/2 \pm \sqrt{a^2/4 - \omega^2}`, against which
    :func:`.complex_frequency` is verified at each Mach number. Hence:

    - below the coalescence of the two lowest frequencies, `\omega^2` real,
      every mode decays with `Re(\lambda) = -a/2`;
    - `\mu = \beta (M^2 - 2)/(U (M^2 - 1))` is negative for `M < \sqrt{2}`,
      and every mode then grows, `Re(\lambda) = -a/2 > 0`;
    - the coalescence, where `\omega^2` becomes complex, is the flutter
      onset of the undamped analysis; with the damping, the onset is at a
      higher Mach number, where a pair `\omega^2` satisfies `|Im(\omega^2)|
      = a \sqrt{Re(\omega^2)}`, i.e. `\lambda = i \sqrt{Re(\omega^2)}`,
      found by bisection.

    """

    data = Quad4RData()
    probe = Quad4RProbe()
    nx = refinement*21
    ny = refinement*21

    a = 0.8
    b = 0.5

    E = 70.e9 # Pa
    nu = 0.3

    rho = 7.8e3 # kg/m3
    h = 0.0035 # m

    xtmp = np.linspace(0, a, nx)
    ytmp = np.linspace(0, b, ny)

    dx = xtmp[1] - xtmp[0]
    dy = ytmp[1] - ytmp[0]

    xmesh, ymesh = np.meshgrid(xtmp, ytmp)
    ncoords = np.vstack((xmesh.T.flatten(), ymesh.T.flatten(), np.zeros_like(ymesh.T.flatten()))).T

    x = ncoords[:, 0]
    y = ncoords[:, 1]
    z = ncoords[:, 2]
    ncoords_flatten = ncoords.flatten()

    inner = np.logical_not(isclose(x, 0) | isclose(x, a) | isclose(y, 0) | isclose(y, b))
    np.random.seed(20)
    rdm_x = (-1 + 2*np.random.rand(x[inner].shape[0]))
    np.random.seed(20)
    rdm_y = (-1 + 2*np.random.rand(y[inner].shape[0]))
    x[inner] += dx*rdm_x*0.4
    y[inner] += dy*rdm_y*0.4

    nids = 1 + np.arange(ncoords.shape[0])
    nid_pos = dict(zip(nids, np.arange(len(nids))))
    nids_mesh = nids.reshape(nx, ny)
    n1s = nids_mesh[:-1, :-1].flatten()
    n2s = nids_mesh[1:, :-1].flatten()
    n3s = nids_mesh[1:, 1:].flatten()
    n4s = nids_mesh[:-1, 1:].flatten()

    num_elements = len(n1s)
    print('num_elements', num_elements)

    KC0r = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
    KC0c = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=INT)
    KC0v = np.zeros(data.KC0_SPARSE_SIZE*num_elements, dtype=DOUBLE)
    Mr = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=INT)
    Mc = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=INT)
    Mv = np.zeros(data.M_SPARSE_SIZE*num_elements, dtype=DOUBLE)
    KA_betar = np.zeros(data.KA_BETA_SPARSE_SIZE*num_elements, dtype=INT)
    KA_betac = np.zeros(data.KA_BETA_SPARSE_SIZE*num_elements, dtype=INT)
    KA_betav = np.zeros(data.KA_BETA_SPARSE_SIZE*num_elements, dtype=DOUBLE)
    KA_gammar = np.zeros(data.KA_GAMMA_SPARSE_SIZE*num_elements, dtype=INT)
    KA_gammac = np.zeros(data.KA_GAMMA_SPARSE_SIZE*num_elements, dtype=INT)
    KA_gammav = np.zeros(data.KA_GAMMA_SPARSE_SIZE*num_elements, dtype=DOUBLE)
    CAr = np.zeros(data.CA_SPARSE_SIZE*num_elements, dtype=INT)
    CAc = np.zeros(data.CA_SPARSE_SIZE*num_elements, dtype=INT)
    CAv = np.zeros(data.CA_SPARSE_SIZE*num_elements, dtype=DOUBLE)

    N = DOF*nx*ny

    prop = isotropic_plate(thickness=h, E=E, nu=nu, rho=rho)

    quads = []
    init_k_KC0 = 0
    init_k_M = 0
    init_k_KA_beta = 0
    init_k_KA_gamma = 0
    init_k_CA = 0
    for n1, n2, n3, n4 in zip(n1s, n2s, n3s, n4s):
        pos1 = nid_pos[n1]
        pos2 = nid_pos[n2]
        pos3 = nid_pos[n3]
        pos4 = nid_pos[n4]
        r1 = ncoords[pos1]
        r2 = ncoords[pos2]
        r3 = ncoords[pos3]
        normal = np.cross(r2 - r1, r3 - r2)[2]
        assert normal > 0
        quad = Quad4R(probe)
        quad.n1 = n1
        quad.n2 = n2
        quad.n3 = n3
        quad.n4 = n4
        quad.c1 = DOF*nid_pos[n1]
        quad.c2 = DOF*nid_pos[n2]
        quad.c3 = DOF*nid_pos[n3]
        quad.c4 = DOF*nid_pos[n4]
        quad.init_k_KC0 = init_k_KC0
        quad.init_k_M = init_k_M
        quad.init_k_KA_beta = init_k_KA_beta
        quad.init_k_KA_gamma = init_k_KA_gamma
        quad.init_k_CA = init_k_CA
        quad.K6ROT = 100.
        quad.update_rotation_matrix(ncoords_flatten)
        quad.update_probe_xe(ncoords_flatten)
        quad.update_KC0(KC0r, KC0c, KC0v, prop)
        quad.update_M(Mr, Mc, Mv, prop)
        quad.update_KA_beta(KA_betar, KA_betac, KA_betav)
        quad.update_KA_gamma(KA_gammar, KA_gammac, KA_gammav)
        quad.update_CA(CAr, CAc, CAv)
        quads.append(quad)
        init_k_KC0 += data.KC0_SPARSE_SIZE
        init_k_M += data.M_SPARSE_SIZE
        init_k_KA_beta += data.KA_BETA_SPARSE_SIZE
        init_k_KA_gamma += data.KA_GAMMA_SPARSE_SIZE
        init_k_CA += data.CA_SPARSE_SIZE

    print('elements created')

    KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
    M = coo_matrix((Mv, (Mr, Mc)), shape=(N, N)).tocsc()
    KA_beta = coo_matrix((KA_betav, (KA_betar, KA_betac)), shape=(N, N)).tocsc()
    KA_gamma = coo_matrix((KA_gammav, (KA_gammar, KA_gammac)), shape=(N, N)).tocsc()
    CA = coo_matrix((CAv, (CAr, CAc)), shape=(N, N)).tocsc()

    print('sparse KC0 and M created')

    bk = np.zeros(N, dtype=bool)
    edges = np.isclose(x, 0.) | np.isclose(x, a) | np.isclose(y, 0) | np.isclose(y, b)
    bk[0::DOF][edges] = True
    bk[1::DOF][edges] = True
    bk[2::DOF][edges] = True

    bu = ~bk

    Kuu = KC0[bu, :][:, bu]
    Muu = M[bu, :][:, bu]
    KA_betauu = KA_beta[bu, :][:, bu]
    KA_gammauu = KA_gamma[bu, :][:, bu]
    CAuu = CA[bu, :][:, bu]

    num_eigenvalues = 7
    print('eig solver begins')
    # solves Ax = lambda M x
    # we have Ax - lambda M x = 0, with lambda = omegan**2
    # NOTE structfea.solver.natural_frequency equilibrates the diagonal
    #      before calling the eigensolver and returns the circular
    #      frequencies already sorted
    omegan, eigvecsu = natural_frequency(Kuu, Muu, num_eigvalues=num_eigenvalues, tol=1e-3)
    print('eig solver end')
    eigvecs = np.zeros((N, eigvecsu.shape[1]), dtype=float)
    eigvecs[bu, :] = eigvecsu

    # panel flutter analysis
    def MAC(mode1, mode2):
        return (mode1@mode2)**2/((mode1@mode1)*(mode2@mode2))

    MACmatrix = np.zeros((num_eigenvalues, num_eigenvalues))
    rho_air = 1.225 # kg/m^3
    v_sound = 343 # m/s
    v_air = np.linspace(1.1*v_sound, 5*v_sound, 20)
    Mach = v_air/v_sound
    betas = rho_air*v_air**2/np.sqrt(Mach**2 - 1)
    radius = 1.
    gammas = betas/(2*radius*np.sqrt(Mach**2 - 1))
    mus = betas/(Mach*v_sound)*((Mach**2 - 2)/(Mach**2 - 1))
    # NOTE the aerodynamic damping matrix C = -mu*CA: for this flat plate
    #      in the XY plane, CA acts on w only and -rho*h*CA is the block of
    #      w of the mass matrix, such that C = (mu/(rho*h))*M on w
    wu = np.zeros(N, dtype=bool)
    wu[2::DOF] = True
    wu = wu[bu]
    Mww = Muu[wu, :][:, wu].toarray()
    assert np.allclose(-rho*h*CAuu[wu, :][:, wu].toarray(), Mww, rtol=0,
                       atol=1e-12*np.abs(Mww).max())
    assert abs(CAuu[~wu, :]).sum() == 0

    def matrices(Mach_):
        """``K`` and ``C`` at the Mach number ``Mach_``, and ``a = mu/(rho*h)``"""

        v = Mach_*v_sound
        beta = rho_air*v**2/np.sqrt(Mach_**2 - 1)
        gamma = beta/(2*radius*np.sqrt(Mach_**2 - 1))
        mu = beta/(Mach_*v_sound)*((Mach_**2 - 2)/(Mach_**2 - 1))
        return (Kuu - beta*KA_betauu - gamma*KA_gammauu, -mu*CAuu,
                mu/(rho*h))

    def undamped(Keff):
        return eigs(A=Keff, M=Muu, k=num_eigenvalues, which='LM', sigma=-1.,
                    tol=1e-10)[0]

    def coalesced(w2):
        return np.any(np.abs(w2.imag) > 1e-6*np.abs(w2))

    max_real = []
    complex_w2 = []

    omegan_vec = []
    for i, beta in enumerate(betas):
        print('analysis i', i)
        # solving generalized eigenvalue problem
        # NOTE KA_beta and KA_gamma are the matrices of the aerodynamic load,
        #      which enter the stiffness with the minus sign
        Keffective = Kuu - beta*KA_betauu - gammas[i]*KA_gammauu
        eigvals, eigvecsu = eigs(A=Keffective, M=Muu,
                k=num_eigenvalues, which='LM', sigma=-1., tol=1e-6, v0=eigvecsu[:, 0])
        # NOTE with v0=eigvecsu[:, 0]) avoids fluctuations in adjacent
        # solutions, while making it a bit slower
        eigvecs = np.zeros((N, num_eigenvalues), dtype=float)
        eigvecs[bu, :] = eigvecsu

        if i == 0:
            eigvecs_ref = eigvecs

        corresp = []
        for j in range(num_eigenvalues):
            for k in range(num_eigenvalues):
                MACmatrix[j, k] = MAC(eigvecs_ref[:, j], eigvecs[:, k])
            if np.isclose(np.max(MACmatrix[j, :]), 1.):
                corresp.append(np.argmax(MACmatrix[j, :]))
            else:
                corresp.append(j)
        omegan_vec.append(eigvals[corresp]**0.5)

        # damped analysis against lambda = -a/2 +- sqrt(a**2/4 - omega**2)
        lam, _ = complex_frequency(Keffective, -mus[i]*CAuu, Muu,
                                   num_eigvalues=num_eigenvalues + 1)
        a = mus[i]/(rho*h)
        s = np.sqrt(a**2/4 - eigvals + 0j)
        lam_ref = np.where((-a/2 + s).imag >= 0, -a/2 + s, -a/2 - s)
        for lr in lam_ref:
            assert np.min(np.abs(lam - lr)) <= 1e-4*abs(lr)
        if mus[i] < 0:
            assert np.all(lam.real > 0)
        elif not coalesced(eigvals):
            assert np.allclose(lam.real, -a/2, rtol=1e-3)
        max_real.append(lam.real.max())
        complex_w2.append(coalesced(eigvals))
        print(np.round(MACmatrix, 2))

        eigvecs_ref = eigvecs[:, corresp].copy()


    omegan_vec = np.array(omegan_vec)

    # flutter onset without and with the aerodynamic damping
    stable = (mus > 0) & (np.array(max_real) < 0)
    i_c = np.flatnonzero(complex_w2)[0]
    i_f = np.flatnonzero((mus > 0) & ~stable)[0]
    assert mus[i_c - 1] > 0 and stable[i_c - 1] and i_f >= i_c
    lo, hi = Mach[i_c - 1], Mach[i_c]
    for _ in range(25):
        mid = 0.5*(lo + hi)
        if coalesced(undamped(matrices(mid)[0])):
            hi = mid
        else:
            lo = mid
    Mach_c = hi
    lo, hi = lo, Mach[i_f]
    for _ in range(25):
        mid = 0.5*(lo + hi)
        K_, C_, _ = matrices(mid)
        lam = complex_frequency(K_, C_, Muu, num_eigvalues=2)[0]
        if lam.real.max() > 0:
            hi = mid
        else:
            lo = mid
    Mach_f = hi
    print('flutter onset: Mach %.5f without damping, %.5f with damping'
          % (Mach_c, Mach_f))
    assert Mach_f > Mach_c + 1e-3
    K_, C_, a = matrices(Mach_f)
    w2 = undamped(K_)
    w2 = w2[np.argmax(np.abs(w2.imag))]
    assert np.isclose(abs(w2.imag), a*np.sqrt(w2.real), rtol=1e-3)
    lam = complex_frequency(K_, C_, Muu, num_eigvalues=2)[0]
    lam = lam[np.argmax(lam.real)]
    assert abs(lam.real) <= 1e-3*abs(lam)
    assert np.isclose(lam.imag, np.sqrt(w2.real), rtol=1e-3)

    if plot:
        import matplotlib.pyplot as plt

        for i in range(num_eigenvalues):
            plt.plot(Mach, omegan_vec[:, i])
        plt.ylabel(r'$\omega_n\ [rad/s]$')
        plt.xlabel('Mach')
        plt.show()


if __name__ == '__main__':
    test_quad4r_piston_theory(plot=True, refinement=1)

