import numpy as np
import sympy
from sympy import simplify, integrate, Matrix, var, symbols

r"""

   ^ y axis
   |
   |
   ______   --> x axis
   1    2
   Reference 2D plane for all derivations

   Timoshenko 3D beam element with consistent shape functions from:
   Luo, Y., 2008, “An Efficient 3D Timoshenko Beam Element with Consistent Shape Functions,” Adv. Theor. Appl. Mech., 1(3), pp. 95–106.

"""

DOF = 6
NUM_NODES = 2

var('x', real=True)
var('L, E, Iyy, Izz, Iyz, G12, G13, GJ, A, Ay, Az', real=True)

# definitions of Eqs. 20 and 21 of Luo, Y., 2008
xi = x/L
# NOTE in Luo 2008 Iy represents the area moment of inertia in the plane of y
#     or rotating about the z axis. Here we say that Izz = Iy
# NOTE in Luo 2008 Iz represents the area moment of inertia in the plane of z
#     or rotating about the y axis. Here we say that Iyy = Iz
Iy = Izz
Iz = Iyy
# NOTE two transverse shear moduli, as the attributes of
#      structfea.beamprop.BeamProp: G12 for the shear strain exy of the plane
#      xy (v, rz) and G13 for exz of the plane xz (w, ry), and the torsional
#      stiffness GJ given directly; see the shear block of D, checked
#      below
# alphay = -12*C44/(C11*L**2), negative: see the Notes of structfea.beamc.BeamC
#     (Luo 2008 Eq. (17); Eq. (21) prints the sign wrongly), from the
#     diagonal of the sectional stiffness matrix C defined below, which is
#     -12*E*Iy/(G12*A*L**2) without the attribute C of BeamProp
# alphaz = -12*C55/(C22*L**2), or -12*E*Iz/(G13*A*L**2) without C
# betay = 1/(1 - alphay)
# betaz = 1/(1 - alphaz)
var('alphay, alphaz, betay, betaz', real=True)

S1 = 1 - xi
S2 = xi
Hv1 = betay*( 2*xi**3 - 3*xi**2 + alphay*xi + 1 - alphay)
Hv2 = betay*(-2*xi**3 + 3*xi**2 - alphay*xi)
Hw1 = betaz*( 2*xi**3 - 3*xi**2 + alphaz*xi + 1 - alphaz)
Hw2 = betaz*(-2*xi**3 + 3*xi**2 - alphaz*xi)
Hrz1 = Htheta1 = L*betay*(xi**3 + (alphay/2 - 2)*xi**2 + (1 - alphay/2)*xi)
Hrz2 = Htheta2 = L*betay*(xi**3 - (1 + alphay/2)*xi**2 + (alphay/2)*xi)
Hry1 = Hpsi1   = -L*betaz*(xi**3 + (alphaz/2 - 2)*xi**2 + (1 - alphaz/2)*xi)
Hry2 = Hpsi2   = -L*betaz*(xi**3 - (1 + alphaz/2)*xi**2 + (alphaz/2)*xi)
Gv1 = 6*betay/L*( xi**2 - xi)
Gv2 = 6*betay/L*(-xi**2 + xi)
Gw1 = -6*betaz/L*( xi**2 - xi)
Gw2 = -6*betaz/L*(-xi**2 + xi)
Grz1 = Gtheta1 = betay*(3*xi**2 + (alphay - 4)*xi + 1 - alphay)
Grz2 = Gtheta2 = betay*(3*xi**2 - (alphay + 2)*xi)
Gry1 = Gpsi1   = betaz*(3*xi**2 + (alphaz - 4)*xi + 1 - alphaz)
Gry2 = Gpsi2   = betaz*(3*xi**2 - (alphaz + 2)*xi)

# Degrees-of-freedom illustrated in Fig. 1 of Luo, Y., 2008
#              u, v, w, phi, psi, theta (for each node)
#              u, v, w, rx, ry, rz
# interpolation according to Eq. 19 of Luo, Y. 2008
Nu =  Matrix([[S1, 0, 0, 0, 0, 0,
               S2, 0, 0, 0, 0, 0]])
Nv =  Matrix([[0, Hv1, 0, 0, 0, Hrz1,
               0, Hv2, 0, 0, 0, Hrz2]])
Nw =  Matrix([[0, 0, Hw1, 0, Hry1, 0,
               0, 0, Hw2, 0, Hry2, 0]])
Nrx = Matrix([[0, 0, 0, S1, 0, 0,
               0, 0, 0, S2, 0, 0]])
Nry = Matrix([[0, 0, Gw1, 0, Gry1, 0,
               0, 0, Gw2, 0, Gry2, 0]])
Nrz = Matrix([[0, Gv1, 0, 0, 0, Grz1,
               0, Gv2, 0, 0, 0, Grz2]])

# u v w  rx  ry  rz  (rows are node 1, node2)

# From Eqs. 8 and 9 in Luo, Y. 2008
# exx = u,x + (-rz,x)*y + (ry,x)*z
# exy = (v,x - rz) - rx,x*z
# exz = (w,x + ry) + rx,x*y
# NOTE integrated over the cross section, (G12*exy**2 + G13*exz**2)/2
#      gives the shear block of D below, with G12*Iyy + G13*Izz, the
#      torsional stiffness of the rigid section without warping, in place
#      of GJ, see the check after D below
# BL = Matrix([
    # Nu.diff(x) + (-Nrz.diff(x))*y + Nry.diff(x)*z,
    #(Nv.diff(x) - Nrz) - Nrx.diff(x)*z,
    #(Nw.diff(x) + Nry) + Nrx.diff(x)*y,
    #])
# dy = dz = 0
# BL = integrate(BL, (y, -hy/2+dy, +hy/2+dy))
# BL = simplify(integrate(BL, (z, -hz/2+dz, +hz/2+dz)))

# From Eqs. 12 in Luo, Y. 2008
D11 = Matrix([
    [ E*A,  E*Ay,  E*Az, 0, 0, 0],
    [E*Ay,  E*Iy, E*Iyz, 0, 0, 0],
    [E*Az, E*Iyz,  E*Iz, 0, 0, 0],
    [   0,     0,     0,   G12*A,      0, -G12*Az],
    [   0,     0,     0,       0,  G13*A,  G13*Ay],
    [   0,     0,     0, -G12*Az, G13*Ay,      GJ]])

# NOTE sectional stiffness matrix C of structfea.beamprop.BeamProp, symmetric,
#      with the 21 independent entries Cij, i <= j, in the order of the
#      strains {eps, gammay, gammaz, kx, ky, kz} of structfea, see
#      structfea.vabs.yu_to_structfea. D is C in the order {exx, ky, kz, gammay,
#      gammaz, kx} of the rows of BL below
C = Matrix(6, 6, lambda i, j: var('C%d%d' % (min(i, j), max(i, j)), real=True))
PERM = [0, 4, 5, 1, 2, 3]
D = C.extract(PERM, PERM)
# NOTE without the attribute C, BeamProp builds C from its 11 stiffness
#      attributes, such that D becomes D11 above
C_FROM_11 = {D[i, j]: D11[i, j] for i in range(6) for j in range(i, 6)}
assert D.subs(C_FROM_11) == D11

# NOTE check of the shear block of D. With the rigid cross section the
#      shear strains at the point (y, z) are exy = gammay - kx*z and
#      exz = gammaz + kx*y, and the section integral of
#      (G12*exy**2 + G13*exz**2)/2 gives the shear block of D with
#      G12*Iyy + G13*Izz, the torsional stiffness of the rigid section
#      without warping, in place of GJ, which is given by the user instead
var('y, z, gammay, gammaz, kx', real=True)
Ushear = sympy.Poly(sympy.expand((G12*(gammay - kx*z)**2
                                  + G13*(gammaz + kx*y)**2)/2), y, z)
section = {(0, 0): A, (1, 0): Ay, (0, 1): Az, (2, 0): Izz, (0, 2): Iyy,
           (1, 1): Iyz}
Ushear = sum(coeff*section[monom] for monom, coeff in Ushear.terms())
Dshear = sympy.hessian(Ushear, (gammay, gammaz, kx))
assert sympy.expand(Dshear - D11[3:, 3:].subs(GJ, G12*Iyy + G13*Izz)) == sympy.zeros(3, 3)
# From Eq. 8 in Luo, Y. 2008
# epsilon = u,x
# kappay = -theta,x = -rz,x
# kappaz = psi,x = ry,x
# gammay = v,x - theta = v,x - rz
# gammaz = w,x + psi = w,x + ry
# kappax = phi,x
# putting in a BL matrix
# BL = derivative of NL

# EXample of Solid element =
# exx = u,x + 1/2(u,x*u,x + v,x*v,x + w,x*w,x)
# exy = u,x + 1/2(v,x*u,y...)
# eyy = v,y + 1/2(u,y*u,y + v,y*v,y + w,y*w,y)
# ezz = w,z + 1/2(u,z*u,z + v,z*v,z + w,z*w,z)

BL = Matrix([
    Nu.diff(x),
    -Nrz.diff(x),
    Nry.diff(x),
    Nv.diff(x) - Nrz,
    Nw.diff(x) + Nry,
    Nrx.diff(x)])

KC0e = BL.T*D*BL
KC0e = integrate(KC0e, (x, 0, L))

print('checking that KC0e reduces to that of the 11 attributes', flush=True)
KC0e11 = integrate(BL.T*D11*BL, (x, 0, L))
assert sympy.expand(KC0e.subs(C_FROM_11) - KC0e11) == sympy.zeros(NUM_NODES*DOF, NUM_NODES*DOF)
print('    OK', flush=True)

print('transformation local to global')
var('r11, r12, r13, r21, r22, r23, r31, r32, r33')
Rlocal2global = Matrix([[r11, r12, r13],
                        [r21, r22, r23],
                        [r31, r32, r33]])
R = sympy.zeros(NUM_NODES*DOF, NUM_NODES*DOF)
for i in range(2*NUM_NODES):
    R[i*DOF//2:(i+1)*DOF//2, i*DOF//2:(i+1)*DOF//2] += Rlocal2global

# NOTE line below to visually check the Rmatrix
# np.savetxt('Rmatrix.txt', R, fmt='% 3s')

nonzero = set()
for ind, val in np.ndenumerate(KC0e):
    if sympy.expand(val) == 0:
        continue
    i, j = ind
    if i > j:
        continue # NOTE ignoring symmetric part
    name = 'KC0e%02d%02d' % (i, j)
    nonzero.add(name)
    print('%s = %s' % (name, simplify(val)))

rows = []
for i in range(NUM_NODES*DOF):
    cols = []
    for j in range(NUM_NODES*DOF):
        if j >= i:
            name = 'KC0e%02d%02d' % (i, j)
        else:
            name = 'KC0e%02d%02d' % (j, i)
        if name in nonzero:
            cols.append(var(name))
        else:
            cols.append(0)
    rows.append(cols)
KC0e = Matrix(rows)
KC0 = R*KC0e*R.T

def name_ind(i):
    if i >= 0*DOF and i < 1*DOF:
        return 'c1'
    elif i >= 1*DOF and i < 2*DOF:
        return 'c2'
    else:
        raise

print()
print()
print('_______________________________________')
print()
print('printing code for sparse implementation')
print('_______________________________________')
print()
print()
KC0_SPARSE_SIZE = 0
for ind, val in np.ndenumerate(KC0):
    if sympy.expand(val) == 0:
        continue
    KC0_SPARSE_SIZE += 1
    i, j = ind
    si = name_ind(i)
    sj = name_ind(j)
    print('            k += 1')
    print('            KC0r[k] = %d+%s' % (i%DOF, si))
    print('            KC0c[k] = %d+%s' % (j%DOF, sj))
print('KC0_SPARSE_SIZE', KC0_SPARSE_SIZE)
print()
print()
for ind, val in np.ndenumerate(KC0):
    if sympy.expand(val) == 0:
        continue
    print('            k += 1')
    print('            KC0v[k] +=', val)
print()
print()
