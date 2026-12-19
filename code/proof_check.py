#!/usr/bin/env python3
"""Independent rational checks of the inequalities in the proof guide.

Run python code/proof_check.py from the repository root.
No input files, third-party libraries or simulations are required.
All comparisons use fractions. Only printed decimals are rounded.
"""

from fractions import Fraction as F
from itertools import product


def check(condition, name):
    if not condition:
        raise ArithmeticError(name)


def show(name, value):
    print(f"{name:40} {str(value):>12}  {float(value): .9f}")


def local_coefficients(s):
    """Solve the two satellite equations at mobile position x=0."""
    # The plus spoke is bound, the minus spoke open. Divide by anchor stiffness.
    a11, a12, a22 = F(3, 2) + s, F(-1, 2), F(3, 2)
    det = a11*a22 - a12*a12
    zp = (2*a22 + 2*a12)/det
    zm = (-2*a11 - 2*a12)/det
    alpha, b = zp, -1-zm
    c = s*zp
    check(alpha == 4/(4+3*s) and b == c/4, "satellite elimination")
    return alpha, c, b, c/(1+c)


def equilibrium():
    alpha, c, b, a = local_coefficients(F(1))
    # At an occupied site x=-2/5, the worst load is at kappa=1.
    ceiling = F(2, 5)*(1+c)-c
    slack = ceiling - F(1, 20)
    check(ceiling == F(2, 35) and slack == F(1, 140), "probe ceiling")
    check(c-F(1, 20)-F(2, 5) > 0, "positive mobile at plus site")
    check(1+b > F("1.1"), "no competing minus bond")
    show("Probe ceiling minus P", slack)
    return c, a


def field(x, u, v, plus, minus, q, f, clip):
    """Local normalized velocities with zero backbone drift."""
    pull = plus * max(-clip, min(clip, u-x))
    d = x-v
    return (f-x+pull-minus*d,
            q-F(3, 2)*u+v/2-pull,
            -q-F(3, 2)*v+u/2+minus*d)


def faces(name, q_min, clip, peak):
    """Find the signed extrema on all six faces, including tangent cases."""
    box = ((F("-.65"), F(".39")), (F(2, 3), F("1.2")),
           (F("-1.2"), F("-.4")))
    extrema = [[None, None] for _ in range(3)]
    # At a mobile extremum the backbone contribution points inward.
    # Its worst value is zero when neighboring coordinates equal x.
    # Each velocity is monotone in the remaining coordinates on its own
    # face, even with clipping. Corners therefore give the exact extrema.
    for x, u, v in product(*box):
        for a, b, q, f in product((0, 1), (0, 1), (q_min, F(2)), (-peak, F(0))):
            rates = field(x, u, v, a, b, q, f, clip)
            for j, value in enumerate((x, u, v)):
                side = box[j].index(value)
                old = extrema[j][side]
                order = min if side == 0 else max
                extrema[j][side] = rates[j] if old is None else order(old, rates[j])
    for coord, (lo, hi) in zip("xuv", extrema):
        check(lo >= 0 and hi <= 0, f"{name} {coord} face")
        show(f"{name} {coord}, lower face", lo)
        show(f"{name} {coord}, upper face", hi)
    check(extrema[1][1] == 0, "upper u tangent")
    return extrema


def motion(c, a):
    delta = F(".001")
    check(a+delta < F(".365"), "scalar clipping")
    # Squaring these comparisons avoids rounding a square root.
    check(c*c*((1-a)**2 + F(".01")*a) < (F(".37")-delta)**2,
          "projected clipping")
    scalar = faces("Scalar", F(2), F(".365"), F(".05"))
    check(scalar[1][0] == F(".035"), "scalar lower u face")
    q_min = 2 - F(1, 20)**2
    # The enlarged load range covers the paper's P=1/20.
    vector = faces("Projected", q_min, F(".37"), F(".10"))
    check(vector[1][0] == F(".0275") and vector[2][1] == F("-.0075"),
          "projected satellite faces")
    check(vector[0][0] == 0, "lower x tangent at P=0.10")
    vbar = F("-.93")
    drift = field(F(0), F("1.2"), vbar, 0, 0, q_min, F(0), F(".37"))[2]
    check(drift == F("-.0025"), "minus barrier before attachment")
    show("Unbound minus barrier, upper derivative", drift)
    check(F(2, 3)-F(".39") > F(".25"), "no plus rebinding")
    check(F(2, 3)-F(".37")-vbar > F("1.2"), "no double occupancy")
    # At d=1.2, x>=0 and v<=-.81. Use D/kappa<=1 for the mobile.
    check(F(".39")-F("1.2") < 0 < -2+F(3, 2)*F(".81")+F(1, 3)+F("1.2"),
          "decreasing bound minus gap at d=1.2")
    check(F("1.2")**2 + F(".20")**2 < F("1.3")**2, "no minus rupture")


def parameter_range():
    # c,b,a increase with s and alpha decreases. For q<1, m increases
    # with c and q. The preparation bound h decreases with c.
    alpha_hi, c_lo, b_lo, a_lo = local_coefficients(F(".9"))
    alpha_lo, c_hi, b_hi, a_hi = local_coefficients(F("1.1"))
    q_hi = F(".08")
    m_hi = (c_hi+q_hi)/(1+c_hi)
    h_lo = (4-c_hi)/(1+c_hi)
    r_plus, r_minus = F(".30"), F("1.13")
    check(F(".537") < c_lo <= c_hi < F(".603"), "c interval")
    check(F(".547") < alpha_lo <= alpha_hi < F(".598"), "alpha interval")
    check(F(".349") < a_lo <= a_hi < F(".377"), "a interval")
    check(m_hi < F(".427") and h_lo > F("2.11"), "m and h bounds")
    check(q_hi+m_hi < c_lo, "no competing minus formation")
    check(r_plus < alpha_lo*(1-a_hi), "plus onset")
    slack = 1+b_lo-r_minus
    check(slack == F(29, 6700) and slack > F(".0043"), "minus onset")
    show("Minimum of 1+b-r_minus", slack)
    check(max(r_minus, alpha_hi*(1+a_hi)) < F("1.2"), "minus retention")
    check(F("1.4") < alpha_lo*(1+h_lo), "minus rupture in preparation")
    check((1-b_hi)*h_lo > 1+b_hi+r_plus, "no early plus formation")
    check(F(".0013")*(2+c_hi)*2 < alpha_lo*F(".02"), "probe window")
    transfer = F(".1")*alpha_lo*a_lo/(2*(2+c_hi)**2)
    check(transfer > F(".0014"), "spanning tree transmission")
    show("Conservative transfer lower bound", transfer)


def compatible_residuals():
    """Check the compatible-cut formula on a two-site vector example."""
    # Spoke, satellite and mobile stiffnesses equal one. Backbone weight 1/2.
    # The two residuals are the orthogonal unit vectors. Inverting I+L gives
    # the references a = r + (I+L)^(-1) r / 2, stored by coordinate.
    refs = ((F(11, 8), F(1, 8)), (F(1, 8), F(11, 8)))
    # Direct two-row solve after eliminating satellites. Remove site 1.
    def gap2(active):
        left, right = (3+F(active))/2, F(2)
        det = left*right - F(1, 4)
        total = F(0)
        for a1, a2 in refs:
            x2 = (F(active)*a1/4 + left*a2/2)/det
            total += ((a2-x2)/2)**2
        return total
    before, after = gap2(1), gap2(0)
    check(before == F(1, 4) and after == (1+F(1, 121))/4, "orthogonal transfer")
    check(after > F(".501")**2, "cut exceeds mark 0.001")
    show("Increase in squared orthogonal gap", after-before)


def main():
    c, a = equilibrium()
    motion(c, a)
    parameter_range()
    compatible_residuals()
    print("All rational comparisons passed.")


if __name__ == "__main__":
    main()
