"""Kübler et al. 2023 (Soft Robotics, arXiv 2305.00967) pressure-to-bending models, Eqs. 4-16.

Usage: python3 kubler_analytic_model.py [p_vine_kPa]   (default 2.0)
Prints per-pouch bend q, bend per length, total bend over 6 pouches, and the tip
vertical displacement of a 360 mm constant-curvature arc.
"""
import math
import sys

from scipy.optimize import fsolve

D = 0.08
L0 = 0.06
W = 0.06
N_POUCH = 6
L_BODY = 0.36


def solve(p, pv, kind):
    fv = math.pi / 4 * D * D * pv
    s = (D - math.sqrt(D * D - W * W)) / 2

    def eqs(x):
        th, q = x
        l1 = L0 * math.sin(th) / th
        if kind == "cPAM":
            f = L0 * W * (p - pv / 2) * math.cos(th) / th
            geo = q * l1 / (2 * math.sin(q / 2)) + q * (D - s)
        else:
            f = 2 / 3 * L0 * W * p * math.cos(th) / th
            h = l1 / 2 * math.tan(th / 8)
            geo = q * l1 / (2 * math.tan(q / 2)) + q * (D + h)
        return [fv * math.sin(q) - f * math.sin(q / 2), L0 - geo]

    return fsolve(eqs, [1.0, 0.2])


def main():
    pv = float(sys.argv[1]) * 1e3 if len(sys.argv) > 1 else 2000.0
    print(f"p_vine = {pv / 1e3:.2f} kPa")
    for kind in ("cPAM", "PM"):
        for p in (10e3, 20e3, 30e3):
            _, q = solve(p, pv, kind)
            tot = N_POUCH * q
            d = L_BODY / tot * (1 - math.cos(tot))
            print(
                f"{kind:4s} {p / 1e3:4.0f} kPa  q/pouch {math.degrees(q):5.2f} deg"
                f"  {math.degrees(q) / (L0 * 100):4.2f} deg/cm  total {math.degrees(tot):5.1f} deg"
                f"  tip dy {d * 1e3:5.1f} mm"
            )


if __name__ == "__main__":
    main()
