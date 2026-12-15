"""Reproduce the interval bounds derived in BoundSingleCell.md (Python stdlib)."""
import json
from math import cos, exp, pi, sin, sqrt
from pathlib import Path
from statistics import NormalDist


OUT = Path(__file__).resolve().parents[2]/"build/Checkerboards/single-cell"
ELL, LIMIT = .32, 1.32           # h = 1, Delta = ell/2
GRID_BINS, SLOPE_BINS = 128, 512
G_BOUND, Q_BOUND = 1.003, 1.8    # rounded up from the interval envelopes


def lattice_envelope():
    """Bound ell * std(G') for all translations of the normalized lattice."""
    bounds = []
    for i in range(GRID_BINS):
        # Reduced coordinate x in [0, 1/4] by periodicity and reflection.
        a, b = i/(4*GRID_BINS), (i+1)/(4*GRID_BINS)
        numerator = denominator = 0.
        for j in range(-6, 7):
            center = .5*j
            lo = max(0., a-center, center-b)
            hi = max(abs(a-center), abs(b-center))
            if hi <= 2.5:
                denominator += exp(-2*hi**2)
            # Max of 2*r*exp(-r^2), plus the derivative of the smooth cutoff.
            r = min(hi, max(lo, sqrt(.5)))
            derivative = 2*r*exp(-r**2)
            if hi >= 2.5:
                derivative += 3*exp(-max(lo, 2.5)**2)
            numerator += derivative**2
        bounds.append(sqrt(numerator/denominator))
    return max(bounds)


def half_chord_envelope():
    """Bound the integral of the signed unit field's RMS slope on either half."""
    bounds = []
    for i in range(SLOPE_BINS):
        lo, hi = 2*LIMIT*i/SLOPE_BINS, 2*LIMIT*(i+1)/SLOPE_BINS
        # Mean cos^2 is bounded by a decreasing function of |phase slope|.
        offset = max(0., .75*lo-LIMIT)
        sinc = sin(.5*lo)/(.5*lo) if lo else 1.
        mean_cos2 = .5*(1+cos(2*offset)*sinc)
        bounds.append(.5*sqrt(hi**2+(G_BOUND/ELL)**2*mean_cos2))
    return max(bounds)


def transmission_floor(p):
    """Lower bound on the more transparent half given midpoint air probability p."""
    u = NormalDist().inv_cdf(p)
    return p-Q_BOUND*exp(-.5*u*u)/(2*pi)


def check():
    g, q = lattice_envelope(), half_chord_envelope()
    if not (g < G_BOUND and q < Q_BOUND):
        raise ArithmeticError(f"Check envelopes {g}, {q} against rounded bounds")
    results = []
    for eps, cap in [(0., .7352), (.005, .7386)]:
        lower = transmission_floor(cap)
        if lower <= .5+eps:
            raise ArithmeticError("Midpoint air probability cap is too low")
        results.append(dict(marginal_tolerance=eps, midpoint_air_upper=cap,
                            half_transmission_lower_at_cap=lower,
                            T12_lower=1-2*eps-cap, covariance_lower=.75-eps-eps**2-cap))
    return dict(scope="axis-aligned unit cell, shared midpoint, continuous normalized lattice",
                ell=ELL, spacing=.5*ELL, phase_limit=LIMIT, grid_bins=GRID_BINS,
                slope_bins=SLOPE_BINS, lattice_derivative_envelope=g,
                lattice_derivative_bound=G_BOUND, half_chord_envelope=q,
                half_chord_bound=Q_BOUND, half_transmission_lower_at_p75=transmission_floor(.75),
                bounds=results)


if __name__ == "__main__":
    result = json.dumps(check(), indent=2, allow_nan=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"bounds.json").write_text(result+"\n", encoding="utf8")
    print(result)
