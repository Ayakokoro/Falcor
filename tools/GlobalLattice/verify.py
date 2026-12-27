"""Check the first descending crossing by independently solving every cubic."""
import json
from pathlib import Path
import sys
import numpy as np


def verify(folder):
    spans = np.loadtxt(folder / 'pieces.csv', delimiter=',', skiprows=1)
    probe = json.loads((folder / 'probe.json').read_text(encoding='utf-8-sig'))
    assert np.isfinite(spans).all()
    hits, errors = 0, []
    groups = np.split(spans, np.flatnonzero(np.diff(spans[:, 0]))+1)
    assert len(groups) == probe['test_rays']
    for path in groups:
        assert path[0, 1] == 0. and path[-1, 2] == 12.
        assert np.array_equal(path[:-1, 2], path[1:, 1])
        assert (path[:, 2] > path[:, 1]).all()
        reference = []
        for _, lo, hi, a, b, c, d, _ in path:
            for root in np.roots([d,c,b,a]):
                t = float(root.real)
                if abs(root.imag) < 1.e-10 and 0 <= t < 1 and b+t*(2*c+t*3*d) < 0:
                    reference.append(lo + (hi-lo)*t)
        observed = path[0,-1]
        assert bool(reference) == (observed>=0), (path[0,0],reference,observed)
        if reference:
            hits += 1
            errors.append(abs(min(reference)-observed))
    assert hits == probe['test_hits'] and max(errors) < 1.e-7
    result = dict(rays=len(groups), forward_pieces=len(spans), first_downcrossings=hits,
                  mismatches=0, max_distance_error=max(errors))
    (folder / 'roots.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(result)


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2] / 'build/GlobalLattice')
