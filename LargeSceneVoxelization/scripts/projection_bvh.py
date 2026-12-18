"""16x32 mask sampling study. Run build in an x64 VS 2022 shell."""
import json
import sys
import numpy as np
import mask_bvh as base

work = base.repo / "build/moana-mask-projection"
study = base.repo / "captures/moana-mask-projection"


def verify(src, out):
    previous = base.root / out.parent.name / "bake"
    header = np.fromfile(out / "cluster.bin.vbm", "<u4", count=8)
    assert header[:6].tolist() == [0x314d4256, 1, 48, 68, 4, 32]
    n = int(header[6])
    area = base.read_mask(out / "cluster.bin.vbm", n, 48)
    projection = base.read_mask(out / "paired.bin", n)
    mixed = base.read_mask(out / "full.bin", n)
    old = base.read_mask(previous / "full.bin", n)
    sampling = np.fromfile(out / "selection.bin", "<u4").reshape(n, 8)
    totals = dict(nodes=n, lobes=int(np.bitwise_count(area[:, 16] & 255).sum()),
                  elapsed=float((out / "elapsed.txt").read_text()),
                  changed_area_words=int((area != old).sum()),
                  identical_grid=(out / "cluster.bin").read_bytes() == (previous / "cluster.bin").read_bytes(),
                  identical_material=(out / "cluster.bin.vmat").read_bytes()[80:] ==
                                     (previous / "cluster.bin.vmat").read_bytes()[80:])
    names = ["pixels", "empty", "short_lists", "tested", "rejected", "accepted", "repeats"]
    totals.update(zip(names, map(int, sampling[:, 1:].sum(axis=0))))
    np.testing.assert_array_equal(projection[:, 16] & 255, area[:, 16] & 255)
    np.testing.assert_array_equal(mixed[:, 16], projection[:, 16] & area[:, 16])
    selectors = sampling[:, 0]
    active = (area[:, 16] & 255) != 0
    assert np.isin(selectors[active], [0x11111111 << i for i in range(4)]).all()
    # Verify C bit-for-bit, including groups deliberately invalidated when
    # either sampler could not fill that lobe's budget.
    valid = np.zeros(n, dtype=np.uint32)
    counts = np.bitwise_count(area[:, 16] & 255)
    for count in range(1, 9):
        for k in range(count):
            bits = (1 << (32*(k+1)//count)) - (1 << (32*k//count))
            valid[(counts == count) & ((mixed[:, 16] & (256 << k)) != 0)] |= np.uint32(bits)
    sel = selectors[:, None]
    expected = ((area[:, :16] & sel) | (projection[:, :16] & ~sel)) & valid[:, None]
    np.testing.assert_array_equal(mixed[:, :16], expected)
    for label, data in zip(("area", "projection", "mixed"), (area, projection, mixed)):
        totals[label] = dict(valid_lobes=int(np.bitwise_count(data[:, 16] >> 8).sum()),
                             visible_bits=int(np.bitwise_count(data[:, :16]).sum()))
    print(out.parent.name, totals, flush=True)
    (out / "verified.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "build":
            base.build(work, "LSV_MASK_BVH", "MaskBake.exe", extra_defines=("LSV_MASK_PROJECTION=1",))
        else:
            base.run(task, root=study, work=work, verify=verify)
