"""Check the two-level weights and optionally run the Slang conditioning and continuity tests."""

import numpy as np


def weights(ell, lo, mode):
    hi = 2.5 * lo
    if mode == 1:
        f = (ell - lo) / (hi - lo)
        v = np.stack((1 - f, f))
        norm = np.linalg.norm(v, axis=0)
        return v / norm, np.stack((-f, 1 - f)) / ((hi - lo) * norm**3)

    x = np.clip(lo / ell, 0.4, 1.0)
    minor = x * x <= 0.58
    t = np.where(minor, (x - 0.4) * (x + 0.4), (1 - x) * (1 + x)) / 0.84
    dt = np.where(minor, -2, 2) * x**2 / (0.84 * ell)
    u = 256 * t
    w = np.where(u < 1, u**2 * (2.5 - 1.5 * u) / 16, np.sqrt(t))
    dw = np.where(u < 1, 16 * u * (5 - 4.5 * u), 0.5 / np.maximum(w, 1e-30)) * dt
    other = np.sqrt(1 - w**2)
    d_other = -w * dw / other
    return (np.where(minor, np.stack((w, other)), np.stack((other, w))),
            np.where(minor, np.stack((dw, d_other)), np.stack((d_other, dw))))


def check_gpu():
    import falcor as f
    from pathlib import Path

    device = f.Device(type=f.DeviceType.D3D12)
    count = 4096
    flags = f.ResourceBindFlags.ShaderResource
    errors = device.create_structured_buffer(struct_size=16, element_count=count,
                                             bind_flags=flags | f.ResourceBindFlags.UnorderedAccess)
    for mode in (1, 2):
        shader = f.ComputePass(device, file=Path(__file__).with_name("ValidateTwoLevel.cs.slang"),
                               cs_entry="main", defines={"GPIS_LATTICE_MODE": str(mode)})
        shader.globals.errors = errors
        # Test both the default knot stencil and the runtime weight buffer.
        for spacing, radius in ((0.5, 6), (0.5, 5)):
            offsets = np.arange(radius + 1) * spacing
            values = 0.893243841738 * np.sqrt(spacing) * np.exp(-offsets**2)
            values[-1] = 0
            rows = np.stack([values, -2 * offsets * spacing * values], axis=1)
            inv_v = 1 / (2 * np.sum(rows**2, axis=0) - rows[0]**2)
            stencil = device.create_structured_buffer(struct_size=8, element_count=len(rows), bind_flags=flags)
            stencil.from_numpy(rows.astype(np.float32))
            shader.globals.gStationaryWeights = stencil
            shader.globals.CB.gLatticeSpacingInEll = spacing
            shader.globals.CB.gStationaryRadius = radius
            shader.globals.CB.gStationaryInvVariance = f.float2(*inv_v)
            shader.execute(threads_x=count)
            maximum = np.abs(errors.to_numpy().view(np.float32).reshape(count, 4)).max(axis=0)
            print(f"GPU mode {mode} radius {radius}  max errors (value, slope, continuity, cut) {maximum}")
            assert np.all(maximum < [1e-6, 1e-4, 1e-6, 1e-5]), maximum


def main():
    lo = 2.5**-4
    ell = np.linspace(lo, 2.5 * lo, 200001)
    for mode in (1, 2):
        w, dw = weights(ell, lo, mode)
        np.testing.assert_allclose(np.sum(w**2, axis=0), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.sum(w * dw, axis=0), 0, atol=1e-12)
        # At a level crossing the active layer changes slots. Test both sides.
        right, d_right = weights(ell[-1], 2.5 * lo, mode)
        np.testing.assert_allclose(w[:, -1], right[::-1], atol=1e-14)
        if mode == 2:
            np.testing.assert_allclose([dw[:, -1], d_right], 0, atol=1e-12)
        h = 1e-7 * lo
        p = ell[1:-1]
        fd = (weights(p + h, lo, mode)[0] - weights(p - h, lo, mode)[0]) / (2 * h)
        slope_error = np.max(np.abs((fd - dw[:, 1:-1]) * lo))
        assert slope_error < 1e-6, slope_error
        variance = (w[0] / lo)**2 + (w[1] / (2.5 * lo))**2
        error = np.abs(variance * ell**2 - 1)
        if mode == 2:
            assert error.max() < 0.00643
            p_low = (ell**-2 - (2.5 * lo)**-2) / (lo**-2 - (2.5 * lo)**-2)
            assert error[np.minimum(p_low, 1 - p_low) >= 1 / 256].max() < 1e-13
        print(f"Mode {mode}  max stationary gradient variance error {error.max():.5%}"
              f"  max scaled derivative error {slope_error:.3g}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Also test conditioned jets and scale cuts in Slang.")
    args = parser.parse_args()
    main()
    if args.gpu:
        check_gpu()
