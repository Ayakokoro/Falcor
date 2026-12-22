"""Mogwai viewer and native Falcor pass settings for the spinodoid slabs."""

from pathlib import Path
import math
import os
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "build/Spinodoid"
SCENE = HERE / "Spinodoid.pyscene"
if "m" not in globals():
    release = HERE.parents[1] / "build/windows-vs2022/bin/Release"
    if (release / "python/falcor").is_dir():
        os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(release / "python"))
import falcor as f  # noqa: E402 - load the release Python bindings

SEED = 419307
SPAN = 1.48
RANGE = 32.0
LEVELS = ("design", "0", "8", "16")
METHODS = ("macro", "single", "dual")


def field(method, level, eighth):
    level = str(level)
    if method not in METHODS or level not in LEVELS or eighth not in (1, 2, 4, 8):
        raise ValueError("Choose macro/single/dual, design/0/8/16 and 1/2/4/8 eighths")
    if level == "design":
        key = "matched" if method == "single" else "design"
    else:
        key = f"{method}-{level}"
    return str((HERE / "Models" / f"{key}-d{eighth}.gpis").resolve(strict=True))


def view(cam, angle):
    a = math.radians(angle)
    cam.position = f.float3(-RANGE * math.sin(a), 0.0, RANGE * math.cos(a))
    cam.target = f.float3(0.0)
    cam.up = f.float3(0.0, 1.0, 0.0)
    cam.aspectRatio = 1.0
    cam.frameHeight = 24.0
    cam.focalLength = 24.0 * RANGE / SPAN


def lighting(reflect):
    return dict(
        sdfFixedAlbedo=f.float3(0.53, 0.47, 0.38) if reflect else f.float3(0.0),
        sdfSunIrradiance=f.float3(3.2, 3.0, 2.8) if reflect else f.float3(0.0),
        sdfSunSkyScale=0.26 if reflect else 1.0,
        sdfDirectOnly=not reflect,
        sdfSunDirection=f.float3(-0.55, 0.83, 0.63),
        sdfSunEnabled=True,
        sdfUseSceneEnvMap=True,
        sdfGroundEnabled=False,
    )


def setup(g, macro, viewer=False):
    method = "macro" if macro else "dual"
    opts = dict(
        sdfFile=field(method, "design", 2),
        seed=SEED,
        jointMaterialMode=0,
        jointClipToBounds=True,
        useRussianRoulette=True,
        russianRouletteStartBounce=1,
        tabulatedOctree=True,
        tabulatedOctreeSigma=3.0,
        tabulatedOctreeLeafSize=1,
        **lighting(False),
    )
    if macro:
        opts.update(tracking="fixed", phase="lambert", maxBounces=20)
    else:
        opts.update(jointRaySpacing=True, sdfBSDF="lambert", latticeSpacingInEll=0.5, kernelRadiusInEll=3.0)
    gp = g.create_pass("GPIS", "MacrofacetGPISPass" if macro else "LatticeGPISPass", opts)
    acc = None
    if viewer:
        acc = g.create_pass("Accumulate", "AccumulatePass", dict(precisionMode="Single"))
        g.add_edge("GPIS.color", "Accumulate.input")
        g.mark_output("Accumulate.output")
    else:
        g.mark_output("GPIS.color")
    return gp, acc


def spin_show(method="dual", level=8, eighth=2, angle=0.0, reflect=False):
    """Switch method, grid, thickness in eighths, incidence and optional lighting."""
    asset = field(method, level, eighth)
    g, gp, acc = spin_graphs[method == "macro"]
    gp.set_properties(dict(sdfFile=asset, seed=SEED, **lighting(reflect)))
    m.setActiveGraph(g)
    view(m.scene.camera, angle)
    acc.reset()


if "m" in globals():
    m = globals()["m"]
    m.resizeFrameBuffer(512, 512)
    spin_graphs = {}
    for macro in (True, False):
        g = f.RenderGraph("Spinodoid / " + ("Macrofacet" if macro else "Lattice"))
        spin_graphs[macro] = (g, *setup(g, macro, viewer=True))
        m.addGraph(g)
    m.loadScene(str(SCENE))
    spin_show()
