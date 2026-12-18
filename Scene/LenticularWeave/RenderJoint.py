"""Mogwai demo of two JGP1 renderers and a fitted flat-sheet control."""
import json
from pathlib import Path
import sys
import falcor as f

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from RenderGPIS import setup, view, SEED
sys.path.pop(0)

SCENE = HERE / "JointCamera.pyscene"
LEVELS = (201, 101, 51)
FIELD = HERE / "Joint-201.gpis"
FLAT_FIT = HERE / "FlatFit.json"


def flat_atlas(n, folder=HERE):
    path = folder / ("Albedo.png" if n == 800 else f"Flat-{n}.png")
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def flat_beta(folder=HERE):
    return float(json.loads((folder / "FlatFit.json").read_text(encoding="utf8"))["beta"])


def flat_setup(graph, *, n=201, folder=HERE, raw=False):
    options = dict(atlasFile=flat_atlas(n, folder), beta=flat_beta(folder), seed=SEED)
    plane = graph.create_pass("Flat", "FlatWeavePass", options)
    acc = graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("Flat.color", "Accumulate.input")
    graph.mark_output("Accumulate.output")
    if raw:
        graph.mark_output("Flat.color")
    return plane, acc


def joint_setup(graph, *, field=FIELD, macro=False, mode=1, raw=False, depth=False, albedo=True):
    gp, acc = setup(graph, field=field, macro=macro, raw=raw, depth=depth, albedo=albedo)
    gp.set_properties({"jointMaterialMode": mode})
    return gp, acc


if "m" in globals():
    m.resizeFrameBuffer(224, 140)
    joint_graphs = {}
    for name in ("Lattice", "Macrofacet"):
        graph = f.RenderGraph("Sparse joint GPIS / " + name)
        joint_graphs[name] = (graph, *joint_setup(graph, macro=name == "Macrofacet"))
        m.addGraph(graph)
    # Loading a JGP1 by itself still requires no material textures.
    flat_graph = None
    if FLAT_FIT.is_file() and (HERE / "Flat-201.png").is_file():
        flat_graph = f.RenderGraph("Flat sheet / fitted directional albedo")
        plane, plane_acc = flat_setup(flat_graph)
        m.addGraph(flat_graph)
    m.setActiveGraph(joint_graphs["Lattice"][0])
    m.loadScene(str(SCENE))

    def flat_options(**options):
        if flat_graph is None:
            raise RuntimeError("Generate the flat-sheet assets with BakeFlat.py first.")
        plane.set_properties(dict(options, seed=SEED))
        plane_acc.reset()

    def joint_show(name):
        """Switch between 'Flat', 'Lattice' and 'Macrofacet' at the same view."""
        if name == "Flat":
            flat_options()
            m.setActiveGraph(flat_graph)
        else:
            m.setActiveGraph(joint_graphs[name][0])

    def flat_lod(n):
        """Select the flat comparison's print width. 800 uses the original two prints."""
        flat_options(atlasFile=flat_atlas(n))

    def flat_directional(enabled=True):
        """Switch between the fitted directional response and equal mixing."""
        flat_options(beta=flat_beta() if enabled else 0.)

    def joint_view(angle, along=False):
        """0 is face-on, +/-45 switches the print and 180 looks at the backing."""
        view(m.scene.camera, angle, along=along)
        for _, gp, acc in joint_graphs.values():
            gp.set_properties({"seed": SEED})
            acc.reset()
        if flat_graph is not None:
            flat_options()

    def joint_options(**options):
        for _, gp, acc in joint_graphs.values():
            gp.set_properties(dict(options, seed=SEED))
            acc.reset()

    def joint_lod(n):
        """Choose the node count across X or load a custom JGP1 path."""
        asset = HERE / f"Joint-{n}.gpis" if isinstance(n, int) else Path(n).resolve()
        if not asset.is_file():
            raise FileNotFoundError(asset)
        joint_options(sdfFile=str(asset))
        if flat_graph is not None and n in LEVELS:
            flat_lod(n)

    def joint_material(mode):
        """0 area mean, 1 joint albedo, 2 joint albedo with RGB residual noise."""
        joint_options(jointMaterialMode=mode)
        if flat_graph is not None:
            flat_directional(mode != 0)

    def joint_lighting(enabled=True):
        joint_options(sdfPrimaryAlbedo=not enabled, sdfSunEnabled=enabled)
        if flat_graph is not None:
            flat_options(sdfPrimaryAlbedo=not enabled, sdfSunEnabled=enabled)

    def joint_ray_spacing(enabled=True):
        """Change both Lattice spacings using the directional bound. Macrofacet has no lattice."""
        _, gp, acc = joint_graphs["Lattice"]
        gp.set_properties(dict(jointRaySpacing=enabled, seed=SEED))
        acc.reset()

    joint_view(-45)
