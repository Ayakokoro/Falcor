"""Mogwai --headless --script Scene/Spinodoid/TestViewer.py"""

from pathlib import Path
from runpy import run_path
import traceback

folder = Path(__file__).resolve().parent
m = globals()["m"]
result = folder.parents[1] / "build/Spinodoid/viewer.txt"
result.parent.mkdir(exist_ok=True, parents=True)
try:
    env = run_path(str(folder / "RenderGPIS.py"), init_globals={"m": m})
    tests = []
    for level, t, a, r in [("design", 2, 0, False), (0, 8, 35, False), (8, 4, 10, False), (16, 1, 20, True)]:
        for method in ("macro", "single", "dual"):
            env["spin_show"](method, level, t, a, r)
            m.renderFrame()
            m.renderFrame()
            g, gp, acc = env["spin_graphs"][method == "macro"]
            data = gp.properties
            assert Path(data["sdfFile"]) == Path(env["field"](method, level, t))
            assert data["sdfDirectOnly"] == (not r) and data["sdfUseSceneEnvMap"]
            assert data["jointClipToBounds"] and data["tabulatedOctreeSigma"] == 3.0
            if method == "macro":
                assert data["tracking"] == "fixed"
            else:
                assert data["jointRaySpacing"] and data["latticeSpacingInEll"] == 0.5
            image = g.get_output("Accumulate.output")
            assert image.width == image.height == 512
            tests.append((method, level, t, a, r))
    result.write_text("PASS " + str(tests))
except Exception:
    result.write_text(traceback.format_exc())
finally:
    exit()
