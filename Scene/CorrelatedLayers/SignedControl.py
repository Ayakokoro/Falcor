"""Re-run the existing Checkerboards signed-phase test in an isolated output directory."""
import sys

from Fields import OUT, ROOT


if __name__=="__main__":
    sys.path.insert(0,str(ROOT/"Scene"/"Checkerboards"))
    import CheckSignedLayers as control
    control.WORK=OUT/"signed-control"
    control.SPP=512
    control.main()
