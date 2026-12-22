"""Mogwai viewer for the calibrated Poplar model. Try transport('free', 16)."""
import importlib.util
from pathlib import Path
import falcor as f

ROOT_LR=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('PoplarTransport',ROOT_LR.parent/'RenderGPIS.py')
lr=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)


def transport(method='free',level=16,fit='refined'):
    """Switch the active method and grid. 'local' uses the original assets."""
    if level not in (8,16,32):
        raise ValueError('Use 8, 16 or 32 cells along each axis')
    dirs={'local':lr.HERE,'refined':ROOT_LR/'Models','full':lr.OUTPUT/'LongRange/full',
          'moment':lr.OUTPUT/'LongRange/moment'}
    if fit not in dirs or method not in ('macro','single','dual','free','signed','fixed'):
        raise ValueError('Select a supported method and fit')
    source=lr.field(dirs[fit],method,level)
    g,gp,acc=transport_graphs[method=='macro']
    gp.set_properties(dict(sdfFile=source,seed=lr.SEED))
    m.setActiveGraph(g)
    acc.reset()


def transport_view(angle=0.):
    lr.view(m.scene.camera,angle)
    for _,_,acc in transport_graphs.values():
        acc.reset()


def transport_lighting(enabled=True):
    """False shows coverage 1-T in white with black for clear pixels."""
    c=f.float3(.65,.46,.26) if enabled else f.float3(1.)
    for _,gp,acc in transport_graphs.values():
        gp.set_properties(dict(sdfPrimaryAlbedo=not enabled,sdfFixedAlbedo=c,seed=lr.SEED))
        acc.reset()


if 'm' in globals():
    m.resizeFrameBuffer(512,512)
    transport_graphs={}
    for method in ('macro','free'):
        g=f.RenderGraph('Poplar transport / '+method)
        transport_graphs[method=='macro']=(g,*lr.setup(g,method,16,ROOT_LR/'Models',viewer=True))
        m.addGraph(g)
    m.setActiveGraph(transport_graphs[False][0])
    m.loadScene(str(lr.SCENE))
    transport_view(0.)
