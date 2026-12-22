"""Run in headless Mogwai to exercise reloads, both renderers and both display modes."""
from pathlib import Path
from runpy import run_path
import traceback

here=Path(__file__).resolve().parent
out=here.parents[2]/'build/Poplar/LongRange/viewer.txt'
out.parent.mkdir(exist_ok=True,parents=True)
try:
    context=run_path(str(here/'View.py'),init_globals={'m':m})
    checks=[]
    for n in [8,16,32]:
        context['transport_view'](30. if n==8 else 0.)
        context['transport_lighting'](n!=16)
        for method in ('macro','dual','free'):
            context['transport'](method,n)
            m.renderFrame()
            m.renderFrame()
            g,gp,acc=context['transport_graphs'][method=='macro']
            data=gp.properties
            assert Path(data['sdfFile']).name==f'{method}-{n}.gpis'
            assert data['jointClipToBounds']
            if method=='macro': assert data['tracking']=='fixed'
            else: assert data['jointRaySpacing'] and data['latticeSpacingInEll']==.5
            assert data['sdfPrimaryAlbedo']==(n==16)
            color=g.get_output('Accumulate.output')
            assert color.width==color.height==512
            checks.append((n,method))
    context['transport']('dual',16,'local')
    m.renderFrame()
    out.write_text('PASS '+str(checks))
except Exception:
    out.write_text(traceback.format_exc())
finally:
    exit()
