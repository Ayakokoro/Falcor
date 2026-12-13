"""Export linear frame 90 renders at a common exposure and compare matching pixels."""
import base64
from pathlib import Path
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reference import pfm, out, bakes, native

EXPOSURE = 1.5
REGIONS = {
    'sky': [1490,40,1780,220],
    'mountain': [990,35,1240,275],
    'foliage': [175,180,920,550],
    'beach': [80,640,1810,798],
}

def export_hdr(vox):
    with (out/'voxel.pfm').open('wb') as stream:
        stream.write(f'PF\n{vox.shape[1]} {vox.shape[0]}\n-1.0\n'.encode('ascii'))
        np.ascontiguousarray(vox[::-1],dtype='<f4').tofile(stream)
    assert np.array_equal(pfm(out/'voxel.pfm'),vox)
    for name in ['voxel','pbrt-reference']:
        subprocess.run([native.with_name('imgtool.exe'),'convert','--outfile',
                        out/(name+'.exr'),out/(name+'.pfm')],check=True)

def display(array):
    x = np.clip(array * 2**EXPOSURE, 0, 1)
    c = np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)
    return Image.fromarray(np.rint(c*255).astype(np.uint8))

def pair_png(a, b):
    width, h = a.size
    row = 68
    image = Image.new('RGB', (width, 2*(h+row)), '#101518')
    d = ImageDraw.Draw(image)
    big = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 29)
    normal = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 24)
    for idx, (im, title) in enumerate(((a,'PBRT v4   /   Triangle meshes'),(b,'Falcor   /   Baked voxels'))):
        y = idx*(row+h)
        d.rectangle((20,y+20,25,y+49),fill=('#f6ca88','#6ce2db')[idx])
        d.text((42,y+row//2),title,anchor='lm',font=big,fill='#f0f4f7')
        d.text((width-22,y+row//2),'Frame 90     /     1920 × 804     /     1024 spp     /     +1.5 EV',
               anchor='rm',font=normal,fill='#c0cdd0')
        image.paste(im, (0,y+row))
    image.save(out/'comparison.png')

def interactive(stats):
    html=Path(__file__).with_name('comparison.html').read_text(encoding='utf-8')
    labels={'frame':'全画面','sky':'天空','mountain':'山坡','foliage':'植被','beach':'沙滩'}
    regions=[dict(label=label,box=REGIONS.get(key),change=f"{100*(stats[key]['ratio_Y']-1):+.2f}%")
             for key,label in labels.items()]
    html=html.replace('@@regions@@',json.dumps(regions))
    for name in ('pbrt','voxel','difference'):
        encoded=base64.b64encode((out/(name+'.png')).read_bytes()).decode('ascii')
        html=html.replace('@@'+name+'@@','data:image/png;base64,'+encoded)
    (out/'compare.html').write_text(html,encoding='utf-8')

def analyze(ref, vox):
    y = np.array([0.2126,0.7152,0.0722])
    delta = np.abs(vox-ref)
    stats={}
    for name,(x0,y0,x1,y1) in {'frame':[0,0,ref.shape[1],ref.shape[0]],**REGIONS}.items():
        s=np.s_[y0:y1,x0:x1]
        a,b = ref[s]@y,vox[s]@y
        stats[name]=dict(pbrt_mean_Y=float(a.mean()),voxel_mean_Y=float(b.mean()),
                         ratio_Y=float(b.mean()/a.mean()),linear_RGB_MAE=float(delta[s].mean()),
                         linear_RGB_RMSE=float(np.sqrt(np.mean(np.square(delta[s],dtype='float64')))),
                         luminance_correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]))
    return stats

if __name__=='__main__':
    for status in ('pbrt-status.json','falcor-progress.json'):
        check=json.loads((out/status).read_text())
        assert check['phase']=='complete' and check['spp']==1024,check
    assert len(json.loads((bakes/'scene.json').read_text())['prototypes'])==20
    stdout = (out/'falcor-stdout.log').read_bytes()
    encoding = 'utf-16' if stdout.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8'
    assert 'Loaded 20 voxel prototypes and 20 instances' in stdout.decode(encoding, errors='replace')
    assert (out/'pbrt.log').read_text(errors='replace').count('Cumulative prototypes')==20
    ref=pfm(out/'pbrt-reference.pfm')
    voxel=np.load(out/'voxel-linear.npy')
    assert ref.shape==voxel.shape==(804,1920,3)
    assert np.isfinite(voxel).all()
    export_hdr(voxel)
    stats=analyze(ref,voxel)
    a=display(ref)
    b=display(voxel)
    a.save(out/'pbrt.png')
    b.save(out/'voxel.png')
    display(4*np.abs(ref-voxel)).save(out/'difference.png')
    pair_png(a,b)
    interactive(stats)
    info=dict(camera=json.loads((out/'camera.json').read_text()),environment='cloudy-sunset_4K',
              exposure_EV=EXPOSURE,difference='sRGB(4 * 2^1.5 * abs(linear RGB difference))',
              reference='PBRT v4 path maxdepth 1 with Embree 3 and the voxelizer PBRT mesh loader',
              voxel='RayMarchingPass maxBounce 0, 4 LODs, 20 components',
              material='baker diffuse fallback, no Ptex or displacement, tessellated curves',
              regions_xyxy_exclusive=REGIONS,metrics=stats)
    (out/'comparison.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(stats,indent=2))
