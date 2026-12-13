"""Compare matching pixels for frame 90 or the wide M1 view (--coast)."""
import base64
from pathlib import Path
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reference import pfm, out, bakes, native, coast, resolution, base, coast_header

M1_EXPOSURE = 2.75
EXPOSURE = M1_EXPOSURE if coast else 1.5
REGIONS = {
    'fine_forest': [57,91,403,317],
    'coarse_forest': [515,283,622,390],
    'shore': [865,188,1140,307],
    'shallows': [1025,331,1245,503],
} if coast else {
    'sky': [1490,40,1780,220],
    'mountain': [990,35,1240,275],
    'foliage': [175,180,920,550],
    'beach': [80,640,1810,798],
}
Y = np.array([0.2126,0.7152,0.0722])
MATERIAL = ('Shared base colors and tessellated curves, no Ptex or displacement. '
            'PBRT uses Lambert diffuse. Falcor uses Frostbite diffuse and GGX specular.')

def export_hdr(vox):
    with (out/'voxel.pfm').open('wb') as stream:
        stream.write(f'PF\n{vox.shape[1]} {vox.shape[0]}\n-1.0\n'.encode('ascii'))
        np.ascontiguousarray(vox[::-1],dtype='<f4').tofile(stream)
    assert np.array_equal(pfm(out/'voxel.pfm'),vox)
    for name in ['voxel','pbrt-reference']:
        subprocess.run([native.with_name('imgtool.exe'),'convert','--outfile',
                        out/(name+'.exr'),out/(name+'.pfm')],check=True)

def display(array, *, exposure=None):
    if exposure is None:
        exposure = EXPOSURE
    x = np.clip(array * 2**exposure, 0, 1)
    c = np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)
    return Image.fromarray(np.rint(c*255).astype(np.uint8))

def pair_png(a, b):
    width, h = a.size
    row = 68
    image = Image.new('RGB', (width, 2*(h+row)), '#101518')
    d = ImageDraw.Draw(image)
    big = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 29)
    normal = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 24)
    model='Voxels + ocean mesh' if coast else 'Baked voxels'
    view='M1 wide' if coast else 'Frame 90'
    for idx, (im, title) in enumerate(((a,'PBRT v4   /   Triangle meshes'),(b,'Falcor   /   '+model))):
        y = idx*(row+h)
        d.rectangle((20,y+20,25,y+49),fill=('#f6ca88','#6ce2db')[idx])
        d.text((42,y+row//2),title,anchor='lm',font=big,fill='#f0f4f7')
        d.text((width-22,y+row//2),f'{view}     /     {width} × {h}     /     1024 spp     /     +{EXPOSURE} EV',
               anchor='rm',font=normal,fill='#c0cdd0')
        image.paste(im, (0,y+row))
    image.save(out/'comparison.png')

def interactive(stats):
    html=Path(__file__).with_name('comparison.html').read_text(encoding='utf-8')
    if coast:
        labels={'frame':'全画面','fine_forest':'左侧林区 · 约 1 px','coarse_forest':'中部林区 · 约 8 px',
                'shore':'岸边','shallows':'右下浅水区'}
        description=('M1 远景采用针孔相机。林区的 px 表示每个体素边长约占的像素数。'
                     'PBRT v4 通过 Embree 对三角网格求交，Falcor 使用 19 份四层 LOD 体素网格。'
                     '两侧使用相同的海面三角网格（折射率 1.1）、陆地基色和曲线细分。'
                     '参考程序限定一次漫反射和最多八次水面事件，环境光阴影射线直穿水面。')
    else:
        labels={'frame':'全画面','sky':'天空','mountain':'山坡','foliage':'植被','beach':'沙滩'}
        description=('两侧均使用整岛 20 个子场景、烘焙时的基色与曲线细分。'
                     'PBRT v4 使用 Embree 加速求交。Falcor 使用四层 LOD 的体素网格，按帧采样镜头。')
    description+=('陆地反射模型不同。PBRT 使用 Lambert 漫反射，Falcor 使用 Frostbite 漫反射和 GGX 镜面反射。'
                  '亮度差同时受反射模型和体素化影响。')
    regions=[dict(label=label,box=REGIONS.get(key),change=f"{100*(stats[key]['ratio_Y']-1):+.2f}%")
             for key,label in labels.items()]
    fields=dict(width=resolution[0],height=resolution[1],exposure=EXPOSURE,
                view='M1 森林海岸远景' if coast else '第 90 帧',
                model='Falcor 体素与三角形海面' if coast else 'Falcor 体素',
                description=description,regions=json.dumps(regions))
    for key,value in fields.items():
        html=html.replace('@@'+key+'@@',str(value))
    for name in ('pbrt','voxel','difference'):
        encoded=base64.b64encode((out/(name+'.png')).read_bytes()).decode('ascii')
        html=html.replace('@@'+name+'@@','data:image/png;base64,'+encoded)
    assert '@@' not in html
    (out/'compare.html').write_text(html,encoding='utf-8')

def measure(ref, vox):
    a,b = ref@Y,vox@Y
    delta = np.abs(vox-ref)
    return dict(pixels=a.size,pbrt_mean_Y=float(a.mean()),voxel_mean_Y=float(b.mean()),
                ratio_Y=float(b.mean()/a.mean()),linear_RGB_MAE=float(delta.mean()),
                linear_RGB_RMSE=float(np.sqrt(np.mean(np.square(delta,dtype='float64')))),
                luminance_correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]))

def analyze(ref, vox):
    stats={}
    for name,(x0,y0,x1,y1) in {'frame':[0,0,ref.shape[1],ref.shape[0]],**REGIONS}.items():
        s=np.s_[y0:y1,x0:x1]
        stats[name]=measure(ref[s],vox[s])
    return stats

def frame90_inputs():
    check=json.loads((out/'falcor-progress.json').read_text())
    assert check['phase']=='complete' and check['spp']==1024,check
    assert len(json.loads((bakes/'scene.json').read_text())['prototypes'])==20
    stdout = (out/'falcor-stdout.log').read_bytes()
    encoding = 'utf-16' if stdout.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8'
    assert 'Loaded 20 voxel prototypes and 20 instances' in stdout.decode(encoding, errors='replace')
    return np.load(out/'voxel-linear.npy'),dict(
        camera=json.loads((out/'camera.json').read_text()),
        reference='PBRT v4 path maxdepth 1 with Embree 3 and the voxelizer PBRT mesh loader',
        voxel='RayMarchingPass maxBounce 0, 4 LODs, 20 components')

def coast_inputs(ref):
    hybrid=bakes/'hybrid'
    capture=hybrid/'results/forest/M1-wide'
    manifest=json.loads((hybrid/'scene-hybrid.json').read_text())
    protos=[Path(item['file']).stem for item in manifest['prototypes']]
    assert len(protos)==19 and manifest['ocean']['eta']==1.1
    assert (out/'m1.pbrt').read_text(encoding='utf8').startswith(coast_header())
    assert 'PBRT water dielectric eta=1.1' in (out/'pbrt.log').read_text(errors='replace')
    metrics=json.loads((capture/'metrics.json').read_text())
    cam=metrics['coast']
    assert tuple(metrics['resolution'])==resolution and metrics['exposureEV']==EXPOSURE
    assert cam['spp']==1024 and cam['name']=='M1 - Forest coast 1 to 1'
    assert cam['mm']==2100 and cam['frameHeight']==24
    subprocess.run([native.with_name('imgtool.exe'),'convert','--outfile',
                    out/'voxel.pfm',capture/'coast.exr'],check=True)
    vox=pfm(out/'voxel.pfm')
    assert np.isclose(vox.mean(),cam['mean'])
    info=dict(camera=dict(name=cam['name'],film=resolution,focalLength=cam['mm'],
                          frameHeight=cam['frameHeight'],source='m1.pbrt',samples=cam['spp']),
              reference='PBRT v4 CPU path with Embree 3 and baker mesh loader, one diffuse event',
              voxel='RayMarchingPass maxBounce 0, 4 LODs, 19 grids and osOcean triangle mesh',
              ocean='Dielectric eta 1.1, up to 8 water events. Straight environment shadows.',
              falcor_capture=str(capture/'coast.exr'))
    # A single diagnostic ray per pixel, before stochastic coverage. Ocean and
    # background use the same zero value. These masks are not PBRT object IDs.
    diag=capture/'coast-diag.npy'
    if not diag.is_file():
        cache=base/'build/moana-coast11'
        if (cache/'coast.npy').is_file() and np.array_equal(np.load(cache/'coast.npy'),vox):
            diag=cache/'coast-diag.npy'
    if diag.is_file():
        raw=np.load(diag)
        ids=raw[:,:,2].astype(np.uint8)
        assert raw.shape==(*resolution[::-1],4) and np.array_equal(ids>0,raw[:,:,3]>0)
        assert (ids>0).sum()==cam['hitPixels']
        groups={}
        for label in ('isMountainA','isMountainB','ocean_or_background'):
            index=0 if label=='ocean_or_background' else protos.index(label)+1
            mask=ids==index
            group=measure(ref[mask],vox[mask])
            if index:
                group['median_pixels_per_voxel']=float(np.median(1/raw[:,:,1][mask]))
            # Exclude two pixels around transitions to reduce sensitivity to edge placement.
            core=np.lib.stride_tricks.sliding_window_view(np.pad(mask,2),(5,5)).all(axis=(-2,-1))
            group['interior']=measure(ref[core],vox[core])
            groups[label]=group
        info['first_hit']=dict(note='Single Falcor ray before coverage. Interior excludes 2 px borders.',
                               labels=['ocean_or_background']+protos,metrics=groups)
        Image.fromarray(ids).save(out/'first-hit-id.png')
    return vox,info

if __name__=='__main__':
    check=json.loads((out/'pbrt-status.json').read_text())
    assert check['phase']=='complete' and check['spp']==1024,check
    assert (out/'pbrt.log').read_text(errors='replace').count('Cumulative prototypes')==20
    ref=pfm(out/'pbrt-reference.pfm')
    voxel,info=coast_inputs(ref) if coast else frame90_inputs()
    assert ref.shape==voxel.shape==(*resolution[::-1],3)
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
    info.update(environment='cloudy-sunset_4K',
              exposure_EV=EXPOSURE,difference=f'sRGB(4 * 2^{EXPOSURE} * abs(linear RGB difference))',
              material=MATERIAL,
              regions_xyxy_exclusive=REGIONS,metrics=stats)
    (out/'comparison.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(stats,indent=2))
