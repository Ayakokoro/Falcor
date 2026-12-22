"""Package the calibrated 3-D fields and a provenance manifest for Mogwai."""
import hashlib
import json
import shutil

from Rays import HERE, OUT


def main():
    dest=HERE/'Models'
    dest.mkdir(exist_ok=True)
    index=dict(source='../../Poplar-500.npz',fit='calibrated4800',models={})
    for method in ('macro','dual','free'):
        for n in (8,16,32):
            tag=f'{method}-{n}'
            f=OUT/'calibrated4800'/f'{tag}.gpis'
            m=json.loads(f.with_suffix('.json').read_text())
            if m['n']!=n or m['method']!=method or m['moment']!=2. or not m['axis_groups'] or m['iterations']!=4800:
                raise ValueError(f'Unexpected fit configuration in {tag}')
            checksum=hashlib.sha256(f.read_bytes()).hexdigest()
            src=dest/f.name
            shutil.copy2(f,src)
            assert hashlib.sha256(src.read_bytes()).hexdigest()==checksum
            index['models'][tag]=dict(sha256=checksum,bytes=f.stat().st_size,seed=m['seed'],
                                      iterations=m['iterations'],batch=m['batch'],
                                      min_angle=m['angle_range'][0],max_angle=m['angle_range'][1])
    (dest/'manifest.json').write_text(json.dumps(index,indent=2)+'\n',encoding='utf8')
    print('Packed',len(index['models']),'volumes',sum(z['bytes'] for z in index['models'].values()),'bytes')


if __name__=='__main__':
    main()
