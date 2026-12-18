"""Produce standalone Falcor-compatible grid, VMT2, VBM1 sets for the 32-sample test."""
from pathlib import Path
import hashlib, json, sys, struct, shutil
import numpy as np
here=Path(__file__).resolve().parent
repo=here.parents[2]
study=repo/'captures/moana-mask-bvh'
def fnv(data):
    h=14695981039346656037
    for b in data:
        h=((h^b)*1099511628211)&0xffffffffffffffff
    return h
def pack(case, study=study, *, projection=False):
    assert case in ['cypress','greasewood','moana','original']
    job=study/case
    src=job/'bake'
    file='cluster.bin'
    vbm=(src/(file+'.vbm')).read_bytes()
    mat=(src/(file+'.vmat')).read_bytes()
    head=vbm[:48]
    magic,version,hsize,rsize,res,samples,N,flags,bytecount,digest=struct.unpack('<4s7IQQ',head)
    assert (magic,version,hsize,rsize,res,samples,flags)==(b'VBM1',1,48,68,4,32,0)
    assert len(vbm)==48+68*N and (src/file).stat().st_size==bytecount
    assert mat[:4]==b'VMT2' and struct.unpack_from('<I',mat,16)[0]==N
    assert struct.unpack_from('<QQQQ',mat,32)==(bytecount,digest,len(vbm),fnv(vbm))
    directory=np.frombuffer(mat,dtype='<u4',count=3*N,offset=80).reshape(N,3)
    data={'mask':vbm,'paired':head+(src/'paired.bin').read_bytes(),'bvh':head+(src/'full.bin').read_bytes()}
    meta=np.frombuffer(vbm,dtype='<u4',offset=48).reshape(N,17)[:,16]
    entry=dict(scene=case,payloads=N,stride=rsize,bytes=len(vbm),directions=res**2,surface_samples=samples,
               geometry_sha256=hashlib.sha256((src/file).read_bytes()).hexdigest(),
               material_payload_sha256=hashlib.sha256(mat[80:]).hexdigest(),variants={})
    if projection:
        entry['sampling']={'mask':'area','paired':'projection','bvh':'mixed'}
    for mode,blob in data.items():
        assert len(blob)==len(vbm)
        words=np.frombuffer(blob,dtype='<u4',offset=48).reshape(N,17)
        assert (words[:,16]>>16==0).all()
        assert np.array_equal(words[:,16]&255,directory[:,1])
        if mode=='paired' and not projection:assert np.array_equal(meta,words[:,16])
        newmat=bytearray(mat)
        struct.pack_into('<Q',newmat,56,fnv(blob))
        assert newmat[:56]==mat[:56] and newmat[64:]==mat[64:]
        out=job/'variants'/mode
        out.mkdir(parents=True,exist_ok=True)
        for suffix in ('','.meta','.vpa'):
            if (src/(file+suffix)).exists():shutil.copy2(src/(file+suffix),out/(file+suffix))
        (out/(file+'.vbm')).write_bytes(blob)
        (out/(file+'.vmat')).write_bytes(newmat)
        assert (out/(file+'.vbm')).stat().st_size==48+68*N
        entry['variants'][mode]=dict(sha256=hashlib.sha256(blob).hexdigest(),
            changed_records=int(np.any(words!=np.frombuffer(vbm,dtype='<u4',offset=48).reshape(N,17),axis=1).sum()))
        if case in ('moana','original'):
            prev=repo/'captures'/('moana-shrub-512' if case=='original' else 'moana-transfer/moana')
            for ground in (['normal'] if case=='original' else ['normal','black']):
                cfg=json.loads((prev/('cluster-'+ground+'.json')).read_text(encoding='utf-8-sig'))
                assert len(cfg['prototypes'])==1
                cfg['prototypes'][0]['file']=(out/file).as_posix()
                (out/('cluster-'+ground+'.json')).write_text(json.dumps(cfg,indent=2))
    assert len({x['sha256'] for x in entry['variants'].values()})==3
    (job/'variants/receipt.json').write_text(json.dumps(entry,indent=2))
    print(case,N,len(vbm),entry['variants']['paired']['changed_records'],entry['variants']['bvh']['changed_records'],flush=True)
if __name__=='__main__':
    for case in sys.argv[1:]:pack(case)
