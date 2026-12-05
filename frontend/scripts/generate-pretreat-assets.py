"""Generate small presentation assets only; no training or inference.
First validation patient in the frozen manifest; slices chosen by annotation area.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import nibabel as nib
from PIL import Image
root=Path(__file__).resolve().parents[2]
manifest=json.loads((root/'data/manifests/pretreat_metstobrain_masks_manifest.json').read_text())
case=sorted((r for r in manifest if r['split']=='val'),key=lambda r:r['patient_id'])[0]
out=root/'frontend/public/visual-kit/pretreat'; (out/'hero').mkdir(parents=True,exist_ok=True)
assert hashlib.sha256((root/case['mask_path']).read_bytes()).hexdigest()==case['sha256']['seg']
mask_image=nib.load(root/case['mask_path']); mask=np.asanyarray(mask_image.dataobj)
z=int(np.argmax((mask>0).sum(axis=(0,1))))
colors=np.array([[0,0,0],[217,167,93],[89,183,161],[179,129,188]],dtype=np.uint8)
volumes={}
for m,p in case['modality_paths'].items():
    im=nib.load(root/p)
    assert im.shape==mask.shape and np.allclose(im.affine,mask_image.affine)
    assert hashlib.sha256((root/p).read_bytes()).hexdigest()==case['sha256'][m]
    volumes[m]=np.asarray(im.dataobj,dtype=np.float32)
def render(data,k,overlay=False,transparent=False):
    a=np.flipud(data[:,:,k].T); label=np.flipud(mask[:,:,k].T).astype(int)
    nz=a[a>0]; lo,hi=np.percentile(nz,[1,99.5])
    g=np.clip((a-lo)/max(1,hi-lo)*255,0,255).astype(np.uint8)
    rgb=np.repeat(g[...,None],3,axis=-1)
    if overlay: rgb=np.where((label>0)[...,None],(.45*rgb+.55*colors[label]).astype(np.uint8),rgb)
    if transparent: rgb=np.concatenate([rgb,np.where(g>6,255,0).astype(np.uint8)[...,None]],axis=-1)
    return Image.fromarray(rgb).resize((512,512),Image.Resampling.LANCZOS)
for m,a in volumes.items(): render(a,z).save(out/f'modality-{m}.png')
render(volumes['FLAIR'],z,True).save(out/'annotation-overlay.png')
render(volumes['FLAIR'],z,True).save(out/'hero-fallback.png')
indices=np.linspace(max(0,z-12),min(mask.shape[2]-1,z+12),5).astype(int)
for i,k in enumerate(indices): render(volumes['FLAIR'],int(k),True,True).save(out/'hero'/f'layer-{i:02}.png')
provenance={'patient_id':case['patient_id'],'dataset':'Pretreat-MetsToBrain-Masks','dataset_doi':'10.7937/6be1-r748','license':'CC BY 4.0','split':'validation','selection':'First validation patient in patient-id sort order; axial slice with maximum expert annotation area. No held-out test case used.','axial_voxel':z,'hero_axial_voxels':indices.tolist(),'source_sha256':case['sha256'],'affine':mask_image.affine.tolist(),'shape':list(mask.shape),'overlay':'Expert annotations, NOT AdaMM predictions','labels':{'1':'NET','2':'ED','3':'ET'},'orientation':'Native axial voxel plane, transpose and vertical flip for raster presentation; not a diagnostic orientation viewer.'}
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps({'patient':case['patient_id'],'slice':z,'assets':str(out)}))
