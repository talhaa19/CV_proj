"""Run in the OncoScope project Python environment, using authorized validation data only.
Exports actual NIfTI slices, optional aligned real predictions and textures. No inference is started.
Example: python tools/export_real_mri_assets.py --image PATH --mask PATH --patient BRATS_004 --split-manifest PATH --out assets/real
Mask must be the backend's (X,Y,Z,3) binary NIfTI TC/WT/ET export, not MSD ground-truth integer labels.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def main():
    import nibabel as nib
    ap=argparse.ArgumentParser();ap.add_argument('--image',type=Path,required=True);ap.add_argument('--mask',type=Path);ap.add_argument('--patient',required=True);ap.add_argument('--split-manifest',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    split=json.loads(a.split_manifest.read_text())['split'];assert a.patient in split['val'] and a.patient not in split['test'], 'Use a frozen validation patient only.'
    assert a.image.name==f'{a.patient}.nii.gz' or a.image.name==f'{a.patient}.nii', 'Patient identity must match source filename.'
    img=nib.load(a.image); assert len(img.shape)==4 and img.shape[-1]==4,'Expected 4D MSD FLAIR/T1w/T1gd/T2w.'
    data=np.asarray(img.dataobj,dtype=np.float32);assert np.isfinite(data).all(),'Nonfinite source image.'
    mask=None
    if a.mask:
        m=nib.load(a.mask);assert m.shape==(*img.shape[:3],3) and np.allclose(m.affine,img.affine,atol=1e-4,rtol=0),'Mask and source grid mismatch.'
        mask=np.asarray(m.dataobj);assert np.isin(mask,[0,1]).all(),'Expected binary TC/WT/ET channels.'
    # Reorient both identically for reproducible visual display; no resampling.
    orient=nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine),nib.orientations.axcodes2ornt(('R','A','S')))
    data=nib.orientations.apply_orientation(data,orient);mask=nib.orientations.apply_orientation(mask,orient) if mask is not None else None
    # For oblique acquisition, refuse to claim anatomical planes.
    affine=img.affine@nib.orientations.inv_ornt_aff(orient,img.shape[:3]);assert np.allclose(affine[:3,:3],np.diag(np.diag(affine[:3,:3])),atol=1e-4),'Oblique/sheared geometry unsupported by this asset exporter.'
    spacing=np.abs(np.diag(affine[:3,:3]));assert np.all(spacing>0)
    a.out.mkdir(parents=True,exist_ok=True)
    center=np.array(data.shape[:3])//2
    if mask is not None and np.any(mask[...,1]): center=np.rint(np.argwhere(mask[...,1]>0).mean(axis=0)).astype(int)
    names=['FLAIR','T1w','T1gd','T2w']; norm=[]
    for c in range(4):
        v=data[...,c];nz=v[v!=0];lo,hi=np.percentile(nz,[1,99]) if nz.size else (0,1);norm.append(np.clip((v-lo)/max(hi-lo,1e-6),0,1)*(v!=0))
    def axial(v,z):return np.flip(v[:,:,z].T,axis=0)
    def grayscale(v,z):return (axial(v,z)*255).astype(np.uint8)
    def overlay(gray,z):
        rgb=np.repeat(gray[...,None],3,axis=-1).astype(float)
        if mask is not None:
            for c,col in [(1,(85,165,142)),(0,(217,163,101)),(2,(169,134,182))]:
                sel=axial(mask[...,c],z)>0;rgb[sel]=.45*rgb[sel]+.55*np.array(col)
        return np.clip(rgb,0,255).astype(np.uint8)
    z=int(center[2]);
    for c,name in enumerate(names):Image.fromarray(grayscale(norm[c],z)).save(a.out/f'modality-{name}.png')
    if mask is not None:Image.fromarray(overlay(grayscale(norm[0],z),z)).save(a.out/'flair-prediction-overlay.png')
    # Seven equally spaced planes centered around the selected slice, no duplicate indices.
    n=data.shape[2];assert n>=7;start=max(0,min(z-9,n-19));indices=np.rint(np.linspace(start,min(n-1,start+18),7)).astype(int);assert len(set(indices))==7
    for i,z0 in enumerate(indices):
        gray=grayscale(norm[0],z0);rgb=overlay(gray,z0);alpha=np.where(gray>0,235,0).astype(np.uint8)
        if mask is not None:alpha[np.any(np.flip(mask[:,:,z0,:].transpose(1,0,2),axis=0)>0,axis=-1)]=255
        rgba=np.dstack((rgb,alpha));im=Image.fromarray(rgba);# Pad to square using physical voxel dimensions, never stretch anatomy.
        w,h=im.size;physical=np.array([w*spacing[0],h*spacing[1]]);sz=np.maximum(1,np.rint(512*physical/physical.max())).astype(int);im=im.resize(tuple(sz),Image.Resampling.BILINEAR);tile=Image.new('RGBA',(512,512));tile.paste(im,((512-im.width)//2,(512-im.height)//2));tile.save(a.out/f'layer-{i:02}.png')
    meta={'patient':a.patient,'split':'validation','image_sha256':sha(a.image),'mask_sha256':sha(a.mask) if a.mask else None,'split_manifest_sha256':sha(a.split_manifest),'source':'MSD Task01 BrainTumour; use dataset license CC BY-SA 4.0 and verify attribution','modality_order':names,'mask_channel_order':['TC','WT','ET'] if mask is not None else None,'mask_identity':'Operator must verify job belongs to this source study; affine alone does not establish patient identity.','axial_slice':int(center[2]),'layer_indices':indices.tolist(),'spacing_mm':spacing.tolist(),'files':{p.name:sha(p) for p in sorted(a.out.glob('*.png'))}}
    (a.out/'provenance.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
