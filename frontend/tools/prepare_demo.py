"""Frontend-only preparation of authorized validation demonstration artifacts."""
import hashlib,json,subprocess,sys,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'frontend/public/visual-kit/real'
OUT.mkdir(parents=True,exist_ok=True)
API='http://127.0.0.1:8000/api/v1'
JOB='e4d271fb-de3e-417a-8c3c-f95a22d7539c'
STUDY='5d06395b-bccd-4422-ad26-889ee064c175'
def get(path):
    with urllib.request.urlopen(API+path) as response:return response.read()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
study=json.loads(get('/studies/'+STUDY))
assert any(j['id']==JOB and j['status']=='completed' for j in study['jobs'])
source=ROOT/'data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz'
uploaded=ROOT/'data/app_storage'/next(f['path'] for f in study['files'] if f['modality']=='4D')
assert sha(source)==sha(uploaded),'Uploaded source identity mismatch'
mask=ROOT/'frontend/artifacts/enhancement/demo-mask.nii.gz'
mask.write_bytes(get('/jobs/'+JOB+'/export/nifti'))
subprocess.run([sys.executable,str(ROOT/'frontend/tools/export_real_mri_assets.py'),'--patient','BRATS_004','--image',str(source),'--mask',str(mask),'--split-manifest',str(ROOT/'data/manifests/msd_task01_splits.json'),'--out',str(OUT)],check=True)
meta=json.loads((OUT/'provenance.json').read_text())
meta.update(job_id=JOB,study_id=STUDY,identity_verified=True,identity_method='SHA-256 of actual study upload equals authorized original; prediction retrieved by this study job ID',renderer='Texture-based axial slice stack; exploded spacing is illustrative, not volumetric ray casting')
# Known earlier verification jobs are registered only after matching their actual uploads.
meta['verified_jobs']={}
for entry in json.loads(get('/studies?limit=100'))['items']:
    s=json.loads(get('/studies/'+entry['id']))
    for f in s['files']:
        p=ROOT/'data/app_storage'/f['path']
        if f['modality']=='4D' and p.name==source.name and p.exists() and sha(p)==meta['image_sha256']:
            for job in s['jobs']:
                if job['status']=='completed':meta['verified_jobs'][job['id']]={'study_id':s['id'],'name':s['name'],'source_sha256':meta['image_sha256']}
for region in ['WT','TC','ET']:(OUT/f'tumor-{region}.glb').write_bytes(get(f'/jobs/{JOB}/mesh/{region}?format=glb'))
(OUT/'hero-fallback.png').write_bytes((OUT/'layer-03.png').read_bytes())
(OUT/'provenance.json').write_text(json.dumps(meta,indent=2))
print('Prepared genuine validation assets; original upload hash verified.')
