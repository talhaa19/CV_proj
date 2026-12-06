# OncoScope 3D portable demo: installation

Runs the complete workstation (React frontend, FastAPI backend, AdaMM
inference on the CPU) on one Windows laptop, with no internet connection,
no Vercel and no tunnel. Research use only; not a clinically validated
device.

## What the laptop needs

- Windows 10 or 11, 64-bit, 8 GB RAM. Disk: the ZIP is 315 MB and the
  installed folder about 1.3 GB (1 GB of it the Python packages); keep
  2 GB more free for uploaded studies, which the demo caps at 2 GB.
- **Python 3.12, 64-bit**: the "Windows installer (64-bit)" of any 3.12.x
  release from <https://www.python.org/downloads/windows/>. During
  installation tick "Add python.exe to PATH", or keep the "py launcher"
  option.
- **Microsoft Visual C++ 2015-2022 Redistributable (x64)**, which PyTorch
  needs: <https://aka.ms/vs/17/release/vc_redist.x64.exe>. Many machines
  already have it; SETUP.bat checks and says so if it is missing.

These two installers are the only things that need the internet (or copy
them to the laptop beforehand). Everything else is in this folder.

## Install (once per laptop)

1. Extract the ZIP (right-click, "Extract All..."). It contains one
   folder, `OncoScope3D_Demo`; extracting to `C:\` gives
   `C:\OncoScope3D_Demo`. That folder's full path must stay under 90
   characters, because of Windows' 260-character limit on the installed
   packages; the default location in Downloads is usually short enough,
   and SETUP.bat checks it. Do not run the demo from inside the ZIP
   without extracting it.
2. Double-click **SETUP.bat**. It finds Python 3.12, checks the path length
   and the Visual C++ runtime, creates a fresh environment in `.venv-demo`,
   installs the pinned packages from `wheelhouse\` without internet, and
   checks the AdaMM checkpoints and every bundled file against their
   SHA-256. It takes a few minutes (4 on the development PC) and ends
   with "Setup finished".

## Run

- **START_DEMO.bat** starts the backend and opens <http://127.0.0.1:8765/>
  in the default browser. The first start takes up to a minute while the
  model loads. The window can be closed; the backend keeps running.
- **STOP_DEMO.bat** stops this folder's backend, and nothing else.
- If port 8765 is taken: `START_DEMO.bat --port 8766`.

START_DEMO.bat checks the checkpoints, creates the demo database if needed,
starts the backend, waits until `/api/v1/system/health` answers and the
model is loaded, registers the project's research results, and only then
opens the browser. If anything fails it says what, and the server log is in
`demo_data\logs\`.

## Demo data

`demo_samples\` holds two de-identified validation patients
(Pretreat-MetsToBrain-Masks, CC BY 4.0; see `demo_samples\README.md`):

- complete modalities: `BraTS-MET-00090-000`, upload all four files;
- missing modality: `BraTS-MET-00100-000`, upload all except the `-t1c`
  file (T1Gd).

In **New analysis**, assign `-t1n` to T1, `-t1c` to T1Gd, `-t2w` to T2 and
`-t2f` to FLAIR. One AdaMM analysis takes about a minute on a laptop CPU.

## Where things are

| Path | Contents |
|---|---|
| `demo_data\oncoscope_demo.db` | the demo database; starts empty, with no private studies |
| `demo_data\storage\` | uploaded scans and results |
| `demo_data\logs\` | backend logs, one file per start |
| `data\checkpoints\adamm_deployment\` | the verified AdaMM checkpoints |
| `artifacts\` | the research results shown on the Research page |

To start over with an empty database: STOP_DEMO.bat, delete `demo_data`,
START_DEMO.bat.

A few research records in `artifacts\` name the folders on the development
computer where the original training and evaluation ran. That is
provenance, kept unmodified; the demo never opens those paths.
`bundle_manifest.json` lists the files and the SHA-256 of every file in
this folder.

## Online access (optional)

See [TAILSCALE_FUNNEL.md](TAILSCALE_FUNNEL.md) for a stable public HTTPS
address through Tailscale Funnel, and the limits that protect the laptop
while it is public.

## If something goes wrong

| Message | Fix |
|---|---|
| "Python 3.12 (64-bit) was not found" | install it (above), then run SETUP.bat again |
| "Visual C++ ... runtime ... is not installed" | run `vc_redist.x64.exe` (above), then SETUP.bat |
| "path is too long" | move the folder to e.g. `C:\OncoScope3D_Demo`, run SETUP.bat again |
| "Port 8765 is used by another program" | `START_DEMO.bat --port 8766` |
| "The old .venv-demo folder could not be removed" | run STOP_DEMO.bat first |
| a checkpoint "does not match its recorded SHA-256" | the folder is damaged: extract the ZIP again |
| the page does not load | run START_DEMO.bat again; it reports what failed. The log is in `demo_data\logs\` |
