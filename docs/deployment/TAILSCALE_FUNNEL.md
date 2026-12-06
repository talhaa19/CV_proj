# Optional online mode: Tailscale Funnel

The portable demo needs no internet. If the presentation also needs a public
link, Tailscale Funnel gives the laptop a stable HTTPS address of the form
`https://<machine-name>.<tailnet-name>.ts.net/`. The address stays the same
across restarts and reboots, unlike a Cloudflare Quick Tunnel, whose
`trycloudflare.com` address is random and changes on every start. Funnel is
included in Tailscale's free Personal plan, and the laptop needs no open
router ports.

**Anyone with the link can use the demo without signing in.** They can upload
MRI, run analyses, and see or delete the studies in the demo database.
Use the bundled de-identified samples only, never private data, and turn
Funnel off when the presentation ends.

## One-time setup

1. Install Tailscale for Windows from <https://tailscale.com/download/windows>
   and sign in.
2. In the admin console (<https://login.tailscale.com/admin>):
   - **DNS**: enable MagicDNS and **HTTPS Certificates**.
   - **Machines**: rename the laptop, for example to `oncoscope-demo`. The
     public address becomes `https://oncoscope-demo.<tailnet-name>.ts.net/`.
   - **Access controls**: Funnel needs the `funnel` node attribute for this
     device. If it is missing, the first `tailscale funnel` command prints a
     link that adds it.
3. Run `tailscale funnel --bg 8765` once (below) and note the address it
   prints. Test it from a phone on mobile data, not on the same Wi-Fi.

## Start

1. Start the demo locally with `START_DEMO.bat` and check
   <http://127.0.0.1:8765/>.
2. In a terminal:

   ```powershell
   tailscale funnel --bg 8765
   ```

   This serves `https://<machine>.<tailnet>.ts.net/` (port 443) from
   `http://127.0.0.1:8765`. `--bg` keeps it running after the terminal
   closes, and across restarts, until it is turned off.

If the demo was started on another port (`START_DEMO.bat --port 8766`), use
that port here.

## Check and stop

```powershell
tailscale funnel status
```

```powershell
tailscale funnel reset
```

`reset` removes the Funnel configuration, so the public address stops
answering. Then stop the backend with `STOP_DEMO.bat`.

## What protects the laptop

The backend stays bound to `127.0.0.1`; only `tailscaled` on the same
laptop forwards public traffic to it (Funnel proxies only to
`http://127.0.0.1`). `START_DEMO.bat` starts the backend with these limits
(each can be changed by setting the environment variable before starting):

| Variable | Demo value | Effect |
|---|---|---|
| `ONCOSCOPE_MAX_CONCURRENT_INFERENCE` | 1 | one AdaMM inference at a time; later jobs wait as "queued" |
| `ONCOSCOPE_MAX_PENDING_JOBS` | 4 | a fifth queued or running job is refused with 503 |
| `ONCOSCOPE_RATE_LIMIT_PER_MINUTE` | 600 | requests per visitor per minute (429 beyond, with `Retry-After`) |
| `ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE` | 60 | uploads, submissions and deletions per visitor per minute |
| `ONCOSCOPE_MAX_UPLOAD_BYTES` | 100 MiB | per uploaded file (413 beyond) |
| `ONCOSCOPE_MAX_STORAGE_BYTES` | 2 GiB | all stored uploads and results (507 beyond) |
| `ONCOSCOPE_MAX_VOXELS` | 64,000,000 | values per NIfTI file, every channel counted, checked from the header before loading (a 4-channel BraTS file has 35.7 million) |
| `ONCOSCOPE_TRUST_LOOPBACK_PROXY` | 1 | count each visitor separately (below) |

Every request through Funnel reaches the backend from `127.0.0.1`. With
`ONCOSCOPE_TRUST_LOOPBACK_PROXY=1` the backend counts each request against
the address in its `X-Forwarded-For` header instead. `tailscaled` overwrites
that header with the address of the connection it received
(`addProxyForwardedHeaders` in `ipn/ipnlocal/serve.go`, which calls
`Header.Set`), so a visitor cannot choose their own identity. The presenter's
own browser on the laptop sends no such header and keeps a separate budget.
Malformed uploads (not NIfTI, truncated, mismatched shapes, non-finite
values, oversized headers) are reported as an invalid study, not a server
error.

## Separate from the existing deployment

Funnel mode does not touch the existing deployment: the Vercel frontend
calling the backend on port 8000 through Cloudflare Tunnel with its API key.
The demo uses its own port (8765), its own database (`demo_data\`), and no
API key.
