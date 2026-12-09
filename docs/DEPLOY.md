# Deployment

Two halves, deployed separately and joined by one environment variable.

```
Netlify  ──  frontend/, static files built by Vite
   │
   │  VITE_API_URL  (baked in at build time)
   ▼
Hugging Face Space  ──  backend/, FastAPI + Omnipose in Docker
```

Netlify cannot host the back end. The analysis needs PyTorch, OpenCV and the
Omnipose weights in a long-running container; Netlify serves static files and
short-lived functions. Attempting to move the pipeline into a Netlify function
will fail on both the image size and the request timeout.

---

## Back end — Hugging Face Space

The Space is a Docker Space. Its repository root holds what `backend/` holds
here, flattened:

```
Dockerfile
requirements.txt
app.py
classifier_config.json
pipeline/
```

To deploy a change:

1. Copy the files from `backend/` to the Space repository root. `backend/` has
   one extra file, `README_space.md`, which is the Space's own front-matter
   README and must be uploaded as `README.md`.
2. Commit. The Space rebuilds; the first build pulls PyTorch and takes several
   minutes.
3. Confirm the build used the right model:

   ```
   python -c "import omnipose.core as c; print('bact_phase_affinity' in c.C1_MODELS)"
   ```

   and check that the running Space reports config fingerprint `cb040e374115`.

The Space's direct URL — the one the front end calls — is of the form
`https://<owner>-<space>.hf.space`, not the `huggingface.co/spaces/...` page
URL. For this project: `https://thanhlk-cellposevlu.hf.space`.

**Do not keep research data in the Space repository.** Ground-truth masks,
image archives and result spreadsheets are uploaded through the forms at
request time; files committed into the Space only slow its rebuild. They belong
in `data/` here and in the Zenodo deposit.

### CORS

The back end must allow the Netlify origin. If the browser console reports a
blocked cross-origin request after a front-end deployment, the Netlify domain
needs adding to the FastAPI CORS middleware in `app.py`.

---

## Front end — Netlify

`netlify.toml` at the repository root carries the build settings, so connecting
the repository is enough; no manual build command is needed.

| Setting | Value |
|---|---|
| Base directory | `frontend` |
| Build command | `npm ci && npm run build` |
| Publish directory | `dist` |

The publish path is resolved **relative to the base directory**, not to the
repository root. `frontend/dist` with `base = "frontend"` resolves to
`frontend/frontend/dist`, and the deploy fails with *Deploy directory does not
exist* after a build that otherwise succeeded.

Set one environment variable in **Site configuration → Environment variables**:

```
VITE_API_URL = https://thanhlk-cellposevlu.hf.space
```

Vite inlines `import.meta.env.VITE_API_URL` at build time, so this is not read
at run time: changing it requires a redeploy, not just a restart. A build with
the variable unset falls back to `http://localhost:7860`, which produces a
deployed page that fails every request — and fails silently in the network tab,
since the browser simply cannot reach the visitor's own machine.

The SPA fallback is in `netlify.toml` and duplicated in
`frontend/public/_redirects`; either alone is enough, both together are
harmless.

---

## Archival deposit — Zenodo

GitHub holds the maintained development repository; Zenodo holds the frozen,
citable snapshot. They are not substitutes: a reviewer needs a DOI that cannot
change, and a maintainer needs a history that can.

For a new version, open the existing record
(<https://doi.org/10.5281/zenodo.24990398>, concept DOI <https://doi.org/10.5281/zenodo.23062633>) and choose **New version**. The
concept DOI stays the same and resolves to the newest version; each version
also gets its own DOI. Do not create a fresh record — that would mint an
unrelated DOI and leave the manuscript citing a stale deposit.

Update, in the deposit:

- the measurements spreadsheet (recalibrated, config `2026-10a`)
- `classifier_config.json` and its fingerprint
- the ground-truth decks and `hand_masks.json`
- the benchmark result tables
- the repeatability and illumination results
- `README.md` and `MANIFEST.sha256`

Then update the manuscript's Data Availability Statement to the new version DOI
if a specific version is cited, or leave it on the concept DOI if the intent is
"the latest version".
