# BioAudit — Oncology Evidence Audit

Static web app for bioaudit.org. No backend, no build step, no dependencies. Everything runs in the visitor's browser, so pasted text is never uploaded.

## What it does
- **Trial audit** — paste an oncology abstract or results section. It extracts design, endpoints and statistics, re-computes p-values from hazard-ratio confidence intervals, and flags: impossible or inconsistent numbers, surrogate primary endpoints, unblinded assessor-dependent endpoints, spin around non-significant results, relative-only effects, missing safety/QoL data, early stopping, post hoc findings, and more. Produces a 0–100 reporting-quality score (this is not an efficacy score).
- **Cohort audit** (new, data-driven) — upload a development and an external cohort (CSV/TSV: survival time, event, numeric features such as gene expression). In the browser it fits a ridge Cox model on the development cohort only, tests it externally, and reports: a performance ladder (apparent, cross-validated, external as developed, re-standardized, refit) with bootstrap intervals; an exact four-part breakdown of the performance gap (optimism, weaker signal/attenuation, changed effects, input scale); per-feature coefficient change and dataset shift; calibration slope and risk-group hazard ratios; and plain-language next steps. Includes synthetic demo data. Files never leave the device. The "structure" measure is a correlation-based proxy, not causal discovery (e.g. DirectLiNGAM).
- **Prediction-model audit** — same screen for ML/statistical survival-model papers (switch with the toggle above the text box): external validation, performance drops reported without a diagnosis of why, calibration, uncertainty intervals, baseline comparison, feature-selection leakage, events/sample size, TRIPOD+AI.
- **Number check** — HR/CI/p consistency, absolute vs relative effect (ARR, RRR, NNT), median differences, and an attenuation-vs-structure helper for explaining external performance drops (thresholds adjustable, illustrative only).
- **Appraisal checklist** — 16-item oncology trial appraisal for when you have the full paper.

## Files
- `index.html` — interface
- `cohort.js` — cohort audit engine (CSV parsing, Cox model, C-index, shift diagnostics)
- `engine.js` — text audit engine (also runs in Node: `require('./engine.js').analyze(text)`)
- `samples.js` — four fictional example abstracts

## Run on Streamlit
`app.py` serves the whole interface inside Streamlit. The audit logic is JavaScript that runs in the visitor's browser, so pasted text and uploaded cohort files never reach the Streamlit server.
1. Put all files in the **root** of your GitHub repo: `app.py`, `requirements.txt`, `index.html`, `engine.js`, `samples.js`, `cohort.js`, `README.md`.
2. On Streamlit Community Cloud choose the repo, branch `main`, main file `app.py`.
3. Point `bioaudit.org` at the app with a custom domain (or a redirect, since Community Cloud has limited custom-domain support).
Local test: `pip install -r requirements.txt` then `streamlit run app.py`.

## Deploy as a static site (alternative, no Python)
1. Put index.html, engine.js, samples.js and cohort.js in a repo (replace the old project's contents).
2. Host as static files: GitHub Pages, Netlify, Cloudflare Pages or Vercel all work.
3. In the host's settings add the custom domain `bioaudit.org`, then at your DNS provider add the records the host shows you (usually an A/ALIAS record for the apex and a CNAME for `www`).

## Extending
Each check is one block in `engine.js` calling `flag(id, severity, title, detail)`. Add rules there; the UI picks them up automatically.

## Limits
Heuristic text matching. It can miss or misread unusual wording, tables and figures. Flags are prompts to check the source, not verdicts. Not medical advice.
