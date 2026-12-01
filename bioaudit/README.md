# BioAudit — Oncology Evidence Audit

Static web app for bioaudit.org. No backend, no build step, no dependencies. Everything runs in the visitor's browser, so pasted text is never uploaded.

## What it does
- **Text audit, trial reports** — paste an oncology abstract or results section. It extracts design, endpoints and statistics, re-computes p-values from hazard-ratio confidence intervals (including scientific notation) and flags impossible or inconsistent numbers, surrogate endpoints, unblinded assessor-dependent endpoints, spin, relative-only effects, missing safety/QoL data, early stopping, post hoc findings and more. Flags are grouped into *problems in what the text says* and *not reported in this text* (omissions cost at most 20 points, so short abstracts are not over-penalized). The score measures reporting quality, not efficacy.
- **Text audit, prediction-model papers** — external validation, a performance drop reported without explanation, calibration, uncertainty intervals, baselines, leakage, events. Extracts discrimination and calibration figures. The tool suggests switching mode when the pasted text looks like the other paper type.
- **Batch triage** — separate several abstracts with a line containing only `---` to get a ranked table and a CSV.
- **Exports** — copy or download Markdown, download JSON.
- **Cohort audit** — upload a development and an external cohort (CSV/TSV). Audit either **your own model's risk score** or a penalized Cox reference model fit by BioAudit. Reports: C-index ladder with bootstrap intervals; an exact breakdown of the performance gap (reference mode: optimism, weaker signal, changed effects, scale; own-model mode: shared with a refit reference model vs specific to your score); calibration slope; Kaplan–Meier curves and log-rank test for risk groups; observed/expected events, IPCW Brier score and a calibration plot at the external median follow-up; input shift; and a DirectLiNGAM-style causal-structure comparison (nSHD against a resampling baseline, edge-weight transfer, bootstrap edge stability). Per-patient predictions download as CSV.
- **Number check** — HR/CI/p consistency, ARR/RRR/NNT, median differences, attenuation-vs-structure helper.
- **Checklists** — 16-item trial appraisal, and a prediction-model checklist paraphrased and condensed from TRIPOD+AI (Collins et al., BMJ 2024). Use the official checklist for formal reporting.

## Files
- `app.py`, `requirements.txt` — Streamlit host
- `index.html` — interface
- `engine.js` — text audit engine (also runs in Node)
- `cohort.js` — cohort audit engine (Cox, C-index, survival metrics, own-model audit)
- `causal.js` — DirectLiNGAM-style structure learning and comparison
- `samples.js` — fictional example abstracts

## Run on Streamlit
`app.py` serves the whole interface inside Streamlit. The audit logic is JavaScript that runs in the visitor's browser, so pasted text and uploaded cohort files never reach the Streamlit server.
1. Put all files in the **root** of your GitHub repo: `app.py`, `requirements.txt`, `index.html`, `engine.js`, `samples.js`, `causal.js`, `cohort.js`, `README.md`.
2. On Streamlit Community Cloud choose the repo, branch `main`, main file `app.py`.
3. Point `bioaudit.org` at the app with a custom domain (or a redirect, since Community Cloud has limited custom-domain support).
Local test: `pip install -r requirements.txt` then `streamlit run app.py`.

## Deploy as a static site (alternative, no Python)
1. Put index.html, engine.js, samples.js, causal.js and cohort.js in a repo (replace the old project's contents).
2. Host as static files: GitHub Pages, Netlify, Cloudflare Pages or Vercel all work.
3. In the host's settings add the custom domain `bioaudit.org`, then at your DNS provider add the records the host shows you (usually an A/ALIAS record for the apex and a CNAME for `www`).

## Extending
Each check is one block in `engine.js` calling `flag(id, severity, title, detail)`. Add rules there; the UI picks them up automatically.

## Limits
- LiNGAM needs non-Gaussian data; BioAudit warns when features look near-Gaussian (the synthetic demo does). The implementation is a pairwise-likelihood DirectLiNGAM-style procedure, not the Python `lingam` package.
- In own-model mode, absolute-risk checks assume your score is a log-hazard linear predictor. Rank-only scores get discrimination, risk groups and Kaplan–Meier only.
- Missing values are median-imputed before cross-validation, a small optimistic leak for the cross-validated figure.
Heuristic text matching. It can miss or misread unusual wording, tables and figures. Flags are prompts to check the source, not verdicts. Not medical advice.
