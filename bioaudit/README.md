# OncoBoard MDT (v2.0) — Mobile Virtual Tumour Board for Medical Students

A phone-first, guideline-anchored multidisciplinary tumour board (MDT) web application designed for undergraduate medical students. Built with Streamlit to run smoothly on mobile browsers and deploy directly via GitHub and Streamlit Community Cloud.

## Key Features
- **3 Complete Local & Core Oncology Cases (Fictional Patients):**
  1. **Locally Advanced HER2-Positive Breast Cancer (`cT2 cN1 M0`)** — Curative neoadjuvant sequencing & WHO Essential Medicines biosimilar trastuzumab adaptation.
  2. **Locally Advanced Oral Cavity Squamous Cell Carcinoma (`cT3 cN1 M0`)** — Smokeless-tobacco (*naswar*) buccal mucosa disease, primary surgery + adjuvant chemoradiation for ENE/close margins, and WHO-listed cisplatin + uninterrupted radiotherapy access adaptation.
  3. **Chemotherapy-Induced Febrile Neutropenia (`MASCC 26`)** — Oncologic emergency triage (<1-hour empiric antibiotics), MASCC risk stratification, antimicrobial stewardship, and safe 24-hour oral step-down.
- **5-Specialist Multidisciplinary Tumour Board + Consensus Synthesis:** Distinct perspectives from Medical Oncology, Surgical Oncology, Radiation Oncology, Pathology, and Palliative & Supportive Care, plus an MDT Consensus Takeaway at every decision node.
- **Explicit Guideline Traceability:** Every decision and quiz item cites a named guideline, publication year, section, plain-English summary, and direct URL.
- **Subtle Clinical Gamification & Anonymous Pilot Receipt:** Tracks Clinical XP, Trainee Rank, First-Try Guideline Concordance Streak, and unlockable Competency Badges—plus a one-tap copyable **Anonymous Session Summary** for educational pilot evaluation without collecting personal identifiers.
- **Peer Verification & Public Correction Log:** Transparent attribution tracking primary author, second-student verifier, specialist review status, and version changelog.

## Deployment to GitHub & Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository and `app.py`, and click **Deploy**.
3. To connect a custom subdomain (e.g., `mdt.bioaudit.org`), open **App Settings -> General -> Custom domain** in Streamlit Community Cloud and add the provided `CNAME` record in your domain DNS settings.
