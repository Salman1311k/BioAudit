# OncoBoard MDT — Mobile Virtual Tumour Board for Medical Students

A phone-first, guideline-anchored multidisciplinary tumour board (MDT) web application designed for undergraduate medical students. Built with Streamlit to run cleanly on mobile browsers and deploy directly via GitHub and Streamlit Community Cloud.

## Key Features
- **3 Complete Local & Core Oncology Cases (Fictional Patients):**
  1. **Locally Advanced HER2-Positive Breast Cancer** (Curative neoadjuvant sequencing & biosimilar trastuzumab resource stratification)
  2. **Locally Advanced Oral Cavity Squamous Cell Carcinoma** (Smokeless tobacco/*naswar*-associated disease, primary surgical vs. adjuvant chemoradiation decisions, and WHO Essential Medicines cisplatin adaptation)
  3. **Chemotherapy-Induced Febrile Neutropenia** (Oncologic emergency triage, MASCC risk stratification, <1-hour empiric antibiotics, and safe low-risk oral step-down)
- **5-Specialist Multidisciplinary Board:** Perspectives from Medical Oncology, Surgical Oncology, Radiation Oncology, Pathology, and Palliative & Supportive Care at every clinical decision step.
- **Explicit Guideline Traceability:** Every decision and quiz item cites a named guideline, publication year, section, plain-English summary, and direct URL.
- **5-Question Pre- and Post-Test:** Anonymous session-based knowledge check measuring immediate score improvement without collecting personal identifiers.
- **Peer Verification & Public Correction Log:** Transparent attribution tracking primary author, second-student verifier, and specialist review status.

## Deployment to GitHub & Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository and `app.py`, and click **Deploy**.
3. To connect a custom subdomain (e.g., `mdt.bioaudit.org`), open **App Settings -> General -> Custom domain** in Streamlit Community Cloud and add the provided `CNAME` record in your domain DNS settings.
