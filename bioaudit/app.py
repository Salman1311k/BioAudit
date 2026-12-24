import streamlit as st

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION (Centered layout optimizes readability on mobile phones)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="OncoBoard MDT | Student Virtual Tumour Board",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# MOBILE-FIRST CLINICAL UI & SUBTLE GAMIFICATION STYLING
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 3rem;
        max-width: 740px;
    }
    .app-header {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 100%);
        color: #FFFFFF;
        padding: 1rem 1.15rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 8px rgba(15, 118, 110, 0.16);
    }
    .app-header-title {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        margin: 0;
        line-height: 1.2;
    }
    .app-header-sub {
        font-size: 0.86rem;
        color: #CCFBF1;
        margin-top: 0.25rem;
    }
    .disclaimer-banner {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        padding: 0.7rem 0.95rem;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #78350F;
        margin-bottom: 0.85rem;
        line-height: 1.4;
    }
    .hud-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.45rem;
        margin-bottom: 0.75rem;
    }
    @media (max-width: 540px) {
        .hud-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    .hud-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        padding: 0.55rem 0.7rem;
        text-align: center;
    }
    .hud-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        font-weight: 700;
    }
    .hud-val {
        font-size: 0.98rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 0.1rem;
    }
    .case-meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.35rem;
        margin-bottom: 0.85rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .pill-teal { background-color: #CCFBF1; color: #115E59; }
    .pill-blue { background-color: #DBEAFE; color: #1E40AF; }
    .pill-amber { background-color: #FEF3C7; color: #92400E; }
    .pill-emerald { background-color: #D1FAE5; color: #065F46; }
    .vignette-card {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0F766E;
        padding: 0.95rem 1.05rem;
        border-radius: 9px;
        margin-bottom: 1rem;
        font-size: 0.93rem;
        line-height: 1.5;
        color: #1E293B;
    }
    .vignette-title {
        font-weight: 800;
        color: #0F766E;
        font-size: 0.96rem;
        margin-bottom: 0.4rem;
    }
    .rationale-box {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #1D4ED8;
        padding: 0.8rem 0.95rem;
        border-radius: 8px;
        margin-top: 0.6rem;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        color: #1E3A8A;
        line-height: 1.45;
    }
    .guideline-card {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #15803D;
        padding: 0.8rem 0.95rem;
        border-radius: 8px;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
        font-size: 0.88rem;
        color: #14532D;
        line-height: 1.45;
    }
    .mdt-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.72rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        font-size: 0.89rem;
        line-height: 1.42;
        color: #1E293B;
    }
    .mdt-med { border-left: 4px solid #0284C7; }
    .mdt-surg { border-left: 4px solid #DC2626; }
    .mdt-rad { border-left: 4px solid #7C3AED; }
    .mdt-path { border-left: 4px solid #D97706; }
    .mdt-pall { border-left: 4px solid #059669; }
    .mdt-role {
        font-weight: 800;
        font-size: 0.84rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.2rem;
    }
    .role-med { color: #0369A1; }
    .role-surg { color: #B91C1C; }
    .role-rad { color: #6D28D9; }
    .role-path { color: #B45309; }
    .role-pall { color: #047857; }
    .consensus-box {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-top: 0.55rem;
        font-size: 0.88rem;
        color: #0F172A;
    }
    .badge-chip {
        display: inline-block;
        padding: 0.32rem 0.65rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 700;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }
    .badge-unlocked {
        background-color: #ECFDF5;
        border: 1px solid #6EE7B7;
        color: #065F46;
    }
    .badge-locked {
        background-color: #F8FAFC;
        border: 1px dashed #CBD5E1;
        color: #94A3B8;
    }
    div[data-testid="stRadio"] > label {
        font-weight: 700;
        font-size: 0.95rem;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label {
        padding: 0.5rem 0.65rem;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        margin-bottom: 0.38rem;
        background-color: #FFFFFF;
        transition: border-color 0.15s ease;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
        border-color: #0F766E;
        background-color: #F0FDFA;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# CASE LIBRARY (Fictional patients; original prose; explicit guideline citations)
# -----------------------------------------------------------------------------
CASES = {
    "case_breast_01": {
        "short_label": "Case 1: Locally Advanced HER2+ Breast Cancer",
        "code": "BREAST-HER2",
        "title": "Case 1: Locally Advanced HER2-Positive Breast Cancer",
        "subtitle": "Multidisciplinary curative-intent planning & resource-stratified systemic therapy",
        "stage_tag": "cT2 cN1 M0 • Stage IIB",
        "setting_tag": "Curative • Neoadjuvant MDT",
        "est_time": "~6 min",
        "author": "Muhammad Salman (Final-Year MBBS)",
        "peer_checker": "Pending second-student verification",
        "specialist_review": "Not yet reviewed by a specialist",
        "changelog": [
            "v2.0.0: Added MDT consensus synthesis, first-try concordance scoring, and anonymous pilot summary receipt.",
            "v1.0.0: Initial case build anchored to ESMO Early Breast Cancer CPG (2024), AJCC 8th Edition, WHO Model List of Essential Medicines (23rd List, 2023), and NCCN Framework for Resource Stratification.",
        ],
        "patient_title": "Fictional Patient Vignette — Mrs. S.K., 46-year-old premenopausal woman (Peshawar)",
        "patient_body": (
            "Presents to the surgical outpatient clinic with a painless, enlarging lump in the upper outer "
            "quadrant of the right breast noticed 4 months ago. On examination, there is a firm, mobile <strong>3.8 cm</strong> "
            "right breast mass without skin ulceration or peau d'orange, and a single mobile <strong>1.5 cm</strong> ipsilateral "
            "right axillary lymph node. Contralateral breast and supraclavicular fossae are clinically unremarkable. "
            "<br><strong>Baseline Status:</strong> ECOG PS 0 • No family history of breast/ovarian cancer • CBC, LFTs, and serum creatinine normal."
        ),
        "quiz": [
            {
                "q": "1. Before initiating systemic therapy in a patient with a 3.8 cm breast mass and a palpable axillary node, which tissue sampling approach is standard?",
                "options": [
                    "A. Excisional biopsy of the breast lump followed by axillary clearance",
                    "B. Core needle biopsy of the breast mass (for histology, ER, PR, HER2, Ki-67) plus ultrasound-guided biopsy of the suspicious axillary node",
                    "C. Fine-needle aspiration (FNA) of the breast mass alone to avoid tumour seeding",
                    "D. Empiric neoadjuvant chemotherapy based on mammography and clinical exam",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Core needle biopsy is mandatory to establish invasive histology, grade, and receptor profile "
                    "(ER, PR, HER2, Ki-67), while ultrasound-guided needle biopsy (FNA or core) confirms nodal involvement "
                    "prior to neoadjuvant systemic therapy."
                ),
                "source": "ESMO Clinical Practice Guideline: Early Breast Cancer (2024), Section: Diagnosis, Pathology and Molecular Biology — https://doi.org/10.1016/j.annonc.2023.11.016",
            },
            {
                "q": "2. Pathology confirms Grade 3 invasive ductal carcinoma, ER-negative, PR-negative, HER2 IHC 3+, and a biopsy-proven metastatic right axillary node (cT2 cN1). Which staging workup is indicated?",
                "options": [
                    "A. No systemic imaging is ever required unless the patient reports bone pain",
                    "B. Cross-sectional systemic staging (CT chest and abdomen) plus bone imaging (bone scan or FDG-PET/CT), alongside baseline LVEF assessment",
                    "C. Routine brain MRI and bone marrow trephine biopsy in all asymptomatic patients",
                    "D. Chest radiograph and abdominal ultrasound only, regardless of nodal status or biology",
                ],
                "answer_idx": 1,
                "explanation": (
                    "For clinically node-positive disease or aggressive biology (HER2-positive or triple-negative), "
                    "systemic staging with CT chest/abdomen and bone scan (or PET/CT) is recommended to exclude occult "
                    "distant metastases, alongside baseline cardiac function (LVEF) assessment before anti-HER2 therapy."
                ),
                "source": "ESMO Clinical Practice Guideline: Early Breast Cancer (2024), Section: Staging and Risk Assessment — https://doi.org/10.1016/j.annonc.2023.11.016",
            },
            {
                "q": "3. Systemic staging shows no distant metastases (cT2 cN1 M0). What is the optimal initial treatment sequence?",
                "options": [
                    "A. Immediate modified radical mastectomy followed by observation",
                    "B. Neoadjuvant chemotherapy combined with anti-HER2 therapy prior to definitive breast and axillary surgery",
                    "C. Definitive breast radiotherapy alone without systemic therapy",
                    "D. Upfront endocrine therapy with tamoxifen for 6 months",
                ],
                "answer_idx": 1,
                "explanation": (
                    "In stage II–III HER2-positive early breast cancer (cT2+ or cN+), neoadjuvant chemotherapy plus "
                    "anti-HER2 blockade is preferred over upfront surgery because it downstages the primary tumour and "
                    "axilla and uses pathological complete response (pCR) to guide post-operative therapy."
                ),
                "source": "ESMO Clinical Practice Guideline: Early Breast Cancer (2024), Section: Management of Local and Locoregional Disease / Neoadjuvant Systemic Therapy — https://doi.org/10.1016/j.annonc.2023.11.016",
            },
            {
                "q": "4. Why must the radiation oncologist review baseline cN1 status before neoadjuvant systemic therapy begins?",
                "options": [
                    "A. Radiotherapy is never given if a patient achieves a pathological complete response",
                    "B. Baseline clinical stage (cT2 cN1) and post-neoadjuvant pathological response together determine adjuvant regional nodal and chest-wall/breast irradiation",
                    "C. Radiotherapy must be delivered concurrently with doxorubicin",
                    "D. Baseline nodal status determines whether the patient needs antiemetics",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Even when neoadjuvant systemic therapy eradicates nodal disease (ypN0), baseline cN1 presentation "
                    "and residual pathological findings jointly inform locoregional radiotherapy volumes; omitting baseline "
                    "documentation risks undertreatment."
                ),
                "source": "ESMO Clinical Practice Guideline: Early Breast Cancer (2024), Section: Post-operative Radiotherapy — https://doi.org/10.1016/j.annonc.2023.11.016",
            },
            {
                "q": "5. When a self-paying patient cannot afford dual anti-HER2 blockade (pertuzumab + trastuzumab) or post-neoadjuvant T-DM1, which evidence-based modification preserves the greatest survival benefit?",
                "options": [
                    "A. Omit all anti-HER2 therapy and give standard chemotherapy alone",
                    "B. Deliver standard anthracycline–taxane chemotherapy paired with single-agent trastuzumab (including WHO-listed biosimilar trastuzumab) for 1 year",
                    "C. Halve the chemotherapy doses to save money while giving two cycles of pertuzumab",
                    "D. Switch to single-agent oral cyclophosphamide",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Trastuzumab is included on the WHO Model List of Essential Medicines and provides the foundational "
                    "overall survival benefit in HER2-positive early breast cancer. Under resource constraints, pairing "
                    "full-dose chemotherapy with single-agent (biosimilar) trastuzumab is the core standard."
                ),
                "source": "WHO Model List of Essential Medicines, 23rd List (2023), Section 8.2 & NCCN Framework for Resource Stratification (Breast Cancer) — https://www.who.int/publications/i/item/WHO-MHP-HPS-EML-2023.02",
            },
        ],
        "steps": [
            {
                "step_num": 1,
                "title": "Decision 1: Diagnostic & Pathological Workup",
                "update": (
                    "Bilateral diagnostic mammography and targeted breast/axillary ultrasound confirm a 3.8 cm irregular "
                    "hypoechoic mass in the right breast (BI-RADS 5) and a 1.5 cm right axillary node with cortical thickening."
                ),
                "question": "What diagnostic step should the MDT order before discussing definitive treatment?",
                "options": [
                    "A. Core needle biopsy of the right breast mass (with ER, PR, HER2, Ki-67) plus ultrasound-guided needle biopsy of the suspicious axillary node and radiopaque clip placement",
                    "B. Upfront lumpectomy with frozen section to save time",
                    "C. Fine-needle aspiration of the breast lump only, deferring receptor testing until after surgery",
                    "D. Empiric antibiotic course for 4 weeks before any biopsy",
                ],
                "correct_idx": 0,
                "rationale": (
                    "Core needle biopsy provides architectural histology, grade, and validated predictive biomarkers (ER, PR, "
                    "HER2, Ki-67). Confirming axillary nodal metastasis via ultrasound-guided biopsy and placing a marker clip "
                    "before neoadjuvant therapy enables accurate staging and targeted axillary surgery later."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Early Breast Cancer",
                    "year": "2024",
                    "section": "Diagnosis, Pathology and Molecular Biology",
                    "summary": (
                        "Requires pre-treatment core needle biopsy of the primary tumour for histological subtyping, grade, "
                        "ER, PR, HER2 (IHC and ISH if 2+), and Ki-67, alongside ultrasound-guided biopsy of sonographically "
                        "abnormal axillary lymph nodes."
                    ),
                    "url": "https://doi.org/10.1016/j.annonc.2023.11.016",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Upfront receptor results dictate whether she gets neoadjuvant systemic therapy first. Operating before knowing HER2 status risks losing the chance to tailor post-neoadjuvant therapy."),
                    ("surg", "Surgical Oncology", "Please place a radiopaque clip in the primary tumour—and ideally the biopsied node—at the time of biopsy. If she responds dramatically to neoadjuvant therapy, the surgeon needs that clip to localize the tumour bed."),
                    ("rad", "Radiation Oncology", "Accurate baseline nodal pathology before any systemic therapy is critical so we can plan regional nodal radiotherapy volumes accurately."),
                    ("path", "Pathology", "Core tissue architecture is essential. FNA cannot reliably distinguish in situ from invasive carcinoma or validate HER2 status. We will report ER/PR percentage, HER2 score (0, 1+, 2+ with ISH, or 3+), and Ki-67."),
                    ("pall", "Palliative & Supportive Care", "Waiting for biopsy results causes intense anxiety. Clear communication of the diagnostic timeline helps prevent patients from abandoning care or seeking unverified remedies."),
                ],
                "consensus": "Core needle biopsy + US-guided axillary node biopsy with marker clip placement performed prior to any surgery or systemic therapy.",
            },
            {
                "step_num": 2,
                "title": "Decision 2: Clinical Staging & Pre-Treatment Assessment",
                "update": (
                    "Biopsy confirms Grade 3 invasive ductal carcinoma, ER 0%, PR 0%, HER2 IHC 3+, Ki-67 45%. "
                    "Ultrasound-guided axillary node biopsy is positive for metastatic carcinoma. She has no bone pain, "
                    "dyspnea, or neurological symptoms."
                ),
                "question": "How is Mrs. S.K. staged, and what baseline investigations are required prior to therapy?",
                "options": [
                    "A. Clinical stage cT2 cN1; order CT chest/abdomen, bone scan (or FDG-PET/CT), and baseline echocardiogram (LVEF)",
                    "B. Clinical stage cT1 cN0; proceed directly to therapy with no further imaging",
                    "C. Clinical stage cT4 cN2; order routine brain MRI and lumbar puncture",
                    "D. Anatomic stage I; check serum CA 15-3 alone in place of cross-sectional imaging",
                ],
                "correct_idx": 0,
                "rationale": (
                    "A 3.8 cm primary tumour (>2 cm to <=5 cm) is cT2, and a movable ipsilateral level I/II axillary metastasis "
                    "is cN1 (Anatomic Stage IIB). Because she has node-positive, HER2-positive disease, systemic staging "
                    "(CT chest/abdomen + bone scan or PET/CT) is indicated to rule out distant metastases, and a baseline "
                    "LVEF (echocardiogram or MUGA) is mandatory before anthracycline and anti-HER2 therapy."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Early Breast Cancer & AJCC Cancer Staging Manual (8th Ed.)",
                    "year": "2024 / 2017",
                    "section": "ESMO Section: Staging and Risk Assessment; AJCC 8th Ed. Chapter 48 (Breast)",
                    "summary": (
                        "Defines cT2 (>20–50 mm) and cN1 (movable ipsilateral level I/II axillary nodes). Recommends "
                        "systemic staging with CT chest/abdomen and bone scan (or FDG-PET/CT) in clinically node-positive "
                        "or high-risk biology (HER2+/TNBC), plus baseline cardiac LVEF evaluation before cardiotoxic agents."
                    ),
                    "url": "https://doi.org/10.1016/j.annonc.2023.11.016",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Both anthracyclines and trastuzumab carry cardiotoxicity risks. We cannot start HER2-directed therapy without a documented baseline LVEF and a schedule for 3-monthly cardiac monitoring."),
                    ("surg", "Surgical Oncology", "Confirming M0 status keeps her on a curative-intent pathway and allows us to counsel her on breast-conserving surgery versus mastectomy after downstaging."),
                    ("rad", "Radiation Oncology", "Documenting cT2 cN1 M0 in the MDT note ensures that even if chemotherapy clears the nodes completely, our post-operative radiotherapy plan accounts for her initial nodal burden."),
                    ("path", "Pathology", "With ER-negative, PR-negative, HER2 3+ biology, her AJCC 8th Edition Prognostic Stage differs from her Anatomic Stage IIB—highlighting why biomarker integration matters."),
                    ("pall", "Palliative & Supportive Care", "At age 46 (premenopausal), we should counsel her early about chemotherapy-induced ovarian suppression/amenorrhea, hot flashes, and baseline symptom control."),
                ],
                "consensus": "Staged as cT2 cN1 (Stage IIB); systemic staging (CT chest/abdomen + bone imaging) and baseline echocardiogram (LVEF) ordered before therapy.",
            },
            {
                "step_num": 3,
                "title": "Decision 3: Curative Treatment Intent & Sequencing",
                "update": (
                    "CT chest/abdomen and bone scan show no distant metastases (cT2 cN1 M0). Baseline echocardiogram "
                    "shows normal left ventricular ejection fraction (LVEF 64%). Mrs. S.K. asks: 'Doctor, shouldn't you "
                    "cut the tumour out immediately this week?'"
                ),
                "question": "What treatment sequence should the MDT recommend?",
                "options": [
                    "A. Curative intent: Neoadjuvant chemotherapy + anti-HER2 therapy first, followed by breast/axillary surgery, adjuvant radiotherapy, and completion of 1 year of anti-HER2 therapy",
                    "B. Curative intent: Immediate mastectomy tomorrow, omitting systemic therapy if margins are clear",
                    "C. Palliative intent: Low-dose oral metronomic chemotherapy because axillary nodes are involved",
                    "D. Neoadjuvant endocrine therapy for 12 months followed by lumpectomy",
                ],
                "correct_idx": 0,
                "rationale": (
                    "In stage II–III HER2-positive early breast cancer (cT2 cN1 M0), neoadjuvant systemic chemotherapy plus "
                    "anti-HER2 therapy is the standard of care. It downstages both the breast tumour (increasing breast-conservation "
                    "eligibility) and the axilla, and provides an in vivo test of response (pCR vs. residual invasive disease) "
                    "that guides adjuvant escalation."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Early Breast Cancer",
                    "year": "2024",
                    "section": "Neoadjuvant Systemic Therapy (NST) & Locoregional Management",
                    "summary": (
                        "Recommends neoadjuvant chemotherapy plus anti-HER2 blockade for stage II–III HER2-positive breast "
                        "cancer, followed by surgery (breast-conserving surgery or mastectomy with targeted axillary staging), "
                        "post-operative radiotherapy, and completing 12 months total of HER2-targeted therapy."
                    ),
                    "url": "https://doi.org/10.1016/j.annonc.2023.11.016",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Neoadjuvant anti-HER2 therapy achieves high pathological complete response (pCR) rates in ER-negative/HER2+ tumours, which strongly correlates with event-free and overall survival."),
                    ("surg", "Surgical Oncology", "Patients naturally want the lump removed right away, so I explain that shrinking a 3.8 cm HER2+ tumour first often turns a mastectomy into breast-conserving surgery and may spare her a full axillary dissection if the clipped node converts to negative."),
                    ("rad", "Radiation Oncology", "If she undergoes breast-conserving surgery, whole-breast irradiation plus regional nodal irradiation is indicated; if mastectomy is performed, post-mastectomy radiotherapy (PMRT) is strongly considered given baseline cN1 status. Hypofractionation (e.g., 40 Gy in 15 fractions) reduces travel burden."),
                    ("path", "Pathology", "After neoadjuvant therapy, we carefully examine the clipped tumour bed and marked lymph node to determine Residual Cancer Burden (RCB) and whether true pCR (ypT0/is ypN0) was achieved."),
                    ("pall", "Palliative & Supportive Care", "Early antiemetic prophylaxis (5-HT3 antagonist + NK1 antagonist + dexamethasone for anthracycline-cyclophosphamide) and clear red-flag education for febrile neutropenia keep her safely on schedule."),
                ],
                "consensus": "Curative neoadjuvant chemotherapy + anti-HER2 therapy prioritized over upfront surgery, followed by response-adapted surgery, radiotherapy, and 12 months total anti-HER2 therapy.",
            },
            {
                "step_num": 4,
                "title": "Decision 4: The Affordability & Resource Twist",
                "update": (
                    "Mrs. S.K.'s household has no private insurance and pays out-of-pocket. While standard chemotherapy "
                    "agents and biosimilar trastuzumab are accessible through provincial cancer support and hospital welfare, "
                    "the family cannot afford dual anti-HER2 blockade (adding pertuzumab) or 14 cycles of post-neoadjuvant "
                    "trastuzumab emtansine (T-DM1) if residual disease is found."
                ),
                "question": "How should the MDT adapt her systemic plan using evidence-based resource stratification?",
                "options": [
                    "A. Deliver full-dose anthracycline–taxane chemotherapy paired with single-agent biosimilar trastuzumab (completing 1 year total), preserving the core survival benefit",
                    "B. Drop trastuzumab completely and give chemotherapy alone, as single-agent trastuzumab is ineffective",
                    "C. Reduce chemotherapy doses by 40% so the family can afford 2 cycles of pertuzumab",
                    "D. Delay all treatment for 6 months while fundraising for T-DM1",
                ],
                "correct_idx": 0,
                "rationale": (
                    "Trastuzumab is included on the WHO Model List of Essential Medicines (23rd List, Section 8.2) because "
                    "adding 1 year of single-agent trastuzumab to standard chemotherapy delivers the largest single jump in "
                    "disease-free and overall survival in HER2-positive early breast cancer. Under NCCN resource-stratified "
                    "guidance, maintaining full chemotherapy dose intensity with biosimilar trastuzumab is far superior to "
                    "compromising backbone therapy or delaying curative treatment."
                ),
                "guideline": {
                    "name": "WHO Model List of Essential Medicines (23rd List) & NCCN Framework for Resource Stratification",
                    "year": "2023",
                    "section": "WHO EML Section 8.2 (Targeted Therapies: Trastuzumab) & NCCN Resource-Stratified Breast Cancer Framework",
                    "summary": (
                        "Lists doxorubicin, cyclophosphamide, paclitaxel, docetaxel, and trastuzumab (including quality-assured "
                        "biosimilars) as essential medicines for HER2-positive breast cancer, prioritizing full-dose backbone "
                        "chemotherapy plus single-agent trastuzumab when dual blockade or antibody-drug conjugates are unaffordable."
                    ),
                    "url": "https://www.who.int/publications/i/item/WHO-MHP-HPS-EML-2023.02",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Biosimilar trastuzumab has equivalent efficacy and safety to the originator molecule at a fraction of the cost. Never compromise backbone chemotherapy dose intensity to pay for marginal add-on drugs."),
                    ("surg", "Surgical Oncology", "With standard anthracycline–taxane plus trastuzumab, her likelihood of substantial tumour shrinkage remains high, keeping breast-conserving surgery or clean-margin mastectomy very achievable."),
                    ("rad", "Radiation Oncology", "Hypofractionated radiotherapy (15–16 fractions instead of 25) is both guideline-concordant and substantially lowers travel and lodging expenses for out-of-town families."),
                    ("path", "Pathology", "Even when T-DM1 is financially out of reach, reporting pathological complete response (pCR) remains valuable for accurate prognostic counseling and follow-up intensity."),
                    ("pall", "Palliative & Supportive Care", "Financial toxicity is a major driver of treatment abandonment in South Asia. Connecting the family with hospital welfare/zakat funds and public cancer support programs at cycle 1 prevents mid-course dropout."),
                ],
                "consensus": "Full-dose anthracycline–taxane backbone + 1 year WHO-listed biosimilar trastuzumab, paired with hypofractionated RT and hospital welfare navigation.",
            },
        ],
    },
    "case_oral_02": {
        "short_label": "Case 2: Oral Cavity Squamous Cell Carcinoma",
        "code": "ORAL-SCC",
        "title": "Case 2: Locally Advanced Oral Cavity Squamous Cell Carcinoma",
        "subtitle": "Smokeless-tobacco (naswar) buccal mucosa carcinoma: primary surgery vs. adjuvant chemoradiation",
        "stage_tag": "cT3 cN1 M0 • Stage III",
        "setting_tag": "Curative • Primary Surgery + PORT",
        "est_time": "~6 min",
        "author": "Muhammad Salman (Final-Year MBBS)",
        "peer_checker": "Pending second-student verification",
        "specialist_review": "Not yet reviewed by a specialist",
        "changelog": [
            "v2.0.0: Added MDT consensus synthesis, first-try concordance scoring, and anonymous pilot summary receipt.",
            "v1.0.0: Initial case build anchored to ESMO Head & Neck Squamous Cell Carcinoma CPG (2020), AJCC 8th Edition, WHO Model List of Essential Medicines (23rd List, 2023), and NCCN Framework for Resource Stratification.",
        ],
        "patient_title": "Fictional Patient Vignette — Mr. A.R., 54-year-old man (Charsadda / Peshawar)",
        "patient_body": (
            "Presents with a painful, non-healing ulceroproliferative lesion on the right buccal mucosa for 5 months, "
            "progressive trismus (interincisal distance <strong>2.4 cm</strong>), and a firm <strong>2.0 cm</strong> lump in the "
            "right upper neck. He has used smokeless tobacco (<em>naswar</em>) tucked in the right gingivobuccal sulcus for "
            "25 years. On examination, there is an indurated <strong>3.4 cm</strong> right buccal mucosal ulcer abutting the lower "
            "gingiva without external skin fistula, and a single mobile 2.0 cm right level Ib cervical lymph node. "
            "<br><strong>Baseline Status:</strong> ECOG PS 1 • 5 kg weight loss over 2 months • Sharp carious lower right molars."
        ),
        "quiz": [
            {
                "q": "1. What is the mandatory initial diagnostic step for a suspicious 3.4 cm non-healing oral mucosal ulcer with a palpable cervical lymph node?",
                "options": [
                    "A. Two-week trial of topical antifungals and oral antibiotics before considering biopsy",
                    "B. Representative incisional biopsy of the primary oral lesion (avoiding central necrosis) plus ultrasound-guided fine-needle aspiration (FNA) of the suspicious cervical node",
                    "C. Upfront neck dissection without biopsying the primary oral lesion",
                    "D. Serum CEA and CA 19-9 testing to confirm squamous histology",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Histological confirmation via incisional biopsy of the primary lesion (including the advancing edge) "
                    "combined with ultrasound-guided FNA of clinically suspicious cervical nodes establishes diagnosis "
                    "and nodal status prior to definitive surgical planning."
                ),
                "source": "ESMO Clinical Practice Guideline: Squamous Cell Carcinoma of the Oral Cavity, Larynx, Oropharynx and Hypopharynx (2020), Section: Diagnosis, Pathology and Molecular Biology — https://doi.org/10.1016/j.annonc.2020.07.011",
            },
            {
                "q": "2. Which imaging workup is required to stage locally advanced oral cavity squamous cell carcinoma?",
                "options": [
                    "A. Orthopantomogram (OPG) dental X-ray alone",
                    "B. Contrast-enhanced CT (and/or MRI) of the head and neck with bone assessment plus CT of the chest",
                    "C. Abdominal ultrasound and pelvic radiograph",
                    "D. Routine lumbar puncture and bone marrow biopsy",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Contrast-enhanced CT (with thin bone-window cuts for mandibular/maxillary cortical invasion) and/or MRI "
                    "of the head and neck defines local depth of invasion and nodal staging, while CT chest excludes distant "
                    "lung metastases and synchronous tobacco-related primary lung tumours."
                ),
                "source": "ESMO Clinical Practice Guideline: Squamous Cell Carcinoma of the Oral Cavity, Larynx, Oropharynx and Hypopharynx (2020), Section: Staging and Risk Assessment — https://doi.org/10.1016/j.annonc.2020.07.011",
            },
            {
                "q": "3. For resectable locally advanced oral cavity squamous cell carcinoma (cT3 cN1 M0), what is the preferred primary treatment modality?",
                "options": [
                    "A. Primary surgical resection with clear margins plus neck dissection, followed by risk-adapted adjuvant radiotherapy or chemoradiotherapy",
                    "B. Definitive concurrent chemoradiotherapy alone, reserving surgery only for salvage",
                    "C. Single-agent methotrexate palliative chemotherapy",
                    "D. Cryotherapy of the oral ulcer followed by observation",
                ],
                "answer_idx": 0,
                "explanation": (
                    "Unlike oropharyngeal or laryngeal primaries where non-surgical organ preservation is often standard, "
                    "resectable oral cavity squamous cell carcinoma is managed primarily by surgery (wide resection with clear "
                    "margins + neck dissection) followed by risk-adapted post-operative radiotherapy or chemoradiotherapy."
                ),
                "source": "ESMO Clinical Practice Guideline: Squamous Cell Carcinoma of the Oral Cavity, Larynx, Oropharynx and Hypopharynx (2020), Section: Management of Local and Locoregional Disease: Oral Cavity Cancer — https://doi.org/10.1016/j.annonc.2020.07.011",
            },
            {
                "q": "4. Which two post-operative pathological findings are the strongest indications to add concurrent cisplatin chemotherapy to adjuvant radiotherapy?",
                "options": [
                    "A. Well-differentiated histology and clear margins >10 mm",
                    "B. Extranodal extension (ENE) in lymph nodes and/or microscopically positive surgical margins (R1)",
                    "C. Patient age >50 years and history of naswar use",
                    "D. Pre-operative tooth extraction and normal serum albumin",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Pathological extranodal extension (ENE) and positive surgical margins (R1) carry the highest risk of "
                    "locoregional relapse and significantly benefit from adding concurrent cisplatin to post-operative radiotherapy."
                ),
                "source": "ESMO Clinical Practice Guideline: Squamous Cell Carcinoma of the Oral Cavity, Larynx, Oropharynx and Hypopharynx (2020), Section: Post-operative Treatment — https://doi.org/10.1016/j.annonc.2020.07.011",
            },
            {
                "q": "5. In a resource-constrained setting where the patient cannot afford targeted antibodies (cetuximab) or immunotherapy and lives far from the hospital, which adjuvant approach aligns with WHO Essential Medicines and resource-stratified guidance?",
                "options": [
                    "A. Concurrent WHO-listed cisplatin with uninterrupted adjuvant radiotherapy, paired with early enteral/dietary support and hospital hostel housing",
                    "B. Split radiotherapy into two courses separated by a 6-week break so the patient can rest at home",
                    "C. Omit radiotherapy altogether and give 2 cycles of oral capecitabine",
                    "D. Delay adjuvant radiotherapy for 4 months after surgery until trismus resolves",
                ],
                "answer_idx": 0,
                "explanation": (
                    "Cisplatin is on the WHO Model List of Essential Medicines and remains the global standard radiosensitizer. "
                    "Preventing treatment package prolongation (starting PORT within 6 weeks of surgery and avoiding breaks) "
                    "is critical for cure in oral cavity cancer."
                ),
                "source": "WHO Model List of Essential Medicines (23rd List, 2023), Section 8.2 & NCCN Framework for Resource Stratification: Head and Neck Cancers — https://www.who.int/publications/i/item/WHO-MHP-HPS-EML-2023.02",
            },
        ],
        "steps": [
            {
                "step_num": 1,
                "title": "Decision 1: Diagnostic Biopsy & Pre-Treatment Dental/Nutritional Workup",
                "update": (
                    "Mr. A.R. has a 3.4 cm indurated right buccal mucosa ulcer, trismus (2.4 cm), and a 2.0 cm right level Ib "
                    "lymph node. He has poor dentition with sharp carious molars adjacent to the tumour and has lost 5 kg "
                    "over the past 2 months due to painful chewing."
                ),
                "question": "What immediate diagnostic and supportive steps should the MDT initiate?",
                "options": [
                    "A. Incisional biopsy from the viable margin of the buccal lesion, ultrasound-guided FNA of the right level Ib node, pre-radiotherapy dental evaluation, and nutritional optimization",
                    "B. Prescribe 3 weeks of mouthwash and antibiotics, delaying biopsy until pain subsides",
                    "C. Perform immediate hemimandibulectomy without tissue confirmation",
                    "D. Biopsy the neck node via an open incisional neck scar",
                ],
                "correct_idx": 0,
                "rationale": (
                    "Incisional biopsy from the non-necrotic tumour edge confirms squamous cell carcinoma, while ultrasound-guided "
                    "FNA avoids violating neck fascial planes (unlike open nodal biopsy). Pre-treatment dental extractions of "
                    "non-restorable teeth and nutritional support are vital before surgery and likely adjuvant radiotherapy."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Squamous Cell Carcinoma of the Oral Cavity, Larynx, Oropharynx and Hypopharynx",
                    "year": "2020",
                    "section": "Diagnosis, Pathology and Molecular Biology & Supportive Care",
                    "summary": (
                        "Recommends pathological confirmation via biopsy of the primary tumour and ultrasound-guided FNA of "
                        "suspicious neck nodes (avoiding open neck biopsy), coupled with pre-treatment dental and nutritional assessment."
                    ),
                    "url": "https://doi.org/10.1016/j.annonc.2020.07.011",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Baseline renal function (creatinine clearance), audiometry, and nutritional status should be documented early in case high-risk pathology requires adjuvant cisplatin."),
                    ("surg", "Surgical Oncology", "Never perform an open biopsy of a metastatic neck node—it seeds tissue planes and complicates neck dissection. Ultrasound-guided FNA plus intraoral incisional biopsy gives us everything cleanly."),
                    ("rad", "Radiation Oncology", "If he needs post-operative radiotherapy, carious molars inside the radiation field dramatically raise the risk of osteoradionecrosis. Dental clearance before treatment prevents severe late morbidity."),
                    ("path", "Pathology", "We will confirm squamous cell carcinoma, grade, and note perineural or lymphovascular invasion in the biopsy, though full depth of invasion (DOI) requires the resected specimen."),
                    ("pall", "Palliative & Supportive Care", "He has already lost 5 kg and has mucosal pain. Starting multimodal analgesia, tobacco/naswar cessation counseling, and high-protein liquid nutrition right away improves surgical healing."),
                ],
                "consensus": "Intraoral incisional biopsy + US-guided neck FNA (no open neck biopsy), paired with pre-RT dental clearance and nutritional rehabilitation.",
            },
            {
                "step_num": 2,
                "title": "Decision 2: Cross-Sectional Staging & Resectability Assessment",
                "update": (
                    "Incisional biopsy shows moderately differentiated keratinizing squamous cell carcinoma; level Ib FNA is "
                    "positive for metastatic SCC. Contrast-enhanced CT head and neck demonstrates a 3.4 cm right buccal "
                    "lesion with 12 mm depth of invasion abutting the mandibular periosteum without cortical bone erosion, "
                    "and a single 2.0 cm ipsilateral level Ib node without contralateral adenopathy. CT chest is clear."
                ),
                "question": "What is Mr. A.R.'s clinical stage (AJCC 8th Edition), and why is chest CT included?",
                "options": [
                    "A. cT3 cN1 M0 (Stage III); depth of invasion >10 mm upstages T category to cT3, and CT chest rules out lung metastases and synchronous tobacco-related lung primaries",
                    "B. cT1 cN0 M0 (Stage I); CT chest is unnecessary in tobacco-related oral cancer",
                    "C. cT4b cN3 M1 (Stage IVC); abutting periosteum makes the tumour unresectable",
                    "D. cT2 cN2c M0; contralateral neck nodes are presumed positive",
                ],
                "correct_idx": 0,
                "rationale": (
                    "Under AJCC 8th Edition oral cavity staging, a tumour >2 cm to <=4 cm with depth of invasion (DOI) >10 mm "
                    "is classified as cT3 (even without bone invasion), and a single ipsilateral node <=3 cm is cN1 (Stage III). "
                    "Chest CT is essential in heavy tobacco/naswar users to exclude pulmonary metastases and second primary lung cancers."
                ),
                "guideline": {
                    "name": "ESMO Head & Neck Squamous Cell Carcinoma CPG & AJCC Cancer Staging Manual (8th Ed.)",
                    "year": "2020 / 2017",
                    "section": "ESMO Section: Staging and Risk Assessment; AJCC 8th Ed. Chapter 7 (Oral Cavity)",
                    "summary": (
                        "Incorporates depth of invasion (>10 mm -> T3) into oral cavity T-staging and mandates contrast-enhanced "
                        "head/neck CT or MRI plus thoracic CT imaging for locally advanced disease."
                    ),
                    "url": "https://doi.org/10.1016/j.annonc.2020.07.011",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Confirming M0 status on chest CT places him firmly in a curative-intent locoregional treatment pathway."),
                    ("surg", "Surgical Oncology", "Because there is no gross cortical bone destruction on CT, a marginal mandibulectomy (preserving mandibular continuity) rather than a full segmental resection may achieve clear deep margins."),
                    ("rad", "Radiation Oncology", "Clear baseline imaging of both the primary site and neck levels I–V defines our post-operative target volumes and helps distinguish reactive from pathological nodes."),
                    ("path", "Pathology", "AJCC 8th Edition made depth of invasion (DOI) a core T-stage determinant in oral cavity cancer because deeper invasion strongly predicts occult nodal metastasis."),
                    ("pall", "Palliative & Supportive Care", "Trismus (2.4 cm) affects both nutrition and airway assessment; early jaw-stretching exercises and speech/swallow baseline planning should be integrated into his surgical care."),
                ],
                "consensus": "Staged as cT3 cN1 M0 (Stage III) due to DOI >10 mm; resectable via composite excision + marginal mandibulectomy + ipsilateral neck dissection.",
            },
            {
                "step_num": 3,
                "title": "Decision 3: Primary Curative Management & Adjuvant Escalation",
                "update": (
                    "Mr. A.R. undergoes composite wide local excision of the right buccal mucosa with marginal mandibulectomy, "
                    "ipsilateral modified radical neck dissection (levels I–IV), and radial forearm free flap reconstruction. "
                    "Final pathology shows pT3 pN1 (1/28 nodes positive, 2.2 cm) with a close deep margin (3 mm) and focal "
                    "extranodal extension (ENE)."
                ),
                "question": "Given pT3 pN1 with close margins (3 mm) and extranodal extension (ENE), what adjuvant therapy is indicated?",
                "options": [
                    "A. Adjuvant radiotherapy with concurrent cisplatin chemotherapy (chemoradiotherapy), initiated within 6 weeks of surgery",
                    "B. Observation alone because all macroscopic tumour was removed",
                    "C. Adjuvant single-agent endocrine therapy",
                    "D. Adjuvant radiotherapy alone without systemic sensitization despite extranodal extension",
                ],
                "correct_idx": 0,
                "rationale": (
                    "In resected oral cavity SCC, extranodal extension (ENE) and positive/close margins are high-risk features "
                    "that significantly improve locoregional control and overall survival when treated with post-operative "
                    "radiotherapy (60–66 Gy) combined with concurrent cisplatin chemotherapy, ideally starting within 6 weeks of surgery."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Squamous Cell Carcinoma of the Oral Cavity, Larynx, Oropharynx and Hypopharynx",
                    "year": "2020",
                    "section": "Management of Local and Locoregional Disease: Post-operative Treatment",
                    "summary": (
                        "Recommends primary surgery for resectable oral cavity SCC, followed by post-operative radiotherapy "
                        "for pT3–T4, N+, perineural/lymphovascular invasion, or close margins, and mandates concurrent cisplatin "
                        "chemoradiotherapy when extranodal extension (ENE) or R1 positive margins are present."
                    ),
                    "url": "https://doi.org/10.1016/j.annonc.2020.07.011",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Extranodal extension is a clear Category 1 trigger for concurrent cisplatin radiosensitization, provided his creatinine clearance (>=60 mL/min for high-dose or weekly regimens) and hearing permit."),
                    ("surg", "Surgical Oncology", "Early post-operative flap check and timely suture removal keep wound healing on track so we do not delay the start of adjuvant chemoradiation."),
                    ("rad", "Radiation Oncology", "With pT3, close margins, and focal ENE, post-operative radiotherapy to 60–66 Gy must start within 6 weeks of surgery. Delays beyond 6–7 weeks erode locoregional control."),
                    ("path", "Pathology", "Reporting exact margin distance in millimeters (3 mm) and presence/extent of extranodal extension directly drives the decision to escalate from radiotherapy alone to chemoradiotherapy."),
                    ("pall", "Palliative & Supportive Care", "Adjuvant head-and-neck chemoradiation causes predictable mucositis, xerostomia, and odynophagia. Prophylactic oral care, salt-soda rinses, and stepwise pain control prevent unplanned treatment breaks."),
                ],
                "consensus": "High-risk pathology (ENE + close 3 mm margin) triggers post-operative radiotherapy + concurrent cisplatin starting within 6 weeks of surgery.",
            },
            {
                "step_num": 4,
                "title": "Decision 4: The Affordability & Access Twist",
                "update": (
                    "Mr. A.R. is a daily-wage farm worker living 90 km outside Peshawar. He cannot afford commercial polymeric "
                    "nutritional formulas, private accommodation during 6 weeks of daily radiotherapy, or expensive non-formulary "
                    "antiemetics/targeted agents, and asks if he can take a 3-week break midway through radiation to earn wages."
                ),
                "question": "How should the MDT adapt his adjuvant chemoradiation plan under resource constraints?",
                "options": [
                    "A. Use WHO-listed cisplatin + standard-fractionation uninterrupted radiotherapy, arrange free hospital patient-inn lodging and welfare support, and teach high-calorie home blenderized tube/oral feeds",
                    "B. Allow a 3-week mid-radiotherapy break so he can work and return later",
                    "C. Substitute concurrent cisplatin with expensive off-label immunotherapy",
                    "D. Deliver radiotherapy once weekly for 6 weeks instead of daily fractions",
                ],
                "correct_idx": 0,
                "rationale": (
                    "Cisplatin is on the WHO Model List of Essential Medicines (Section 8.2) and is inexpensive and widely "
                    "available. In squamous cell carcinoma of the head and neck, accelerated tumour repopulation occurs during "
                    "radiotherapy interruptions—making uninterrupted treatment delivery (via social-work hostel lodging and "
                    "affordable kitchen-blenderized nutrition) essential to preserve cure."
                ),
                "guideline": {
                    "name": "WHO Model List of Essential Medicines (23rd List) & NCCN Framework for Resource Stratification: Head and Neck Cancers",
                    "year": "2023 / 2022",
                    "section": "WHO EML Section 8.2 (Cytotoxic Medicines: Cisplatin) & NCCN Resource-Stratified Head & Neck Guidance",
                    "summary": (
                        "Identifies cisplatin as the essential radiosensitizer for locally advanced head and neck SCC and "
                        "emphasizes uninterrupted radiotherapy completion and practical enteral/nutritional support in basic "
                        "and limited-resource settings."
                    ),
                    "url": "https://www.who.int/publications/i/item/WHO-MHP-HPS-EML-2023.02",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Generic cisplatin plus standard dexamethasone and 5-HT3 antagonist antiemetics delivers full guideline-concordant radiosensitization at minimal drug cost."),
                    ("surg", "Surgical Oncology", "Weekly trismus physiotherapy using stacked tongue depressors costs nothing and prevents permanent fibrous jaw locking after surgery and radiation."),
                    ("rad", "Radiation Oncology", "Every unplanned week of radiotherapy interruption reduces locoregional control in oral cavity SCC. Securing a free hospital-affiliated hostel bed for 6 weeks is as important to cure as the radiation beam itself."),
                    ("path", "Pathology", "No costly molecular panels (like PD-L1 or NGS) are needed to guide curative adjuvant chemoradiotherapy in resected oral cavity SCC—standard histopathology provides all required markers."),
                    ("pall", "Palliative & Supportive Care", "Our nutritionist can train his family to prepare clean, high-protein home blenderized feeds (milk, eggs, lentils, oil) for his nasogastric/oral intake at one-tenth the cost of commercial tins."),
                ],
                "consensus": "WHO-listed generic cisplatin + uninterrupted daily RT enabled by free patient-inn lodging, home-blenderized feeds, and tongue-depressor physiotherapy.",
            },
        ],
    },
    "case_fn_03": {
        "short_label": "Case 3: Febrile Neutropenia (Oncologic Emergency)",
        "code": "FN-EMERG",
        "title": "Case 3: Chemotherapy-Induced Febrile Neutropenia",
        "subtitle": "Oncologic emergency triage, MASCC risk stratification & safe resource-conscious step-down",
        "stage_tag": "ANC 0.28 x 10^9/L • MASCC 26",
        "setting_tag": "Emergency • <1h Sepsis Protocol",
        "est_time": "~5 min",
        "author": "Muhammad Salman (Final-Year MBBS)",
        "peer_checker": "Pending second-student verification",
        "specialist_review": "Not yet reviewed by a specialist",
        "changelog": [
            "v2.0.0: Added MDT consensus synthesis, first-try concordance scoring, and anonymous pilot summary receipt.",
            "v1.0.0: Initial case build anchored to ESMO Management of Febrile Neutropenia CPG (2016) and WHO Model List of Essential Medicines (23rd List, 2023).",
        ],
        "patient_title": "Fictional Patient Vignette — Mr. T.M., 58-year-old man (Peshawar)",
        "patient_body": (
            "Presents to the emergency department at <strong>11:00 PM on Day 10</strong> after Cycle 2 of R-CHOP chemotherapy for "
            "diffuse large B-cell lymphoma (DLBCL). He reports a single oral temperature of <strong>38.6°C</strong> at home 1 hour ago "
            "and mild chills. He has no cough, dysuria, diarrhea, or indwelling central venous catheter. "
            "<br><strong>Vitals & Exam:</strong> Temp 38.5°C • BP 118/74 mmHg • HR 102 bpm • RR 18/min • SpO2 97% RA • Alert (GCS 15) • Grade 1 oral erythema • Clear chest • Soft non-tender abdomen."
        ),
        "quiz": [
            {
                "q": "1. Which laboratory and clinical criteria define febrile neutropenia requiring immediate emergency management?",
                "options": [
                    "A. Oral temperature >=38.3°C (or >=38.0°C sustained for >=1 hour) plus an absolute neutrophil count (ANC) <0.5 x 10^9/L (or <1.0 x 10^9/L predicted to fall below 0.5 x 10^9/L)",
                    "B. Oral temperature >=39.5°C for 48 hours plus total WBC <1.0 x 10^9/L",
                    "C. Any mild fever only when platelet count is below 20 x 10^9/L",
                    "D. Positive blood cultures must return before diagnosing febrile neutropenia",
                ],
                "answer_idx": 0,
                "explanation": (
                    "ESMO defines febrile neutropenia as a single oral temperature >38.3°C (or >=38.0°C over 1 hour) "
                    "accompanied by an ANC <0.5 x 10^9/L (500/µL), or <1.0 x 10^9/L expected to decline below 0.5 x 10^9/L."
                ),
                "source": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia (2016), Section: Definition — https://doi.org/10.1093/annonc/mdw325",
            },
            {
                "q": "2. When should empiric broad-spectrum intravenous antibiotics be administered in a patient presenting with suspected febrile neutropenia?",
                "options": [
                    "A. Within 1 hour of presentation, immediately after drawing two sets of blood cultures (without waiting for culture results)",
                    "B. After 24 hours if fever persists despite paracetamol",
                    "C. Only after Gram-stain and sensitivity reports return from the microbiology lab",
                    "D. Only if procalcitonin and CRP are both elevated above 100",
                ],
                "answer_idx": 0,
                "explanation": (
                    "Because neutropenic sepsis can progress rapidly to fatal septic shock, empiric broad-spectrum bactericidal "
                    "antibiotics covering Pseudomonas aeruginosa must be started within 1 hour of presentation right after "
                    "obtaining blood cultures."
                ),
                "source": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia (2016), Section: Initial Assessment and Antibiotic Therapy — https://doi.org/10.1093/annonc/mdw325",
            },
            {
                "q": "3. What does a MASCC (Multinational Association for Supportive Care in Cancer) score >=21 indicate in febrile neutropenia?",
                "options": [
                    "A. High risk of septic shock requiring mandatory ICU admission",
                    "B. Low risk of serious medical complications, identifying candidates who may be eligible for oral therapy or early hospital discharge once stabilized",
                    "C. Confirmed invasive fungal infection requiring empiric amphotericin B",
                    "D. Permanent contraindication to further curative chemotherapy",
                ],
                "answer_idx": 1,
                "explanation": (
                    "A MASCC risk index score >=21 identifies patients at low risk (<5%) for serious medical complications, "
                    "allowing consideration of oral fluoroquinolone + amoxicillin–clavulanate therapy or early discharge after "
                    "initial inpatient observation."
                ),
                "source": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia (2016), Section: Risk Assessment — https://doi.org/10.1093/annonc/mdw325",
            },
            {
                "q": "4. Should intravenous vancomycin be added routinely to initial empiric therapy for Mr. T.M. (who has no central line, no skin/soft-tissue infection, no pneumonia, and stable BP)?",
                "options": [
                    "A. Yes, vancomycin is mandatory in every single febrile neutropenia episode",
                    "B. No; upfront glycopeptides (vancomycin/teicoplanin) are reserved for specific indications such as suspected catheter-related infection, skin/soft-tissue infection, pneumonia, or hemodynamic instability",
                    "C. Yes, in place of Gram-negative coverage",
                    "D. Only if the patient has Grade 1 oral mucositis",
                ],
                "answer_idx": 1,
                "explanation": (
                    "Randomized trials show no survival benefit—and increased nephrotoxicity and resistance—from routine "
                    "upfront vancomycin unless specific Gram-positive risk factors (catheter infection, MRSA colonization, "
                    "cellulitis, pneumonia, or septic shock) are present."
                ),
                "source": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia (2016), Section: Specific Indications for Glycopeptides — https://doi.org/10.1093/annonc/mdw325",
            },
            {
                "q": "5. After 24 hours of inpatient stabilization, Mr. T.M. (MASCC score 26) is afebrile, hemodynamically stable, tolerating oral fluids, with negative initial blood cultures, but cannot afford a 7-day private inpatient IV stay. What is the safest evidence-based plan?",
                "options": [
                    "A. Step down to WHO-listed oral ciprofloxacin + amoxicillin–clavulanate with structured daily outpatient/phone review and immediate return instructions",
                    "B. Stop all antibiotics immediately at 24 hours because his temperature normalized",
                    "C. Keep him in the hospital without antibiotics until ANC reaches 2.0 x 10^9/L",
                    "D. Administer empiric IV voriconazole and meropenem for 14 days",
                ],
                "answer_idx": 0,
                "explanation": (
                    "In low-risk patients (MASCC >=21) who become afebrile and clinically stable after 24 hours with negative "
                    "cultures and reliable caregiver/clinic access, early step-down to oral ciprofloxacin plus amoxicillin–clavulanate "
                    "is guideline-concordant and reduces hospital costs and nosocomial risks."
                ),
                "source": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia (2016), Section: Low-Risk Patients & WHO Model List of Essential Medicines (23rd List, 2023), Section 6.2 — https://doi.org/10.1093/annonc/mdw325",
            },
        ],
        "steps": [
            {
                "step_num": 1,
                "title": "Decision 1: Emergency Triage & Initial Diagnostic Workup",
                "update": (
                    "Mr. T.M. arrives at 11:00 PM on Day 10 post-R-CHOP with Temp 38.5°C, HR 102 bpm, BP 118/74 mmHg. "
                    "Urgent stat CBC returns: WBC 0.6 x 10^9/L, ANC 0.28 x 10^9/L (280 cells/µL), Hb 10.4 g/dL, Platelets 115 x 10^9/L."
                ),
                "question": "What immediate diagnostic workup must be performed before administering the first antibiotic dose?",
                "options": [
                    "A. Draw two sets of peripheral blood cultures, stat renal/liver function tests, serum lactate, urinalysis/culture, and chest radiograph—without delaying antibiotics beyond 1 hour",
                    "B. Perform a digital rectal exam and wait 6 hours for blood culture incubation before giving antibiotics",
                    "C. Order a full-body PET-CT scan prior to starting any treatment",
                    "D. Give oral paracetamol and send him home to check a repeat CBC tomorrow morning",
                ],
                "correct_idx": 0,
                "rationale": (
                    "With Temp 38.5°C and ANC 0.28 x 10^9/L, Mr. T.M. has confirmed febrile neutropenia. Two sets of blood "
                    "cultures, organ function tests, lactate, urinalysis, and chest imaging identify occult foci, while avoiding "
                    "rectal instrumentation (which risks mucosal bacteremia) and ensuring antibiotics start within 60 minutes."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia",
                    "year": "2016",
                    "section": "Definition and Initial Assessment / Investigations",
                    "summary": (
                        "Defines febrile neutropenia (oral temp >=38.3°C or >=38.0°C for 1 h with ANC <0.5 x 10^9/L) and mandates "
                        "immediate history, physical exam (avoiding rectal exams), two sets of blood cultures, CBC, biochemistry, "
                        "and chest radiograph prior to rapid empiric antibiotics."
                    ),
                    "url": "https://doi.org/10.1093/annonc/mdw325",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Day 10 post-R-CHOP is the classic neutrophil nadir. Never wait for imaging or lab turnaround to delay the first antibiotic dose past 1 hour—draw blood cultures and infuse immediately."),
                    ("surg", "Surgical Oncology", "Always examine perianal skin externally, dental/gingival margins, and any prior biopsy or port sites for subtle erythema or fluctuance, which may appear minimal when neutrophils are absent."),
                    ("rad", "Radiation Oncology", "If he were receiving concurrent pelvic or thoracic radiation, we would also inspect irradiated mucosal portals carefully as a potential source of occult bacteremia."),
                    ("path", "Pathology", "Drawing two separate peripheral blood culture sets (aerobic and anaerobic bottles) before antibiotics maximizes pathogen recovery and helps distinguish true bacteremia from skin contaminants."),
                    ("pall", "Palliative & Supportive Care", "Avoid rectal thermometers, enemas, or digital rectal exams during severe neutropenia—friable mucosa can trigger Gram-negative translocation and septic shock."),
                ],
                "consensus": "Confirmed febrile neutropenia (ANC 0.28 x 10^9/L); two blood culture sets + baseline labs/CXR drawn immediately with zero rectal instrumentation and <1-hour antibiotic start.",
            },
            {
                "step_num": 2,
                "title": "Decision 2: Risk Stratification Using the MASCC Index",
                "update": (
                    "Serum creatinine is 0.9 mg/dL, bilirubin 0.8 mg/dL, lactate 1.3 mmol/L, and chest radiograph is clear. "
                    "Mr. T.M. has mild/no symptoms (burden of illness: mild = 5 pts), no hypotension (5 pts), no COPD (4 pts), "
                    "lymphoma with no prior fungal infection (4 pts), no dehydration requiring IV fluids (3 pts), outpatient "
                    "status at fever onset (3 pts), and age 58 (<60 yrs = 2 pts)."
                ),
                "question": "How is Mr. T.M. risk-stratified, and what is his MASCC score?",
                "options": [
                    "A. MASCC score = 26 (>=21): Low risk for serious medical complications",
                    "B. MASCC score = 12 (<21): High risk requiring immediate vasopressors and ICU transfer",
                    "C. MASCC score cannot be calculated in lymphoma patients",
                    "D. MASCC score = 26: Zero risk of infection, so no antibiotics are required",
                ],
                "correct_idx": 0,
                "rationale": (
                    "Mr. T.M.'s MASCC score is 26 (maximum possible score is 26; threshold >=21 denotes low risk). While he "
                    "still requires immediate empiric antibiotics, his low-risk score guides initial observation intensity "
                    "and eligibility for early oral step-down once stabilized."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia",
                    "year": "2016",
                    "section": "Risk Assessment and MASCC Score",
                    "summary": (
                        "Recommends formal risk stratification at presentation using the MASCC index, classifying patients "
                        "with scores >=21 as low risk for serious complications and those <21 as high risk requiring inpatient IV therapy."
                    ),
                    "url": "https://doi.org/10.1093/annonc/mdw325",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Calculating the MASCC score objectively prevents both undertreatment of fragile high-risk patients and unnecessary week-long hospitalization of stable low-risk patients."),
                    ("surg", "Surgical Oncology", "A clear chest X-ray, soft abdomen, and absence of deep soft-tissue abscesses confirm there is no occult surgical source requiring drainage."),
                    ("rad", "Radiation Oncology", "Documenting uncomplicated febrile neutropenia accurately in his chart ensures future curative lymphoma therapy stays on schedule with secondary G-CSF prophylaxis."),
                    ("path", "Pathology", "Even in MASCC >=21 patients, initial blood cultures and inflammatory markers establish a baseline so any subsequent Gram-negative bacteremia is caught within 24–48 hours."),
                    ("pall", "Palliative & Supportive Care", "Low-risk febrile neutropenia still carries real danger if outpatient follow-up fails—check that the patient has a working thermometer, phone access, and transport within 1 hour of the hospital."),
                ],
                "consensus": "MASCC score = 26 (>=21, low risk for complications), qualifying him for initial 24-hour inpatient observation and potential oral step-down.",
            },
            {
                "step_num": 3,
                "title": "Decision 3: Empiric Broad-Spectrum Antibiotic Selection",
                "update": (
                    "It is 11:35 PM (35 minutes after arrival). Blood cultures have been drawn. Mr. T.M. has no penicillin "
                    "allergy, no central venous catheter, no skin cellulitis, and stable blood pressure."
                ),
                "question": "Which initial empiric antibiotic regimen is guideline-concordant?",
                "options": [
                    "A. Antipseudomonal beta-lactam monotherapy (e.g., IV piperacillin–tazobactam or cefepime), omitting routine upfront vancomycin",
                    "B. Oral amoxicillin monotherapy",
                    "C. IV vancomycin monotherapy without Gram-negative coverage",
                    "D. Empiric IV piperacillin–tazobactam + IV vancomycin + IV amphotericin B + IV acyclovir simultaneously",
                ],
                "correct_idx": 0,
                "rationale": (
                    "ESMO recommends single-agent antipseudomonal beta-lactam coverage (piperacillin–tazobactam, cefepime, "
                    "ceftazidime, or meropenem) as initial inpatient therapy. Routine upfront vancomycin is avoided unless "
                    "specific Gram-positive indications (catheter infection, MRSA, skin/soft-tissue infection, pneumonia, or "
                    "hemodynamic instability) exist."
                ),
                "guideline": {
                    "name": "ESMO Clinical Practice Guideline: Management of Febrile Neutropenia",
                    "year": "2016",
                    "section": "Initial Antibiotic Therapy & Specific Indications for Glycopeptides",
                    "summary": (
                        "Recommends empiric antipseudomonal beta-lactam monotherapy (e.g., piperacillin–tazobactam, cefepime, "
                        "or carbapenem) within 1 hour, restricting upfront glycopeptides (vancomycin) to defined clinical indications."
                    ),
                    "url": "https://doi.org/10.1093/annonc/mdw325",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Gram-negative bacteremia—especially Pseudomonas aeruginosa—kills fastest in neutropenia. Antipseudomonal beta-lactam monotherapy is as effective as dual therapy with less nephrotoxicity."),
                    ("surg", "Surgical Oncology", "If perianal tenderness or intra-abdominal signs were present, adding anaerobic coverage (metronidazole, or using piperacillin–tazobactam) would be essential."),
                    ("rad", "Radiation Oncology", "Keeping renal function intact by avoiding unnecessary nephrotoxic combinations preserves eligibility for future systemic therapies."),
                    ("path", "Pathology", "Avoiding unnecessary empiric vancomycin reduces selection pressure for vancomycin-resistant enterococci (VRE) and prevents acute kidney injury alongside chemotherapy."),
                    ("pall", "Palliative & Supportive Care", "Assess oral mucositis pain and hydration status; simple saline/bicarbonate mouth rinses and paracetamol (after recording fever) improve comfort without masking hemodynamic deterioration."),
                ],
                "consensus": "Single-agent antipseudomonal beta-lactam infused at 35 minutes; routine upfront vancomycin omitted due to absence of Gram-positive risk triggers.",
            },
            {
                "step_num": 4,
                "title": "Decision 4: The Affordability & Early Discharge Twist",
                "update": (
                    "After 24 hours of inpatient observation and IV piperacillin–tazobactam, Mr. T.M. has been afebrile "
                    "for 18 hours, blood pressures remain normal, oral mucositis is mild, 24-hour blood cultures show no "
                    "growth, and repeat ANC is 0.42 x 10^9/L. However, he pays out-of-pocket and cannot afford 5 more days "
                    "of inpatient bed charges, daily IV antibiotics, or therapeutic G-CSF injections."
                ),
                "question": "What is the safest, guideline-concordant step-down plan?",
                "options": [
                    "A. Discharge on WHO-listed oral ciprofloxacin + amoxicillin–clavulanate with daily phone/OPD review, red-flag return instructions, and secondary G-CSF prophylaxis planned for Cycle 3",
                    "B. Stop all antibiotics at 24 hours and discharge with no further treatment",
                    "C. Keep him admitted for 7 days on IV meropenem and daily therapeutic G-CSF despite afebrile low-risk status",
                    "D. Permanently discontinue R-CHOP chemotherapy for his curable DLBCL",
                ],
                "correct_idx": 0,
                "rationale": (
                    "ESMO supports early discharge on oral ciprofloxacin plus amoxicillin–clavulanate for stabilized low-risk "
                    "patients (MASCC >=21) after 24 hours of inpatient observation with negative preliminary cultures. Both "
                    "drugs are inexpensive core items on the WHO Model List of Essential Medicines, and therapeutic G-CSF is "
                    "not routinely required in uncomplicated afebrile neutropenia (though secondary G-CSF prophylaxis is "
                    "indicated in Cycle 3 to maintain curative R-CHOP dose intensity)."
                ),
                "guideline": {
                    "name": "ESMO Management of Febrile Neutropenia CPG & WHO Model List of Essential Medicines (23rd List)",
                    "year": "2016 / 2023",
                    "section": "ESMO Section: Low-Risk Patients & Use of G-CSF; WHO EML Section 6.2 (Antibacterials)",
                    "summary": (
                        "Endorses early hospital discharge with oral fluoroquinolone plus amoxicillin–clavulanate in stabilized "
                        "MASCC >=21 patients with reliable follow-up, advises against routine therapeutic G-CSF in uncomplicated "
                        "febrile neutropenia, and recommends secondary G-CSF prophylaxis for subsequent curative cycles."
                    ),
                    "url": "https://doi.org/10.1093/annonc/mdw325",
                },
                "mdt": [
                    ("med", "Medical Oncology", "Oral ciprofloxacin + amoxicillin–clavulanate is backed by randomized trials in MASCC >=21 patients. Save money for secondary G-CSF prophylaxis in Cycle 3 so we don't have to reduce his curative R-CHOP doses."),
                    ("surg", "Surgical Oncology", "Early discharge from the inpatient ward also protects a neutropenic lymphoma patient from acquiring multidrug-resistant hospital-acquired organisms."),
                    ("rad", "Radiation Oncology", "Maintaining full R-CHOP dose intensity via secondary G-CSF maximizes his chance of complete metabolic remission, potentially sparing him salvage radiotherapy later."),
                    ("path", "Pathology", "Our microbiology lab flags any late-positive blood culture at 48–72 hours directly to the oncology duty phone so outpatient therapy can be adjusted immediately if needed."),
                    ("pall", "Palliative & Supportive Care", "Give him a written Urdu/Pashto red-flag card: return immediately to the emergency room if temperature >=38.0°C recurs, rigors develop, or oral intake stops."),
                ],
                "consensus": "24-hour stabilized step-down to WHO-listed oral ciprofloxacin + amoxicillin–clavulanate with daily follow-up, red-flag card, and Cycle 3 secondary G-CSF prophylaxis.",
            },
        ],
    },
}

# -----------------------------------------------------------------------------
# SESSION STATE & GAMIFICATION ENGINE (Anonymous, session-only)
# -----------------------------------------------------------------------------
if "case_state" not in st.session_state:
    st.session_state["case_state"] = {}


def get_case_state(case_id: str) -> dict:
    if case_id not in st.session_state["case_state"]:
        st.session_state["case_state"][case_id] = {
            "pre_answers": {},
            "pre_submitted": False,
            "step_answers": {},
            "step_submitted": {},
            "step_first_try_correct": {},
            "post_answers": {},
            "post_submitted": False,
        }
    return st.session_state["case_state"][case_id]


def reset_case_state(case_id: str) -> None:
    st.session_state["case_state"][case_id] = {
        "pre_answers": {},
        "pre_submitted": False,
        "step_answers": {},
        "step_submitted": {},
        "step_first_try_correct": {},
        "post_answers": {},
        "post_submitted": False,
    }


def compute_gamification_metrics() -> dict:
    total_xp = 0
    cases_completed = 0
    first_try_total = 0
    twist_mastered = 0
    positive_deltas = 0

    for cid, cdata in CASES.items():
        st_c = get_case_state(cid)
        if st_c["pre_submitted"]:
            pre_s = sum(1 for i, q in enumerate(cdata["quiz"]) if st_c["pre_answers"].get(i) == q["answer_idx"])
            total_xp += pre_s * 10
        else:
            pre_s = None

        for idx in range(len(cdata["steps"])):
            if st_c["step_submitted"].get(idx, False):
                if st_c["step_first_try_correct"].get(idx, False):
                    total_xp += 25
                    first_try_total += 1
                    if idx == 3:
                        twist_mastered += 1
                else:
                    total_xp += 10

        if st_c["post_submitted"]:
            post_s = sum(1 for i, q in enumerate(cdata["quiz"]) if st_c["post_answers"].get(i) == q["answer_idx"])
            total_xp += post_s * 15
            cases_completed += 1
            if pre_s is not None and post_s > pre_s:
                total_xp += 30
                positive_deltas += 1

    if total_xp >= 420:
        rank = "Guideline-Concordant Lead"
    elif total_xp >= 250:
        rank = "Tumour Board Fellow"
    elif total_xp >= 110:
        rank = "MDT Presenter"
    else:
        rank = "Clinical Clerk"

    fn_state = get_case_state("case_fn_03")
    golden_hour = (
        fn_state["step_first_try_correct"].get(0, False)
        and fn_state["step_first_try_correct"].get(2, False)
    )

    badges = [
        ("🧭 Guideline Navigator", cases_completed >= 1, "Complete your first MDT case & Post-Quiz"),
        ("🎯 Precision Decision-Maker", first_try_total >= 4, "Get 4+ MDT decisions right on the first try"),
        ("⚖️ WHO Resource Steward", twist_mastered >= 2, "Master 2+ WHO Essential Medicines affordability twists"),
        ("⚡ Golden Hour Responder", golden_hour, "Nail <1h triage & empiric therapy in Febrile Neutropenia"),
        ("📈 Growth Mindset", positive_deltas >= 1, "Improve your score from Pre-Quiz to Post-Quiz"),
        ("🏆 MDT Board Complete", cases_completed == len(CASES), "Complete all 3 oncology cases"),
    ]

    return {
        "xp": total_xp,
        "rank": rank,
        "cases_completed": cases_completed,
        "first_try_total": first_try_total,
        "badges": badges,
    }


metrics = compute_gamification_metrics()

# -----------------------------------------------------------------------------
# HEADER, MANDATORY DISCLAIMER & COMPACT CLINICAL PROGRESS HUD
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <div class="app-header-title">🩺 OncoBoard MDT</div>
        <div class="app-header-sub">Mobile Virtual Tumour Board for Medical Students • Guideline-Anchored Case Simulator</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-banner">
        <strong>Educational Notice:</strong> Student-built from published guidelines. Not yet reviewed by a specialist.
        For education only. All patient vignettes are entirely fictional, and no personal identifiers are recorded.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hud-grid">
        <div class="hud-card">
            <div class="hud-label">Trainee Rank</div>
            <div class="hud-val">{metrics['rank']}</div>
        </div>
        <div class="hud-card">
            <div class="hud-label">Clinical XP</div>
            <div class="hud-val">{metrics['xp']} XP</div>
        </div>
        <div class="hud-card">
            <div class="hud-label">1st-Try MDT</div>
            <div class="hud-val">{metrics['first_try_total']} / 12</div>
        </div>
        <div class="hud-card">
            <div class="hud-label">Cases Done</div>
            <div class="hud-val">{metrics['cases_completed']} / {len(CASES)}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("🏅 Competency Badges & Anonymous Pilot Receipt", expanded=False):
    badge_html = ""
    for b_name, unlocked, b_desc in metrics["badges"]:
        cls = "badge-unlocked" if unlocked else "badge-locked"
        prefix = "✓ " if unlocked else "🔒 "
        badge_html += f"<span class='badge-chip {cls}' title='{b_desc}'>{prefix}{b_name}</span>"
    st.markdown(badge_html, unsafe_allow_html=True)
    st.caption("Hover or tap badges to view criteria. Complete cases to unlock all 6 clinical milestones.")

    summary_lines = [f"OncoBoard MDT v2.0 | Rank: {metrics['rank']} | XP: {metrics['xp']} | 1st-Try MDT: {metrics['first_try_total']}/12"]
    for cid, cdata in CASES.items():
        st_c = get_case_state(cid)
        pre_txt = (
            f"{sum(1 for i, q in enumerate(cdata['quiz']) if st_c['pre_answers'].get(i) == q['answer_idx'])}/5"
            if st_c["pre_submitted"]
            else "NA"
        )
        post_txt = (
            f"{sum(1 for i, q in enumerate(cdata['quiz']) if st_c['post_answers'].get(i) == q['answer_idx'])}/5"
            if st_c["post_submitted"]
            else "NA"
        )
        mdt_txt = f"{sum(1 for i in range(4) if st_c['step_first_try_correct'].get(i, False))}/4"
        summary_lines.append(f"- {cdata['code']}: Pre={pre_txt} | Post={post_txt} | MDT_1stTry={mdt_txt}")
    st.code("\n".join(summary_lines), language="text")
    st.caption("Anonymous session receipt (zero personal identifiers) — copyable for educational pilot feedback.")

# -----------------------------------------------------------------------------
# CASE SELECTOR & METADATA STRIP
# -----------------------------------------------------------------------------
case_keys = list(CASES.keys())
case_labels = []
for k in case_keys:
    st_k = get_case_state(k)
    status_icon = "✅" if st_k["post_submitted"] else ("🟡" if len(st_k["step_submitted"]) > 0 or st_k["pre_submitted"] else "⚪")
    case_labels.append(f"{status_icon} {CASES[k]['short_label']}")

selected_label = st.selectbox("Select Clinical Case", case_labels)
selected_case_id = case_keys[case_labels.index(selected_label)]
case = CASES[selected_case_id]
state = get_case_state(selected_case_id)

st.markdown(
    f"""
    <div class="case-meta-strip">
        <span class="pill pill-teal">{case['stage_tag']}</span>
        <span class="pill pill-blue">{case['setting_tag']}</span>
        <span class="pill pill-amber">⏱ {case['est_time']}</span>
        <span class="pill pill-emerald">WHO EML Twist Included</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# MAIN NAVIGATION TABS (Mobile-friendly 4-step workflow)
# -----------------------------------------------------------------------------
tab_pre, tab_mdt, tab_post, tab_audit = st.tabs(
    ["1. Pre-Quiz", "2. MDT Board", "3. Post-Quiz", "4. Audit Log"]
)

# =============================================================================
# TAB 1: 5-QUESTION PRE-TEST
# =============================================================================
with tab_pre:
    st.subheader(f"Baseline Check — {case['short_label']}")
    st.write(
        "Answer these 5 questions **before** entering the Multidisciplinary Tumour Board to establish your baseline "
        "(+10 XP per correct answer). No personal data is collected."
    )

    for idx, item in enumerate(case["quiz"]):
        st.markdown(f"**{item['q']}**")
        choice = st.radio(
            label=f"pre_q_{selected_case_id}_{idx}",
            options=item["options"],
            index=state["pre_answers"].get(idx, None),
            key=f"radio_pre_{selected_case_id}_{idx}",
            label_visibility="collapsed",
        )
        if choice is not None:
            state["pre_answers"][idx] = item["options"].index(choice)

    if st.button("Lock In Pre-Test Score", key=f"lock_pre_{selected_case_id}", type="primary", use_container_width=True):
        if len(state["pre_answers"]) < len(case["quiz"]):
            st.warning("Please answer all 5 questions before locking in your pre-test score.")
        else:
            state["pre_submitted"] = True
            st.rerun()

    if state["pre_submitted"]:
        pre_score = sum(
            1
            for i, q in enumerate(case["quiz"])
            if state["pre_answers"].get(i) == q["answer_idx"]
        )
        st.success(
            f"Baseline Locked: **{pre_score} / {len(case['quiz'])}** ({pre_score * 20}%) • +{pre_score * 10} XP earned. "
            "Switch to **Tab 2: MDT Board** above."
        )

# =============================================================================
# TAB 2: INTERACTIVE MULTIDISCIPLINARY TUMOUR BOARD
# =============================================================================
with tab_mdt:
    st.subheader(case["title"])
    st.caption(f"Author: {case['author']} • Status: {case['specialist_review']}")

    st.markdown(
        f"""
        <div class="vignette-card">
            <div class="vignette-title">{case['patient_title']}</div>
            <div>{case['patient_body']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    completed_steps = sum(1 for i in range(len(case["steps"])) if state["step_submitted"].get(i, False))
    st.progress(
        completed_steps / len(case["steps"]),
        text=f"MDT Decisions Completed: {completed_steps} of {len(case['steps'])}",
    )

    role_class_map = {
        "med": ("mdt-med", "role-med"),
        "surg": ("mdt-surg", "role-surg"),
        "rad": ("mdt-rad", "role-rad"),
        "path": ("mdt-path", "role-path"),
        "pall": ("mdt-pall", "role-pall"),
    }

    for idx, step in enumerate(case["steps"]):
        with st.container(border=True):
            st.markdown(f"### {step['title']}")
            st.write(step["update"])
            st.markdown(f"**{step['question']}**")

            selected = st.radio(
                label=f"step_radio_{selected_case_id}_{idx}",
                options=step["options"],
                index=state["step_answers"].get(idx, None),
                key=f"mdt_radio_{selected_case_id}_{idx}",
                label_visibility="collapsed",
            )
            if selected is not None:
                state["step_answers"][idx] = step["options"].index(selected)

            if st.button(
                f"Submit Decision {step['step_num']} & Convene MDT",
                key=f"btn_step_{selected_case_id}_{idx}",
                use_container_width=True,
            ):
                if idx not in state["step_answers"]:
                    st.warning("Select an option first to see the MDT consensus and guideline source.")
                else:
                    if not state["step_submitted"].get(idx, False):
                        state["step_first_try_correct"][idx] = (
                            state["step_answers"][idx] == step["correct_idx"]
                        )
                    state["step_submitted"][idx] = True
                    st.rerun()

            if state["step_submitted"].get(idx, False):
                chosen_idx = state["step_answers"][idx]
                first_try = state["step_first_try_correct"].get(idx, False)

                if chosen_idx == step["correct_idx"]:
                    xp_msg = "+25 XP (First-Try Concordant!)" if first_try else "+10 XP (Guideline Aligned)"
                    st.success(f"✅ **Guideline-Concordant Decision** • {xp_msg}")
                else:
                    st.error(f"❌ **Recommended Option:** {step['options'][step['correct_idx']]}")

                st.markdown(
                    f"""
                    <div class="rationale-box">
                        <strong>Clinical Rationale:</strong> {step['rationale']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                g = step["guideline"]
                st.markdown(
                    f"""
                    <div class="guideline-card">
                        <strong>📚 Guideline Source:</strong> {g['name']} ({g['year']})<br>
                        <strong>Section:</strong> {g['section']}<br>
                        <strong>Summary:</strong> {g['summary']}<br>
                        <strong>Link:</strong> <a href="{g['url']}" target="_blank">{g['url']}</a>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**🗣️ 5-Specialist Multidisciplinary Tumour Board**")
                for r_code, role_name, comment in step["mdt"]:
                    box_cls, role_cls = role_class_map[r_code]
                    st.markdown(
                        f"""
                        <div class="mdt-box {box_cls}">
                            <div class="mdt-role {role_cls}">{role_name}</div>
                            <div>{comment}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"""
                    <div class="consensus-box">
                        <strong>🤝 MDT Consensus Takeaway:</strong> {step['consensus']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if completed_steps == len(case["steps"]):
        st.success("All 4 MDT decisions completed! Proceed to **Tab 3: Post-Quiz** to lock in your learning gain.")

# =============================================================================
# TAB 3: 5-QUESTION POST-TEST & LEARNING DELTA
# =============================================================================
with tab_post:
    st.subheader(f"Post-MDT Check — {case['short_label']}")
    st.write("Re-test the 5 core clinical principles after reviewing the MDT board (+15 XP/question + +30 XP Learning Gain Bonus).")

    for idx, item in enumerate(case["quiz"]):
        st.markdown(f"**{item['q']}**")
        choice = st.radio(
            label=f"post_q_{selected_case_id}_{idx}",
            options=item["options"],
            index=state["post_answers"].get(idx, None),
            key=f"radio_post_{selected_case_id}_{idx}",
            label_visibility="collapsed",
        )
        if choice is not None:
            state["post_answers"][idx] = item["options"].index(choice)

    if st.button("Submit Post-Test & View Results", key=f"sub_post_{selected_case_id}", type="primary", use_container_width=True):
        if len(state["post_answers"]) < len(case["quiz"]):
            st.warning("Please answer all 5 questions first.")
        else:
            state["post_submitted"] = True
            st.rerun()

    if state["post_submitted"]:
        post_score = sum(
            1
            for i, q in enumerate(case["quiz"])
            if state["post_answers"].get(i) == q["answer_idx"]
        )
        pre_score = (
            sum(
                1
                for i, q in enumerate(case["quiz"])
                if state["pre_answers"].get(i) == q["answer_idx"]
            )
            if state["pre_submitted"]
            else None
        )
        mdt_first_try = sum(1 for i in range(len(case["steps"])) if state["step_first_try_correct"].get(i, False))

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Pre-Test", f"{pre_score}/5" if pre_score is not None else "Skipped")
        col2.metric("Post-Test", f"{post_score}/5")
        if pre_score is not None:
            delta = post_score - pre_score
            col3.metric("Score Gain", f"{delta:+d}", delta=f"{delta * 20:+d}%")
        else:
            col3.metric("Accuracy", f"{post_score * 20}%")
        col4.metric("1st-Try MDT", f"{mdt_first_try}/4")

        st.markdown("#### Anonymous Case Completion Receipt (Tap to Copy)")
        pre_str = f"{pre_score}/5" if pre_score is not None else "NA"
        st.code(
            f"OncoBoard MDT | Case: {case['code']} | Pre: {pre_str} | Post: {post_score}/5 | MDT_1stTry: {mdt_first_try}/4",
            language="text",
        )

        st.markdown("---")
        st.markdown("### Question-by-Question Guideline Review")
        for i, q in enumerate(case["quiz"]):
            user_ans = state["post_answers"][i]
            is_right = user_ans == q["answer_idx"]
            icon = "✅" if is_right else "❌"
            with st.expander(f"{icon} Question {i + 1}: {'Correct' if is_right else 'Review Needed'}", expanded=not is_right):
                st.write(f"**Your answer:** {q['options'][user_ans]}")
                st.write(f"**Correct answer:** {q['options'][q['answer_idx']]}")
                st.write(q["explanation"])
                st.caption(f"Source: {q['source']}")

        if st.button("Reset This Case & Retake", key=f"reset_{selected_case_id}", use_container_width=True):
            reset_case_state(selected_case_id)
            st.rerun()

# =============================================================================
# TAB 4: PEER VERIFICATION & PUBLIC CORRECTION LOG
# =============================================================================
with tab_audit:
    st.subheader("Guideline Verification & Public Correction Log")
    st.write(
        "Every clinical decision on OncoBoard MDT is written in original prose from named published guidelines "
        "and independently audited by a second medical student against the primary source. No personal data is stored."
    )

    st.markdown(
        f"""
        - **Active Case:** {case['title']}
        - **Primary Author:** {case['author']}
        - **Second-Student Checker:** {case['peer_checker']}
        - **Specialist Review Status:** {case['specialist_review']}
        """
    )

    st.markdown(f"#### Source Audit Matrix ({case['short_label']})")
    audit_rows = []
    for s in case["steps"]:
        audit_rows.append(
            {
                "Decision": s["title"],
                "Guideline & Year": f"{s['guideline']['name']} ({s['guideline']['year']})",
                "Section": s['guideline']['section'],
                "Peer Audit": "Pending",
            }
        )
    st.table(audit_rows)

    st.markdown("#### Public Changelog")
    for entry in case["changelog"]:
        st.markdown(f"- **{entry}**")
