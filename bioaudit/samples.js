/* Fictional, illustrative abstracts for demonstrating BioAudit. Not real trials. */
(function (root) {
  var SAMPLES = [
    {
      id: 'strong',
      label: 'Well-reported phase 3',
      text: 'Background: This randomized, double-blind, placebo-controlled phase 3 trial (NCT01234567) enrolled 612 patients with previously treated metastatic disease. Methods: Patients were randomly assigned 1:1 to drug X or placebo. The primary endpoint was overall survival in the intention-to-treat population, prespecified with a hierarchical testing procedure to control multiplicity. Results: Median overall survival was 14.8 months with drug X versus 11.2 months with placebo (hazard ratio for death, 0.72; 95% CI, 0.61 to 0.85; P<0.001). Absolute 2-year survival was 31% vs 19%. Grade 3 or higher adverse events occurred in 46% vs 38%, and discontinuation due to adverse events was 9% vs 5%. Patient-reported quality of life, measured with EORTC QLQ-C30, was maintained in both arms. Conclusion: Drug X improved overall survival with a manageable safety profile.'
    },
    {
      id: 'spin',
      label: 'Non-significant result with spin',
      text: 'We conducted an open-label phase 3 study in 240 patients with advanced disease. Patients were randomized to drug Y or standard chemotherapy. The primary endpoint was progression-free survival assessed by the investigator. Median progression-free survival was 6.1 months vs 5.2 months (hazard ratio 0.84; 95% CI 0.66 to 1.07; P=0.15). Although the difference did not reach statistical significance, there was a clear trend toward improved outcomes and drug Y showed encouraging activity with a clinically meaningful benefit. Subgroup analyses suggested larger effects in patients younger than 65 years. Overall survival data are immature. We conclude that drug Y is a promising option for this population.'
    },
    {
      id: 'inconsistent',
      label: 'Numbers that do not add up',
      text: 'This randomized phase 3 trial (NCT07654321) randomly assigned 410 patients to the experimental regimen or control. The primary endpoint was disease-free survival. The experimental regimen significantly reduced the risk of recurrence (hazard ratio 0.70; 95% CI 0.55 to 0.92; P=0.12). A second analysis in the per-protocol population gave a hazard ratio of 1.45 (95% CI 0.80 to 1.20). The trial was stopped early at the first interim analysis after crossing the efficacy boundary. Grade 3 adverse events were reported in 41% of patients in the experimental arm.'
    },
    {
      id: 'singlearm',
      label: 'Small single-arm phase 2',
      text: 'In this single-arm, open-label phase 2 study, 38 patients with relapsed disease received drug Z. The primary endpoint was objective response rate. The objective response rate was 47% (18 of 38 patients). Post hoc exploratory analysis in biomarker-positive patients showed a response rate of 72%, and the results are promising. Responses were assessed by the investigators.'
    }
  ];
  var MODEL = [
    {
      id: 'bioaudit',
      label: 'BioAudit published abstract',
      text: 'Background: Machine learning models for predicting cancer survival often show degraded performance in external cohorts, but standard validation reports only that performance dropped, not why, leaving clinicians unable to distinguish genuine loss of causal generalizability from noise or dataset shift. BioAudit addresses this gap: a Dataset Intelligence module audits causal structure and architecture suitability pre-training, and a Model Reliability Benchmark diagnoses whether a model\'s causal relationships, not just aggregate performance, are preserved in external cohorts. Methods: Gene expression, mutation, and survival data were obtained from cBioPortal. Causal structure was learned via the DirectLiNGAM algorithm; generalizability was evaluated using a Causal Structure Transferability Suite, an Invariance Score, a Spurious Correlation Score (SCS), and a dataset-adjusted concordance index (C-index). Results: In pre-training evaluation on TCGA Kidney Renal Clear Cell Carcinoma (TCGA-KIRC; n=508), BioAudit recovered validated causal pathways (VHL to HIF1A and VHL to MTOR; bootstrap stability >=0.70) without mutation data. On an independent external cohort (CPTAC Renal Cell Carcinoma, CPTAC-RCC; n=288), BioAudit diagnosed real degradation (C-index decline of 0.19) and attributed it to a 34% coefficient reduction along VHL-HIF1A (Effect Size Attenuation Score = 0.12, SCS shift 0.27 to 0.46) rather than structural topology failure (normalized Structural Hamming Distance = 0.18). Post-training, the dataset-adjusted C-index preserved model ranking across 8 architectures versus true external performance (e.g., NetVAE: predicted range 0.71-0.84, true 0.76). Conclusions: By pairing pre- and post-training causal auditing, BioAudit distinguishes genuine generalizability loss from spurious performance drops and identifies the mechanism behind cross-cohort degradation, supporting safer deployment decisions for survival models.'
    },
    {
      id: 'overfit',
      label: 'Internal-only deep model (fictional)',
      text: 'We developed a deep neural network using 20,000 gene expression features from 420 patients with breast cancer to predict overall survival. The top 500 genes were selected by differential expression across all samples, and performance was assessed by five-fold cross-validation. The model achieved a C-index of 0.91, outperforming existing signatures, and is a robust and accurate tool for clinical prognosis.'
    },
    {
      id: 'goodmodel',
      label: 'Well-validated model (fictional)',
      text: 'Following TRIPOD+AI, we developed a Cox-based gene signature model in 1,204 patients (312 events) with lung adenocarcinoma, with feature selection performed within nested cross-validation to avoid leakage. The model was compared against a Cox model using stage and age. In an external validation cohort (n=486, 141 events) from a different sequencing platform, the C-index was 0.68 (95% CI 0.63 to 0.73) versus 0.72 (95% CI 0.69 to 0.75) in development, a decline attributed to batch effects and a higher proportion of stage I tumors. Calibration slope was 0.88 and the Brier score was reported at 3 and 5 years. Decision-curve analysis showed net benefit over the clinical model at risk thresholds of 10-30%. Code and data are available on GitHub and cBioPortal.'
    }
  ];
  SAMPLES.model = MODEL;
  if (typeof module !== 'undefined' && module.exports) module.exports = SAMPLES; else { root.BIOAUDIT_SAMPLES = SAMPLES; root.BIOAUDIT_MODEL_SAMPLES = MODEL; }
})(typeof window !== 'undefined' ? window : globalThis);
