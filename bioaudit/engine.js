/* BioAudit audit engine — heuristic screen of oncology trial reports.
   Runs entirely in the browser (or Node for tests). No data leaves the device. */
(function (root) {
  'use strict';

  /* ---------- statistics helpers ---------- */
  function normCdf(z) {
    var t = 1 / (1 + 0.2316419 * Math.abs(z));
    var d = 0.3989423 * Math.exp(-z * z / 2);
    var p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return z > 0 ? 1 - p : p;
  }
  function pFromHR(hr, l, u) {
    var se = (Math.log(u) - Math.log(l)) / (2 * 1.959964);
    var z = Math.log(hr) / se;
    return { se: se, z: z, p: 2 * (1 - normCdf(Math.abs(z))) };
  }
  function fmtP(p) { return p < 0.001 ? '<0.001' : p.toFixed(3); }

  /* ---------- regex building blocks ---------- */
  var NUM = '(\\d*\\.\\d+|\\d+)';
  var gap = function (n) { return '(?:(?!\\.\\s)[\\s\\S]){0,' + n + '}?'; };
  var HR_WORD = '(?:hazard ratio|\\bHR\\b(?![+\\-]|\\s*(?:positive|negative)))';

  var ENDPOINTS = [
    { k: 'OS', name: 'Overall survival', re: /overall survival|\bOS\b/i, surrogate: false },
    { k: 'PFS', name: 'Progression-free survival', re: /progression[- ]free survival|\bPFS\b/i, surrogate: true },
    { k: 'DFS', name: 'Disease/event/recurrence-free survival', re: /disease[- ]free survival|event[- ]free survival|recurrence[- ]free survival|invasive disease[- ]free|\b(?:DFS|EFS|RFS|iDFS)\b/i, surrogate: true },
    { k: 'ORR', name: 'Objective response rate', re: /objective response|overall response rate|\bORR\b/i, surrogate: true },
    { k: 'pCR', name: 'Pathologic complete response', re: /pathologic(?:al)? complete response|\bpCR\b/i, surrogate: true },
    { k: 'DoR', name: 'Duration of response', re: /duration of response|\bDoR\b/i, surrogate: true },
    { k: 'MRD', name: 'MRD / molecular response', re: /minimal residual disease|\bMRD\b|major molecular response/i, surrogate: true },
    { k: 'QoL', name: 'Quality of life / PRO', re: /quality of life|\bQoL\b|patient[- ]reported/i, surrogate: false }
  ];

  var SPIN_POS = /trend(?:s|ing)? (?:toward|towards|to)\b|approach(?:ed|ing) (?:statistical )?significance|marginally significant|numerically (?:higher|longer|improved|better|superior)|nominally significant|encouraging (?:activity|efficacy|results|signal)|promising (?:activity|efficacy|results|signal)|clinically meaningful|clinically relevant benefit|favou?rable trend/gi;
  var NONSIG_TXT = /not statistically significant|did not (?:meet|reach|achieve)|no (?:statistically )?significant (?:difference|improvement|benefit)|failed to (?:reach|meet|demonstrate)|was not significant/i;

  function parseP(str) {
    var out = [];
    var re = /\bP\s*(?:value)?\s*(<=|>=|[=<>≤≥])\s*(0?\.\d+|1\.0+|0)(?![\d])/gi;
    var m;
    while ((m = re.exec(str))) {
      var op = m[1] === '≤' ? '<=' : m[1] === '≥' ? '>=' : m[1];
      out.push({ op: op, v: parseFloat(m[2]), raw: m[0] });
    }
    return out;
  }
  function pSignificant(p) {
    if (p.op === '<' || p.op === '<=' || p.op === '=') return p.v < 0.05 || (p.op === '<=' && p.v <= 0.05 && p.v < 0.05);
    return false; // '>' or '>=' => not significant
  }

  /* ---------- main analysis ---------- */
  function analyze(raw) {
    var t = String(raw || '').replace(/\s+/g, ' ').trim();
    var flags = [], strengths = [], facts = {}, info = [];
    var has = function (re) { return re.test(t); };
    var flag = function (id, sev, title, detail) { flags.push({ id: id, sev: sev, title: title, detail: detail }); };
    var good = function (title) { strengths.push(title); };

    if (t.length < 80) {
      return { ok: false, message: 'Paste a fuller abstract or results section (at least a few sentences) to audit.' };
    }

    /* design facts */
    var phaseM = t.match(/phase\s*(III|II|I|3|2|1)(?:\s*\/\s*(III|II|3|2))?\b/i);
    facts.phase = phaseM ? phaseM[0].replace(/\s+/g, ' ') : null;
    var randomized = has(/randomi[sz]ed|randomi[sz]ation/i);
    var singleArm = has(/single[- ]arm|uncontrolled|open-label,? single/i) && !randomized;
    var doubleBlind = has(/double[- ]blind|placebo[- ]controlled|triple[- ]blind/i);
    var openLabel = has(/open[- ]label/i);
    var bicr = has(/blinded independent central review|\bBICR\b|independent review committee|\bIRC\b|independent radiolog/i);
    var itt = has(/intention[- ]to[- ]treat|\bITT\b|modified ITT|\bmITT\b/i);
    var registry = t.match(/\b(NCT\d{8}|ISRCTN\d{8}|EudraCT[\s:]*\d{4}-\d{6}-\d{2}|ChiCTR[\w-]+|CTRI\/[\d\/]+)/i);
    var interim = has(/interim analys/i);
    var earlyStop = has(/stopped early|early (?:stopping|termination)|terminated early|stopped for (?:efficacy|benefit)|crossed the (?:prespecified )?(?:efficacy )?boundar/i);
    var crossover = has(/cross(?:ed)?[- ]?over|switched to (?:the )?(?:experimental|study) (?:drug|treatment)/i);
    var postHoc = has(/post[- ]?hoc|exploratory (?:analysis|subgroup)|unplanned|retrospective(?:ly)? (?:analysis|analy[sz]ed)/i);
    var subgroup = has(/subgroup/i);
    var multiplicityCtl = has(/multiplicity|bonferroni|hierarchical(?:ly)? test|alpha[- ](?:spending|allocation)|gatekeep|hochberg|holm/i);
    var nonInf = has(/non-?inferior/i);
    var margin = has(/non-?inferiority margin|margin of|margin was|prespecified margin/i);
    var safety = has(/adverse event|toxicit|safety|grade\s*[≥>]?\s*[3-5]\b|serious adverse|discontinu/i);
    var qol = has(/quality of life|\bQoL\b|patient[- ]reported|\bPRO\b|EORTC|FACT-/i);
    var prespecified = has(/pre-?specified|prospectively (?:defined|registered)/i);
    var immatureOS = has(/immature|not (?:yet )?(?:mature|reached)|follow-up (?:is )?ongoing|data cut-?off/i);
    facts.randomized = randomized; facts.blinding = doubleBlind ? 'Double-blind/placebo' : openLabel ? 'Open-label' : 'Not stated';
    facts.registry = registry ? registry[1] : null;

    /* sample size */
    var nCand = [], m, reN = /\b[nN]\s*=\s*(\d[\d,]*)/g, reP = /(\d[\d,]*)\s+(?:patients|participants|subjects|women|men|adults|individuals|children)\b/gi;
    while ((m = reN.exec(t))) nCand.push(parseInt(m[1].replace(/,/g, ''), 10));
    while ((m = reP.exec(t))) nCand.push(parseInt(m[1].replace(/,/g, ''), 10));
    nCand = nCand.filter(function (x) { return x >= 5 && x < 1000000; });
    var N = nCand.length ? Math.max.apply(null, nCand) : null;
    facts.n = N;

    /* primary endpoint */
    var pIdx = t.search(/primary\s+(?:end\s?points?|outcomes?|objectives?)/i);
    var seg = pIdx >= 0 ? t.slice(pIdx, pIdx + 240) : '';
    var primary = ENDPOINTS.filter(function (e) { return e.re.test(seg); });
    facts.primary = primary.map(function (e) { return e.k; });
    var osAnywhere = ENDPOINTS[0].re.test(t);

    /* hazard ratios */
    var hrRe = new RegExp(HR_WORD + '[^0-9]{0,40}?' + NUM + '\\s*[;,(\\[]?\\s*(?:95\\s*%\\s*(?:CI|confidence interval)\\s*[,:;]?\\s*)?[(\\[]?\\s*' + NUM + '\\s*(?:to|-|–|—|,)\\s*' + NUM, 'gi');
    var hrs = [], hm;
    while ((hm = hrRe.exec(t)) && hrs.length < 6) {
      var hr = parseFloat(hm[1]), lo = parseFloat(hm[2]), hi = parseFloat(hm[3]);
      if (!(hr > 0 && lo > 0 && hi > 0 && lo <= hi && hi < 50)) continue;
      var after = t.slice(hm.index, hm.index + hm[0].length + 90);
      var pv = parseP(after)[0] || null;
      var calc = pFromHR(hr, lo, hi);
      hrs.push({ text: hm[0], hr: hr, lo: lo, hi: hi, p: pv, calcP: calc.p, ciSig: hi < 1 || lo > 1 });
    }
    facts.hrs = hrs;
    var hrMention = new RegExp(HR_WORD, 'i').test(t);

    /* medians */
    var medRe = new RegExp('median\\b' + gap(110) + NUM + '\\s*months?' + gap(60) + '(?:vs\\.?|versus|compared with|compared to)\\s*' + NUM + '\\s*months?', 'i');
    var mm = t.match(medRe);
    var medians = mm ? { a: parseFloat(mm[1]), b: parseFloat(mm[2]), text: mm[0] } : null;
    facts.medians = medians;
    var absoluteMeasures = !!medians || has(/absolute (?:difference|benefit|risk)|percentage points?|\d+\s*%\s*(?:vs\.?|versus|compared with)\s*\d+\s*%|\d+-?(?:year|month) (?:survival|PFS|OS|rate)|landmark|restricted mean/i);

    /* p-values & significance */
    var allP = parseP(t);
    facts.pCount = allP.length;
    var hrNonSig = hrs.some(function (h) { return !h.ciSig; });
    var nonsig = hrNonSig || NONSIG_TXT.test(t) || allP.some(function (p) { return (p.op === '=' && p.v >= 0.05) || p.op === '>' || p.op === '>='; });
    var spinHits = (t.match(SPIN_POS) || []).map(function (s) { return s.toLowerCase(); });
    spinHits = spinHits.filter(function (s, i) { return spinHits.indexOf(s) === i; });

    /* ===== checks ===== */

    /* 1 registration */
    if (!registry) flag('registry', 'low', 'No trial registration ID found', 'Without an NCT/ISRCTN/EudraCT number you cannot check whether the primary endpoint and analysis were prespecified or switched. Look up the registry record.');
    else good('Registration ID cited (' + registry[1] + ')');

    /* 2 design */
    if (singleArm) {
      flag('singlearm', 'medium', 'Single-arm design', 'No randomized comparator. Response rates and survival can only be interpreted against an external or historical control, which is prone to selection bias and stage migration.');
    } else if (!randomized) {
      flag('norandom', 'medium', 'Randomization not stated', 'Any comparison between groups may be confounded. Check how groups were formed.');
    } else {
      good('Randomized design');
    }
    if (doubleBlind) good('Blinded / placebo-controlled');

    /* 3 subjective endpoint without blinding */
    var subjectiveTop = primary.some(function (e) { return e.k === 'PFS' || e.k === 'ORR' || e.k === 'DFS' || e.k === 'DoR'; });
    if (subjectiveTop && !doubleBlind && !bicr) {
      flag('bicr', 'medium', 'Assessor-dependent primary endpoint with no blinding or central review mentioned', 'Progression and response are assessed on imaging with some judgement. Open-label trials can show inflated effects when assessment is investigator-led. Check for blinded independent central review (BICR) or a sensitivity analysis.');
    } else if (bicr) good('Blinded independent central review mentioned');

    /* 4 primary endpoint */
    if (!primary.length) {
      flag('noprimary', 'medium', 'Primary endpoint not clearly identified', 'The text does not state a recognisable primary endpoint. Outcome switching is a known problem; compare with the registry record.');
    } else {
      var surrogateOnly = primary.every(function (e) { return e.surrogate; });
      if (surrogateOnly) {
        if (!osAnywhere) flag('surrogate', 'medium', 'Surrogate primary endpoint with no overall survival data', 'Primary endpoint (' + primary.map(function (e) { return e.k; }).join(', ') + ') is a surrogate. How well surrogates predict survival varies by tumour type and drug class. No OS result or plan is mentioned.');
        else if (immatureOS) flag('os_immature', 'low', 'Overall survival data described as immature or ongoing', 'A surrogate benefit is reported while OS is still maturing. Watch for later OS results that do not confirm the early signal.');
        else flag('surrogate_note', 'low', 'Surrogate primary endpoint', 'Primary endpoint (' + primary.map(function (e) { return e.k; }).join(', ') + ') is a surrogate. Check whether OS or quality of life supports it.');
      } else good('Patient-relevant primary endpoint (' + primary.map(function (e) { return e.k; }).join(', ') + ')');
    }

    /* 5 numbers: HR consistency */
    hrs.slice(0, 4).forEach(function (h, i) {
      var label = 'HR ' + h.hr + ' (' + h.lo + '–' + h.hi + ')';
      if (h.hr < h.lo || h.hr > h.hi) {
        flag('hr_outside_' + i, 'high', label + ': point estimate lies outside its own confidence interval', 'This is arithmetically impossible for a standard CI. Likely a typo, a mislabeled value, or a reporting error.');
        return;
      }
      var mid = (Math.log(h.lo) + Math.log(h.hi)) / 2, width = Math.log(h.hi) - Math.log(h.lo);
      if (Math.abs(Math.log(h.hr) - mid) > Math.max(0.04, 0.15 * width)) {
        flag('hr_centre_' + i, 'medium', label + ': estimate is off-centre in its interval', 'Ratio CIs are symmetric on the log scale. A large offset can indicate a transcription error or a non-standard interval.');
      }
      if (h.p) {
        var pSig = pSignificant(h.p);
        if (pSig !== h.ciSig) {
          flag('hr_p_conflict_' + i, 'high', label + ': CI and p-value disagree about significance', 'CI ' + (h.ciSig ? 'excludes' : 'includes') + ' 1 but the reported ' + h.p.raw.replace(/\s+/g, '') + ' is ' + (pSig ? 'below' : 'above') + ' 0.05. Back-calculated p from the CI is about ' + fmtP(h.calcP) + '.');
        } else if (h.p.op === '=' && h.calcP >= 0.001) {
          var ratio = Math.max(h.calcP, h.p.v) / Math.min(h.calcP, h.p.v);
          if (ratio > 5) flag('hr_p_mismatch_' + i, 'medium', label + ': reported p differs from CI-implied p', 'Reported ' + h.p.raw.replace(/\s+/g, '') + '; the CI implies about ' + fmtP(h.calcP) + '. Stratified log-rank tests can differ from Wald estimates, but a large gap is worth checking.');
        }
      }
    });
    if (hrs.length && !strengths.some(function (s) { return /internally consistent/.test(s); }) && !flags.some(function (f) { return /^hr_/.test(f.id); })) {
      good('Hazard ratio, CI and p-value are internally consistent');
    }
    if (hrMention && !hrs.length) flag('hr_noci', 'medium', 'Hazard ratio reported without a readable confidence interval', 'A point estimate alone hides uncertainty. Look for the 95% CI in the full text.');

    /* 6 relative vs absolute */
    if (hrs.length && !absoluteMeasures) {
      flag('relative_only', 'medium', 'Relative effect only — no absolute measure found', 'Hazard ratios do not show how many months or what percentage of patients benefit. Look for median differences, landmark survival rates, or absolute risk differences.');
    } else if (absoluteMeasures) good('Absolute measures reported alongside relative effect');
    if (medians) {
      var gain = +(medians.a - medians.b).toFixed(1);
      info.push('Median difference: ' + (gain >= 0 ? '+' : '') + gain + ' months (' + medians.a + ' vs ' + medians.b + '). Medians do not describe the tail of the curve, so check the Kaplan–Meier plot.');
    }

    /* 7 spin */
    if (nonsig && spinHits.length) {
      flag('spin', 'high', 'Positive language around a non-significant result', 'The text contains a non-significant primary signal (CI includes 1 or p ≥ 0.05) alongside promotional phrasing: "' + spinHits.join('", "') + '". Conclusions should follow the prespecified primary result.');
    } else if (spinHits.length) {
      flag('tone', 'low', 'Promotional phrasing', 'Phrases such as "' + spinHits.join('", "') + '" are interpretive. Check that they are backed by prespecified results.');
    }

    /* 8 sample size */
    if (N === null) flag('n_missing', 'low', 'Sample size not detected', 'Could not find a patient count in the text.');
    else if (N < 100 && randomized) flag('n_small', 'medium', 'Small randomized trial (n ≈ ' + N + ')', 'Small samples give wide intervals and unstable effect estimates; early positive findings frequently shrink on replication.');
    else if (N < 60 && !randomized) flag('n_small', 'low', 'Small sample (n ≈ ' + N + ')', 'Estimates will be imprecise.');

    /* 9 analysis population */
    if (randomized && !itt) flag('itt', 'low', 'Intention-to-treat analysis not mentioned', 'Per-protocol or "evaluable patient" analyses can bias results after randomization. Confirm the primary analysis population.');
    else if (itt) good('Intention-to-treat population');

    /* 10 multiplicity / subgroup / post hoc */
    if (allP.length > 4 && !multiplicityCtl) flag('multiplicity', 'low', 'Many p-values with no multiplicity control mentioned', allP.length + ' p-values found. Without a hierarchical or alpha-spending plan, some "significant" results may be chance findings.');
    else if (multiplicityCtl) good('Multiplicity control described');
    if (postHoc) flag('posthoc', 'medium', 'Post hoc or exploratory analysis present', 'Analyses not prespecified are hypothesis-generating. They should not carry the headline conclusion.');
    else if (subgroup && /(?:benefit|improv|favou?r|significant)/i.test(t) && !prespecified) flag('subgroup', 'low', 'Subgroup findings without prespecification stated', 'Subgroup differences are easy to over-read. Look for interaction tests and whether subgroups were prespecified.');
    if (prespecified) good('Prespecified analysis stated');

    /* 11 early stopping / interim */
    if (earlyStop) flag('early_stop', 'medium', 'Trial stopped early or crossed an interim boundary', 'Stopping early for benefit tends to overestimate the true effect, particularly with few events.');
    else if (interim) flag('interim', 'low', 'Interim analysis reported', 'Check how many events had occurred and whether the alpha spent was adjusted.');

    /* 12 crossover */
    if (crossover) flag('crossover', 'low', 'Crossover or subsequent-therapy switching mentioned', 'Crossover can dilute an overall survival difference and complicate interpretation. Check for adjusted analyses and post-progression therapy balance.');

    /* 13 non-inferiority */
    if (nonInf && !margin) flag('ni_margin', 'medium', 'Non-inferiority claim without a stated margin', 'A non-inferiority result is only meaningful relative to a prespecified, clinically justified margin.');

    /* 14 safety and QoL */
    if (!safety) flag('safety', 'medium', 'No safety or toxicity data in the text', 'Oncology benefit must be weighed against treatment toxicity. Look for grade ≥3 adverse events, discontinuations and treatment-related deaths by arm.');
    else good('Safety reported');
    if (!qol) flag('qol', 'low', 'No quality-of-life or patient-reported outcomes mentioned', 'Small survival gains can be offset by toxicity burden. Check whether PROs were collected and reported.');
    else good('Quality of life / PROs mentioned');

    /* ===== score ===== */
    var pen = { high: 15, medium: 8, low: 3 };
    var score = 100;
    flags.forEach(function (f) { score -= pen[f.sev]; });
    score = Math.max(0, Math.min(100, score));
    var grade = score >= 85 ? { k: 'strong', label: 'Strong reporting' } : score >= 70 ? { k: 'sound', label: 'Generally sound' } : score >= 50 ? { k: 'caution', label: 'Read with caution' } : { k: 'concern', label: 'Substantial concerns' };
    var order = { high: 0, medium: 1, low: 2 };
    flags.sort(function (a, b) { return order[a.sev] - order[b.sev]; });

    return { ok: true, score: score, grade: grade, flags: flags, strengths: strengths, facts: facts, info: info, spin: spinHits, length: t.length };
  }

  /* ---------- prediction-model audit ---------- */
  function analyzeModel(raw) {
    var t = String(raw || '').replace(/\s+/g, ' ').trim();
    if (t.length < 80) return { ok: false, message: 'Paste a fuller abstract or methods/results section (at least a few sentences) to audit.' };
    var flags = [], strengths = [], info = [];
    var has = function (re) { return re.test(t); };
    var flag = function (id, sev, title, detail) { flags.push({ id: id, sev: sev, title: title, detail: detail }); };
    var good = function (title) { strengths.push(title); };

    var external = has(/external|independent (?:cohort|dataset|validation|test)|validation cohort|held-?out (?:cohort|site|dataset)|out-of-distribution|multi-?cohort/i);
    var internal = has(/cross-?validation|random(?:ly)? split|train(?:ing)?[\/-]test|hold-?out|bootstrap/i);
    var dropRep = has(/degrad|declin|drop(?:ped)?\b|decreas|poorer|worse|generali[sz]ation gap|performance loss/i);
    var explain = has(/causal|invarian|spurious|mechanis|pathway|attenuat|covariate shift|dataset shift|distribution shift|domain shift|batch effect|transportab|structural/i);
    var shift = has(/shift|batch|platform|harmoni[sz]|case[- ]mix|population differences|differences between cohorts|heterogene/i);
    var calib = has(/calibrat|brier/i);
    var uncertainty = has(/95\s*%\s*(?:CI|confidence)|confidence interval|credible interval|bootstrap(?:ped)? (?:CI|interval)|standard (?:deviation|error)|±/i);
    var events = has(/\bevents?\b|events per variable|\bEPV\b|sample[- ]size (?:calculation|justification)|\bRiley\b/i);
    var featSel = has(/feature selection|selected (?:features|genes)|differentially expressed|top[- ]\d+ genes|variable selection/i);
    var leakSafe = has(/nested|within (?:each )?(?:cross-?validation|fold)|training (?:set|data|cohort) only|without (?:access to|using) the (?:test|external)/i);
    var guideline = has(/\bTRIPOD|\bPROBAST|\bCLAIM\b|\bDOME\b/i);
    var avail = has(/github|zenodo|code (?:is |are )?(?:publicly )?available|data (?:are |is )?(?:publicly )?available|open[- ]source|cBioPortal|publicly available|supplement/i);
    var utility = has(/decision[- ]curve|net benefit|clinical utility|risk stratif|Kaplan|high[- ]risk (?:and|vs|versus) low[- ]risk|hazard ratio between/i);
    var baseline = has(/\bCox\b|clinical (?:variables|covariates|model|stage|features)|baseline model|standard (?:model|staging)|\bTNM\b|benchmark/i);
    var overclaim = has(/\brobust\b|generali[sz]able|clinically (?:ready|useful|actionable)|state-of-the-art|outperform|safer? deployment|accurate(?:ly)?/i);

    /* metrics near metric names */
    var metrics = [], mRe = /(C-?index|concordance(?: index)?|c-statistic|time-dependent AUC|AUROC|AUC)/gi, mm;
    while ((mm = mRe.exec(t)) && metrics.length < 6) {
      var start = mm.index + mm[0].length;
      var win = t.slice(start, start + 120).split(/\.\s/)[0];
      var dm = /(?:^|[^\d])(0?\.\d+|1\.0+)(?!\d)/.exec(win);
      if (!dm) continue;
      var v = parseFloat(dm[1]);
      if (v < 0.5 || v > 1) continue;
      var rest = win.slice(dm.index + dm[0].length);
      var ci = /^\s*[(\[]\s*(?:95\s*%\s*(?:CI|confidence interval)\s*[,:;]?\s*)?(0?\.\d+)\s*(?:to|-|–|—|,)\s*(0?\.\d+)/i.exec(rest);
      var key = mm[1].toLowerCase() + v;
      if (metrics.some(function (x) { return x.key === key; })) continue;
      var rg = !ci && /^\s*(?:-|–|—|to)\s*(0?\.\d+)/i.exec(rest);
      metrics.push({ key: key, name: mm[1], v: v, lo: ci ? parseFloat(ci[1]) : (rg ? v : null), hi: ci ? parseFloat(ci[2]) : (rg ? parseFloat(rg[1]) : null), range: !!rg });
    }
    var dropM = /(?:declin\w*|drop\w*|decreas\w*|reduc\w*|degrad\w*)\s+(?:of|by|in)?\s*(?:(?:the )?C-?index\s*)?(?:of|by)?\s*(0?\.\d+)/i.exec(t);

    /* cohorts & n */
    var coh = (t.match(/\b(TCGA(?:-[A-Z]+)?|CPTAC(?:-[A-Z]+)?|METABRIC|ICGC|GSE\d+|UK Biobank|SEER|NCDB|PLCO|I-SPY\d?|cBioPortal)\b/gi) || []).map(function (s) { return s.toUpperCase(); });
    coh = coh.filter(function (s, i) { return coh.indexOf(s) === i; });
    var nC = [], m, reN = /\b[nN]\s*=\s*(\d[\d,]*)/g, reP = /(\d[\d,]*)\s+(?:patients|participants|subjects|samples|women|men|cases)\b/gi;
    while ((m = reN.exec(t))) nC.push(parseInt(m[1].replace(/,/g, ''), 10));
    while ((m = reP.exec(t))) nC.push(parseInt(m[1].replace(/,/g, ''), 10));
    nC = nC.filter(function (x) { return x >= 5 && x < 10000000; });

    /* ===== checks ===== */
    if (!external) {
      flag('noexternal', 'high', 'No external validation mentioned', (internal ? 'Only internal validation (cross-validation, splits or bootstrap) is described. ' : 'No validation strategy is described. ') + 'Internal estimates are optimistic for omics models; performance often drops in a cohort from another site, platform or population.');
    } else good('External or independent validation described');

    if (external && dropRep && !explain) {
      flag('nowhy', 'medium', 'Performance drop reported without a diagnosis of why', 'A lower external score alone cannot separate lost signal from dataset shift, case-mix differences or noise. Look for analysis of what changed between cohorts (feature effects, distributions, calibration).');
    } else if (external && explain) good('Attempts to explain why performance changes between cohorts');
    if (external && !shift && !explain) flag('noshift', 'medium', 'No discussion of differences between development and external cohorts', 'Platform, era, treatment, stage mix and sequencing/assay differences all affect transportability. The text does not address them.');

    if (!calib) flag('calib', 'medium', 'Calibration not reported', 'Discrimination (C-index/AUC) can stay high while predicted risks are wrong. Look for calibration plots, slope/intercept or Brier score, especially in the external cohort.');
    else good('Calibration or Brier score mentioned');

    if (!metrics.length) flag('nometric', 'medium', 'No discrimination figure found near a metric name', 'Could not locate a C-index/AUC value in the text.');
    else if (!uncertainty) flag('nociunc', 'medium', 'No uncertainty intervals around performance metrics', 'Point estimates without confidence intervals make it impossible to tell a real drop from noise, especially in small external cohorts.');
    else good('Uncertainty around performance reported');

    if (!baseline) flag('nobase', 'medium', 'No comparison with a simple baseline found', 'Complex models should be compared with a standard Cox model on clinical variables (e.g. stage, age). Gains over nothing are not gains over practice.');
    else good('Baseline or benchmark comparison mentioned');

    if (!events) flag('events', 'low', 'No event counts or sample-size justification', 'For survival models the number of events, not patients, limits reliability. High-dimensional inputs with few events overfit.');
    if (featSel && !leakSafe) flag('leak', 'medium', 'Feature selection described without leakage safeguards', 'If genes or features were chosen using all samples before validation, results are inflated. Check that selection happened inside training folds only.');

    if (overclaim && !external) flag('overclaim', 'medium', 'Strong claims without external evidence', 'Words like "robust", "generalizable" or "accurate" need support from independent cohorts.');
    if (!utility) flag('utility', 'low', 'No clinical-utility analysis found', 'Risk stratification curves or decision-curve analysis show whether the model would change decisions, not just rank patients.');

    if (guideline) good('Reporting guideline referenced (TRIPOD/PROBAST)');
    else flag('guideline', 'low', 'No reporting guideline referenced', 'TRIPOD+AI and PROBAST+AI define what a prediction-model paper should report and how to assess bias.');
    if (avail) good('Data or code availability indicated'); else flag('avail', 'low', 'No data or code availability statement', 'Without code or a data source, external readers cannot reproduce the validation.');

    if (dropM) info.push('Reported performance drop: ' + dropM[1] + ' in C-index. Ask whether this reflects lost signal, shifted case-mix, or measurement differences. The Number check tab can help separate effect-size attenuation from structural change.');
    if (coh.length === 1 && !external) info.push('Only one data source mentioned (' + coh[0] + '). Single-cohort results say little about transportability.');

    var pen = { high: 15, medium: 8, low: 3 };
    var score = 100;
    flags.forEach(function (f) { score -= pen[f.sev]; });
    score = Math.max(0, Math.min(100, score));
    var grade = score >= 85 ? { k: 'strong', label: 'Strong reporting' } : score >= 70 ? { k: 'sound', label: 'Generally sound' } : score >= 50 ? { k: 'caution', label: 'Read with caution' } : { k: 'concern', label: 'Substantial concerns' };
    var order = { high: 0, medium: 1, low: 2 };
    flags.sort(function (a, b) { return order[a.sev] - order[b.sev]; });

    var factList = [
      ['Validation', external ? 'External cohort' : internal ? 'Internal only' : 'Not described'],
      ['Data sources', coh.length ? coh.join(', ') : 'Not found'],
      ['Largest n found', nC.length ? Math.max.apply(null, nC) : 'Not found'],
      ['Metrics found', metrics.length],
      ['Calibration', calib ? 'Mentioned' : 'Not found'],
      ['Guideline', guideline ? 'Referenced' : 'None found'],
      ['Flags', flags.length + (flags.filter(function (x) { return x.sev === 'high'; }).length ? ' (' + flags.filter(function (x) { return x.sev === 'high'; }).length + ' high)' : '')]
    ];
    return { ok: true, kind: 'model', score: score, grade: grade, flags: flags, strengths: strengths, info: info, metrics: metrics, factList: factList };
  }

  /* attenuation vs structure diagnosis (illustrative, thresholds adjustable) */
  function transport(cDev, cExt, bDev, bExt, nshd, tAtt, tStr) {
    if (!(cDev > 0 && cExt > 0)) return { error: 'Enter the C-index in both cohorts.' };
    var out = { drop: cDev - cExt, relDrop: (cDev - cExt) / cDev, att: null, nshd: isNaN(nshd) ? null : nshd };
    if (!isNaN(bDev) && !isNaN(bExt) && bDev !== 0) out.att = (bDev - bExt) / Math.abs(bDev);
    var degraded = out.drop > 0.02;
    var attHigh = out.att !== null && out.att >= tAtt;
    var strHigh = out.nshd !== null && out.nshd > tStr;
    if (!degraded) out.verdict = 'No material loss of discrimination (drop of 0.02 or less).';
    else if (strHigh) out.verdict = 'Structural change: the relationships between variables differ in the external cohort, beyond the structure threshold.';
    else if (attHigh) out.verdict = 'Effect-size attenuation: the pathway structure is preserved but the key effect is weaker in the external cohort.';
    else if (out.att === null && out.nshd === null) out.verdict = 'Performance dropped. Add a key coefficient from each cohort and a structural distance to diagnose why.';
    else out.verdict = 'Performance dropped, but neither attenuation nor structural distance crosses its threshold. Consider sampling noise (check CIs), calibration shift or case-mix differences.';
    return out;
  }

  /* ---------- calculators ---------- */
  function hrCheck(hr, lo, hi, reportedP) {
    if (!(hr > 0 && lo > 0 && hi > 0) || lo >= hi) return { error: 'Enter positive values with lower < upper.' };
    var c = pFromHR(hr, lo, hi);
    var inside = hr >= lo && hr <= hi;
    var mid = Math.exp((Math.log(lo) + Math.log(hi)) / 2);
    var out = { p: c.p, z: c.z, inside: inside, geoMid: mid, ciSig: hi < 1 || lo > 1 };
    if (reportedP != null && !isNaN(reportedP)) {
      out.reportedP = reportedP;
      out.agree = (reportedP < 0.05) === out.ciSig;
    }
    return out;
  }
  function rates(eA, nA, eB, nB) {
    if (!(nA > 0 && nB > 0) || eA < 0 || eB < 0 || eA > nA || eB > nB) return { error: 'Check that events ≤ patients and totals > 0.' };
    var rA = eA / nA, rB = eB / nB, arr = rA - rB;
    return { rA: rA, rB: rB, arr: arr, rr: rB === 0 ? null : rA / rB, rrr: rB === 0 ? null : (rA - rB) / rB, nnt: arr === 0 ? null : 1 / Math.abs(arr) };
  }

  var api = { analyze: analyze, analyzeModel: analyzeModel, transport: transport, hrCheck: hrCheck, rates: rates, pFromHR: pFromHR, fmtP: fmtP };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BioAuditEngine = api;
})(typeof window !== 'undefined' ? window : globalThis);
