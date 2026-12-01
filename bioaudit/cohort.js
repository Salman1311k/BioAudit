/* BioAudit cohort audit — in-browser external-validation diagnostics for survival models.
   Fits a ridge Cox model on a development cohort, tests it on an external cohort, and
   decomposes the performance drop. Runs in the browser or Node. No data leaves the device. */
(function (root) {
  'use strict';

  var tick = function () { return new Promise(function (r) { setTimeout(r, 0); }); };

  /* ---------- random ---------- */
  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function randn(r) { var u = 0; while (u === 0) u = r(); var v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function shuffle(a, r) { for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)); var t = a[i]; a[i] = a[j]; a[j] = t; } return a; }

  /* ---------- CSV ---------- */
  function parseCSV(text) {
    text = String(text || '').replace(/^﻿/, '');
    text = text.split(/\r?\n/).filter(function (l) { return l.charAt(0) !== '#'; }).join('\n');
    var nl = text.indexOf('\n');
    var first = nl >= 0 ? text.slice(0, nl) : text;
    var delim = ',', best = 0;
    [',', '\t', ';'].forEach(function (d) { var c = first.split(d).length; if (c > best) { best = c; delim = d; } });
    var rows = [], i;
    if (text.indexOf('"') < 0) {
      var lines = text.split('\n');
      for (i = 0; i < lines.length; i++) { var ln = lines[i].replace(/\r$/, ''); if (ln.trim() !== '') rows.push(ln.split(delim)); }
    } else {
      var field = '', row = [], inQ = false;
      for (var k = 0; k < text.length; k++) {
        var ch = text[k];
        if (inQ) { if (ch === '"') { if (text[k + 1] === '"') { field += '"'; k++; } else inQ = false; } else field += ch; }
        else if (ch === '"') inQ = true;
        else if (ch === delim) { row.push(field); field = ''; }
        else if (ch === '\n' || ch === '\r') { if (ch === '\r' && text[k + 1] === '\n') k++; row.push(field); field = ''; if (row.length > 1 || row[0] !== '') rows.push(row); row = []; }
        else field += ch;
      }
      if (field !== '' || row.length) { row.push(field); rows.push(row); }
    }
    if (!rows.length) return { header: [], rows: [] };
    var header = rows.shift().map(function (s) { return String(s).trim(); });
    return { header: header, rows: rows };
  }
  function toNum(s) {
    s = String(s == null ? '' : s).trim();
    if (s === '' || /^(na|nan|n\/a|null|none|\.)$/i.test(s)) return NaN;
    return Number(s);
  }
  function parseEvent(vals) {
    var out = new Float64Array(vals.length), seen = {};
    for (var i = 0; i < vals.length; i++) {
      var s = String(vals[i] == null ? '' : vals[i]).trim(), v = NaN, m;
      if (s === '') v = NaN;
      else if ((m = /^([01])\s*:/.exec(s))) v = +m[1];
      else if (/^(dead|deceased|died|event|recurr|progress|relapse|yes|true)/i.test(s)) v = 1;
      else if (/^(alive|living|censor|no\b|false|disease.?free|diseasefree)/i.test(s)) v = 0;
      else { v = Number(s); if (isNaN(v)) v = NaN; }
      out[i] = v; if (!isNaN(v)) seen[v] = 1;
    }
    var keys = Object.keys(seen).map(Number);
    if (!keys.length) return null;
    if (keys.every(function (k) { return k === 0 || k === 1; })) return out;
    if (keys.every(function (k) { return k === 1 || k === 2; })) { for (i = 0; i < out.length; i++) out[i] = isNaN(out[i]) ? NaN : out[i] - 1; return out; }
    return null;
  }
  function guessColumns(header) {
    var time = null, event = null, i;
    for (i = 0; i < header.length; i++) if (!time && /^(os[._ ]?(time|months|days|mos)|overall[._ ]?survival[._ ]?(months|days)|survival[._ ]?(time|months|days)|time|duration|futime|months|days)$/i.test(header[i])) time = header[i];
    for (i = 0; i < header.length; i++) if (!event && /^(os[._ ]?(status|event)|overall[._ ]?survival[._ ]?status|status|event|death|dead|vital[._ ]?status|fustat)$/i.test(header[i])) event = header[i];
    var id = null, score = null;
    for (i = 0; i < header.length; i++) if (!id && /^(patient[._ ]?id|sample[._ ]?id|case[._ ]?id|subject[._ ]?id|participant[._ ]?id|id|patient|sample|case|subject|barcode)$/i.test(header[i])) id = header[i];
    for (i = 0; i < header.length; i++) if (!score && /^(model[._ ]?)?(risk[._ ]?score|linear[._ ]?predictor|prognostic[._ ]?index|risk|lp|pi|prediction|predicted[._ ]?risk)$/i.test(header[i])) score = header[i];
    return { time: time, event: event, id: id, score: score };
  }

  /* ---------- dataset preparation ---------- */
  var MAXF = 5000;
  /* opts: idCol (patient identifier), scoreCol (a risk score from the user's own model), exclude (column names that are never features) */
  function prepare(table, timeCol, eventCol, opts) {
    opts = opts || {};
    var h = table.header, ti = h.indexOf(timeCol), ei = h.indexOf(eventCol);
    var ii = opts.idCol ? h.indexOf(opts.idCol) : -1, si = opts.scoreCol ? h.indexOf(opts.scoreCol) : -1;
    var skip = {}; (opts.exclude || []).forEach(function (nm) { skip[nm] = 1; });
    if (ti < 0) return { error: 'Time column "' + timeCol + '" not found.' };
    if (ei < 0) return { error: 'Event column "' + eventCol + '" not found.' };
    if (opts.scoreCol && si < 0) return { error: 'Risk-score column "' + opts.scoreCol + '" not found.' };
    var ev = parseEvent(table.rows.map(function (r) { return r[ei]; }));
    if (!ev) return { error: 'Could not interpret event column "' + eventCol + '". Use 0/1, 1/2, or text like 1:DECEASED / 0:LIVING.' };
    var keep = [], i, j, badScore = 0;
    for (i = 0; i < table.rows.length; i++) {
      var tv = toNum(table.rows[i][ti]);
      if (!(isFinite(tv) && tv > 0 && !isNaN(ev[i]))) continue;
      if (si >= 0 && !isFinite(toNum(table.rows[i][si]))) { badScore++; continue; }
      keep.push(i);
    }
    var n = keep.length;
    if (n < 30) return { error: 'Only ' + n + ' usable patients (need valid time > 0, an event' + (si >= 0 ? ' and a numeric risk score' : '') + '). Check the time and event columns.' };
    var time = new Float64Array(n), event = new Uint8Array(n), nEv = 0, ids = new Array(n), score = si >= 0 ? new Float64Array(n) : null;
    for (i = 0; i < n; i++) {
      time[i] = toNum(table.rows[keep[i]][ti]); event[i] = ev[keep[i]]; nEv += event[i];
      ids[i] = ii >= 0 ? String(table.rows[keep[i]][ii]).trim() : 'row' + (keep[i] + 1);
      if (score) score[i] = toNum(table.rows[keep[i]][si]);
    }
    var cands = [], dropped = 0, missing = 0;
    for (j = 0; j < h.length; j++) {
      if (j === ti || j === ei || j === ii || j === si || skip[h[j]]) continue;
      var arr = new Float64Array(n), ok = 0, vals = [];
      for (i = 0; i < n; i++) { var v = toNum(table.rows[keep[i]][j]); arr[i] = v; if (isFinite(v)) { ok++; vals.push(v); } else arr[i] = NaN; }
      if (ok < 0.9 * n) { dropped++; continue; }
      if (ok < n) {
        vals.sort(function (a, b) { return a - b; });
        var med = vals[Math.floor(vals.length / 2)];
        for (i = 0; i < n; i++) if (isNaN(arr[i])) { arr[i] = med; missing++; }
      }
      var mean = 0, vr = 0;
      for (i = 0; i < n; i++) mean += arr[i]; mean /= n;
      for (i = 0; i < n; i++) vr += (arr[i] - mean) * (arr[i] - mean); vr /= n;
      if (vr < 1e-12) { dropped++; continue; }
      cands.push({ name: h[j], col: arr, v: vr });
    }
    var capped = false;
    if (cands.length > MAXF) { cands.sort(function (a, b) { return b.v - a.v; }); cands = cands.slice(0, MAXF); capped = true; }
    return { n: n, time: time, event: event, events: nEv, ids: ids, score: score, scoreName: si >= 0 ? opts.scoreCol : null, names: cands.map(function (c) { return c.name; }), cols: cands.map(function (c) { return c.col; }), missing: missing, dropped: dropped, capped: capped, removedRows: table.rows.length - n, badScore: badScore };
  }

  /* ---------- numerics ---------- */
  function meanSd(x, idx) {
    var n = idx.length, m = 0, v = 0, i;
    for (i = 0; i < n; i++) m += x[idx[i]]; m /= n;
    for (i = 0; i < n; i++) { var d = x[idx[i]] - m; v += d * d; }
    v = Math.sqrt(v / Math.max(1, n - 1));
    return { m: m, sd: v < 1e-8 ? 1 : v };
  }
  function stdParams(cols, feats, idx) {
    var mean = [], sd = [];
    feats.forEach(function (f) { var s = meanSd(cols[f], idx); mean.push(s.m); sd.push(s.sd); });
    return { mean: mean, sd: sd };
  }
  function range(n) { var a = new Array(n); for (var i = 0; i < n; i++) a[i] = i; return a; }
  function quantile(sorted, q) { var pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos); return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo); }

  function solveSPD(A, b, p) {
    var L = new Float64Array(p * p), i, j, k, jitter = 0;
    for (var attempt = 0; attempt < 7; attempt++) {
      var ok = true; L.fill(0);
      for (i = 0; i < p && ok; i++) {
        for (j = 0; j <= i; j++) {
          var s = A[i * p + j] + (i === j ? jitter : 0);
          for (k = 0; k < j; k++) s -= L[i * p + k] * L[j * p + k];
          if (i === j) { if (s <= 1e-12) { ok = false; break; } L[i * p + i] = Math.sqrt(s); }
          else L[i * p + j] = s / L[j * p + j];
        }
      }
      if (ok) break;
      jitter = jitter ? jitter * 10 : 1e-6;
    }
    var y = new Float64Array(p), x = new Float64Array(p);
    for (i = 0; i < p; i++) { var s2 = b[i]; for (k = 0; k < i; k++) s2 -= L[i * p + k] * y[k]; y[i] = s2 / L[i * p + i]; }
    for (i = p - 1; i >= 0; i--) { var s3 = y[i]; for (k = i + 1; k < p; k++) s3 -= L[k * p + i] * x[k]; x[i] = s3 / L[i * p + i]; }
    return x;
  }

  function buildSorted(cols, feats, idx, mean, sd, time, event) {
    var n = idx.length, p = feats.length;
    var ord = idx.slice().sort(function (a, b) { return time[b] - time[a]; });
    var X = new Float64Array(n * p), t = new Float64Array(n), e = new Uint8Array(n);
    for (var i = 0; i < n; i++) {
      var r = ord[i]; t[i] = time[r]; e[i] = event[r];
      for (var k = 0; k < p; k++) X[i * p + k] = (cols[feats[k]][r] - mean[k]) / sd[k];
    }
    return { n: n, p: p, X: X, t: t, e: e };
  }

  /* ridge Cox, Breslow ties, Newton with step halving */
  function coxFit(M, lambda) {
    var n = M.n, p = M.p, X = M.X, T = M.t, E = M.e;
    var beta = new Float64Array(p), eta = new Float64Array(n);
    function evalAt(b, deriv) {
      var maxEta = -Infinity, i, k, l, s;
      for (i = 0; i < n; i++) { s = 0; for (k = 0; k < p; k++) s += X[i * p + k] * b[k]; eta[i] = s; if (s > maxEta) maxEta = s; }
      var S0 = 0, S1 = new Float64Array(p), S2 = deriv ? new Float64Array(p * p) : null, ll = 0;
      var g = new Float64Array(p), H = new Float64Array(p * p), sx = new Float64Array(p);
      i = 0;
      while (i < n) {
        var j = i, t = T[i], d = 0, se = 0;
        for (k = 0; k < p; k++) sx[k] = 0;
        while (j < n && T[j] === t) {
          var w = Math.exp(eta[j] - maxEta); S0 += w;
          for (k = 0; k < p; k++) {
            var xk = X[j * p + k]; S1[k] += w * xk;
            if (deriv) for (l = 0; l <= k; l++) S2[k * p + l] += w * xk * X[j * p + l];
          }
          if (E[j]) { d++; se += eta[j]; for (k = 0; k < p; k++) sx[k] += X[j * p + k]; }
          j++;
        }
        if (d > 0) {
          ll += se - d * (Math.log(S0) + maxEta);
          if (deriv) for (k = 0; k < p; k++) {
            g[k] += sx[k] - d * S1[k] / S0;
            for (l = 0; l <= k; l++) H[k * p + l] += d * (S2[k * p + l] / S0 - S1[k] * S1[l] / (S0 * S0));
          }
        }
        i = j;
      }
      if (deriv) for (k = 0; k < p; k++) for (l = k + 1; l < p; l++) H[k * p + l] = H[l * p + k];
      return { ll: ll, g: g, H: H };
    }
    var pen = function (b) { var s = 0; for (var k = 0; k < p; k++) s += b[k] * b[k]; return 0.5 * lambda * s; };
    var cur = evalAt(beta, true), curObj = cur.ll - pen(beta);
    for (var it = 0; it < 30; it++) {
      var gp = new Float64Array(p), Hp = new Float64Array(p * p), q;
      for (q = 0; q < p; q++) gp[q] = cur.g[q] - lambda * beta[q];
      for (q = 0; q < p * p; q++) Hp[q] = cur.H[q];
      for (q = 0; q < p; q++) Hp[q * p + q] += lambda;
      var delta = solveSPD(Hp, gp, p), step = 1, ok = false, nb = null;
      for (var h = 0; h < 14; h++) {
        nb = new Float64Array(p);
        for (q = 0; q < p; q++) nb[q] = beta[q] + step * delta[q];
        var tr = evalAt(nb, false), obj = tr.ll - pen(nb);
        if (isFinite(obj) && obj >= curObj - 1e-10) { ok = true; break; }
        step /= 2;
      }
      if (!ok) break;
      var md = 0; for (q = 0; q < p; q++) md = Math.max(md, Math.abs(nb[q] - beta[q]));
      beta = nb; cur = evalAt(beta, true);
      var newObj = cur.ll - pen(beta), dObj = newObj - curObj; curObj = newObj;
      if (md < 1e-7 || Math.abs(dObj) < 1e-9) break;
    }
    return { beta: beta, ll: cur.ll, H: cur.H };
  }

  /* single-covariate Cox (calibration slope, risk-group HR) */
  function cox1(x, time, event) {
    var n = x.length, ord = range(n), i, ev = 0;
    for (i = 0; i < n; i++) ev += event[i];
    if (ev < 3) return { beta: NaN, se: NaN };
    ord.sort(function (a, b) { return time[b] - time[a]; });
    var X = new Float64Array(n), t = new Float64Array(n), e = new Uint8Array(n);
    for (i = 0; i < n; i++) { X[i] = x[ord[i]]; t[i] = time[ord[i]]; e[i] = event[ord[i]]; }
    var f = coxFit({ n: n, p: 1, X: X, t: t, e: e }, 1e-8);
    var info = f.H[0] + 1e-8;
    return { beta: f.beta[0], se: info > 0 ? 1 / Math.sqrt(info) : NaN };
  }

  /* feature screening: univariate Cox score z for every column */
  function screen(cols, time, event, idx) {
    var n = idx.length, ord = idx.slice().sort(function (a, b) { return time[b] - time[a]; });
    var out = new Float64Array(cols.length);
    for (var f = 0; f < cols.length; f++) {
      var x = cols[f], sx = 0, sxx = 0, R = 0, U = 0, V = 0, i = 0;
      while (i < n) {
        var j = i, t = time[ord[i]], d = 0, sumEv = 0;
        while (j < n && time[ord[j]] === t) {
          var k = ord[j], xv = x[k]; sx += xv; sxx += xv * xv; R++;
          if (event[k]) { d++; sumEv += xv; }
          j++;
        }
        if (d > 0) { var m = sx / R, v = sxx / R - m * m; U += sumEv - d * m; V += d * v; }
        i = j;
      }
      out[f] = V > 1e-12 ? U / Math.sqrt(V) : 0;
    }
    return out;
  }
  function topK(z, K) {
    var idx = range(z.length);
    idx.sort(function (a, b) { return Math.abs(z[b]) - Math.abs(z[a]); });
    return idx.slice(0, K);
  }

  /* Harrell C-index in O(n log n) via Fenwick tree */
  function cindex(risk, time, event) {
    var n = risk.length, i;
    var ordR = range(n).sort(function (a, b) { return risk[a] - risk[b]; });
    var rank = new Int32Array(n), r = 0;
    for (i = 0; i < n; i++) { if (i === 0 || risk[ordR[i]] !== risk[ordR[i - 1]]) r++; rank[ordR[i]] = r; }
    var m = r, bit = new Int32Array(m + 2);
    var add = function (pos) { for (; pos <= m; pos += pos & -pos) bit[pos]++; };
    var query = function (pos) { var s = 0; for (; pos > 0; pos -= pos & -pos) s += bit[pos]; return s; };
    var ordT = range(n).sort(function (a, b) { return time[b] - time[a]; });
    var total = 0, conc = 0, comp = 0;
    i = 0;
    while (i < n) {
      var j = i, t = time[ordT[i]];
      while (j < n && time[ordT[j]] === t) j++;
      var k;
      for (k = i; k < j; k++) {
        var a = ordT[k];
        if (event[a] && total > 0) {
          var rk = rank[a], less = query(rk - 1), le = query(rk);
          conc += less + 0.5 * (le - less); comp += total;
        }
      }
      for (k = i; k < j; k++) { add(rank[ordT[k]]); total++; }
      i = j;
    }
    return comp > 0 ? conc / comp : NaN;
  }
  function cBoot(risk, time, event, B, rand) {
    var n = risk.length, vals = [], r2 = new Float64Array(n), t2 = new Float64Array(n), e2 = new Uint8Array(n);
    for (var b = 0; b < B; b++) {
      for (var i = 0; i < n; i++) { var k = Math.floor(rand() * n); r2[i] = risk[k]; t2[i] = time[k]; e2[i] = event[k]; }
      var c = cindex(r2, t2, e2); if (isFinite(c)) vals.push(c);
    }
    if (vals.length < 20) return [NaN, NaN];
    vals.sort(function (a, b) { return a - b; });
    return [quantile(vals, 0.025), quantile(vals, 0.975)];
  }

  function predict(cols, feats, mean, sd, beta, idx) {
    var out = new Float64Array(idx.length);
    for (var i = 0; i < idx.length; i++) {
      var s = 0; for (var k = 0; k < feats.length; k++) s += beta[k] * (cols[feats[k]][idx[i]] - mean[k]) / sd[k];
      out[i] = s;
    }
    return out;
  }
  function sub(arr, idx, Type) { var o = new Type(idx.length); for (var i = 0; i < idx.length; i++) o[i] = arr[idx[i]]; return o; }
  function makeFolds(event, n, k, rand) {
    var ev = [], ne = [], i;
    for (i = 0; i < n; i++) (event[i] ? ev : ne).push(i);
    shuffle(ev, rand); shuffle(ne, rand);
    var folds = []; for (i = 0; i < k; i++) folds.push([]);
    ev.forEach(function (v, j) { folds[j % k].push(v); });
    ne.forEach(function (v, j) { folds[(j + ev.length) % k].push(v); });
    return folds;
  }
  function meanSdArr(a) {
    var m = 0, i; for (i = 0; i < a.length; i++) m += a[i]; m /= a.length;
    var v = 0; for (i = 0; i < a.length; i++) v += (a[i] - m) * (a[i] - m);
    return { mean: m, sd: a.length > 1 ? Math.sqrt(v / (a.length - 1)) : 0 };
  }

  /* shift statistics */
  function ks(x, y) {
    var a = Array.prototype.slice.call(x).sort(function (p, q) { return p - q; });
    var b = Array.prototype.slice.call(y).sort(function (p, q) { return p - q; });
    var i = 0, j = 0, d = 0, na = a.length, nb = b.length;
    while (i < na && j < nb) {
      var v = Math.min(a[i], b[j]);
      while (i < na && a[i] <= v) i++;
      while (j < nb && b[j] <= v) j++;
      d = Math.max(d, Math.abs(i / na - j / nb));
    }
    return d;
  }
  function smd(x, y) {
    var ix = range(x.length), iy = range(y.length), a = meanSd(x, ix), b = meanSd(y, iy);
    var pooled = Math.sqrt((a.sd * a.sd + b.sd * b.sd) / 2);
    return pooled > 1e-9 ? (a.m - b.m) / pooled : 0;
  }
  function corr(x, y) {
    var n = x.length, mx = 0, my = 0, i; for (i = 0; i < n; i++) { mx += x[i]; my += y[i]; } mx /= n; my /= n;
    var sxy = 0, sxx = 0, syy = 0;
    for (i = 0; i < n; i++) { var a = x[i] - mx, b = y[i] - my; sxy += a * b; sxx += a * a; syy += b * b; }
    return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : 0;
  }

  /* ---------- survival tools: Kaplan-Meier, log-rank, Breslow baseline, Brier, calibration ---------- */
  function normCdf(z) {
    var t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp(-z * z / 2);
    var p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return z > 0 ? 1 - p : p;
  }
  function kmCurve(time, event, idx) {
    var ids = idx || range(time.length);
    var ord = ids.slice().sort(function (a, b) { return time[a] - time[b]; });
    var n = ord.length, atRisk = n, S = 1, gw = 0, t = [], sv = [], v = [], i = 0;
    while (i < n) {
      var j = i, tt = time[ord[i]], d = 0, c = 0;
      while (j < n && time[ord[j]] === tt) { if (event[ord[j]]) d++; else c++; j++; }
      if (d > 0) { S *= 1 - d / atRisk; if (atRisk > d) gw += d / (atRisk * (atRisk - d)); t.push(tt); sv.push(S); v.push(S * S * gw); }
      atRisk -= d + c; i = j;
    }
    return { t: t, s: sv, v: v, n: n };
  }
  /* KM value at time t (strict: just before t). Returns survival and its Greenwood variance. */
  function kmAt(km, t, strict) {
    var lo = 0, hi = km.t.length - 1, ans = -1;
    while (lo <= hi) { var mid = (lo + hi) >> 1; if (strict ? km.t[mid] < t : km.t[mid] <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1; }
    return ans < 0 ? { s: 1, v: 0 } : { s: km.s[ans], v: km.v[ans] };
  }
  function thinKM(km, maxPts) {
    var t = [0], s = [1], step = Math.max(1, Math.ceil(km.t.length / (maxPts || 120)));
    for (var i = 0; i < km.t.length; i += step) { t.push(km.t[i]); s.push(km.s[i]); }
    if (km.t.length && (km.t.length - 1) % step !== 0) { t.push(km.t[km.t.length - 1]); s.push(km.s[km.s.length - 1]); }
    return { t: t, s: s };
  }
  function logrank(time, event, group) {
    var n = time.length, ord = range(n).sort(function (a, b) { return time[a] - time[b]; }), n1 = 0, n0 = 0, i;
    for (i = 0; i < n; i++) if (group[i]) n1++; else n0++;
    var O1 = 0, E1 = 0, V = 0;
    i = 0;
    while (i < n) {
      var j = i, tt = time[ord[i]], d = 0, d1 = 0, c1 = 0, c0 = 0;
      while (j < n && time[ord[j]] === tt) { var k = ord[j]; if (event[k]) { d++; if (group[k]) d1++; } if (group[k]) c1++; else c0++; j++; }
      var nt = n1 + n0;
      if (d > 0 && nt > 1) { E1 += d * n1 / nt; O1 += d1; V += d * (n1 / nt) * (n0 / nt) * (nt - d) / (nt - 1); }
      n1 -= c1; n0 -= c0; i = j;
    }
    var chi = V > 0 ? (O1 - E1) * (O1 - E1) / V : 0;
    return { chi2: chi, p: V > 0 ? 2 * (1 - normCdf(Math.sqrt(chi))) : NaN, observedHigh: O1, expectedHigh: E1 };
  }
  /* Breslow baseline cumulative hazard for a Cox model with a fixed linear predictor (centred). */
  function breslow(lpc, time, event) {
    var n = lpc.length, ord = range(n).sort(function (a, b) { return time[b] - time[a]; }), risk = 0, i = 0, items = [];
    while (i < n) {
      var j = i, tt = time[ord[i]], d = 0;
      while (j < n && time[ord[j]] === tt) { risk += Math.exp(lpc[ord[j]]); if (event[ord[j]]) d++; j++; }
      if (d > 0) items.push([tt, d / risk]);
      i = j;
    }
    items.reverse();
    var H = 0, ts = [], Hs = [];
    items.forEach(function (it) { H += it[1]; ts.push(it[0]); Hs.push(H); });
    return { t: ts, H: Hs };
  }
  function H0At(b, t) {
    var lo = 0, hi = b.t.length - 1, ans = -1;
    while (lo <= hi) { var mid = (lo + hi) >> 1; if (b.t[mid] <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1; }
    return ans < 0 ? 0 : b.H[ans];
  }
  function mean1(a) { var s0 = 0; for (var i = 0; i < a.length; i++) s0 += a[i]; return s0 / a.length; }
  function median1(a) { var x = Array.prototype.slice.call(a).sort(function (p, q) { return p - q; }); return quantile(x, 0.5); }
  /* Evaluation time: the external median follow-up, moved later if fewer than 10 events happen before it. */
  function chooseT(time, event) {
    var sorted = Array.prototype.slice.call(time).sort(function (a, b) { return a - b; }), q = 0.5, t = quantile(sorted, q);
    var evBefore = function (tt) { var c = 0; for (var i = 0; i < time.length; i++) if (event[i] && time[i] <= tt) c++; return c; };
    while (evBefore(t) < 10 && q < 0.9) { q += 0.05; t = quantile(sorted, q); }
    return t;
  }
  function survivalEval(lpc, d, bh, tStar) {
    var n = lpc.length, S = new Float64Array(n), risk = new Float64Array(n), h0 = H0At(bh, tStar), i;
    for (i = 0; i < n; i++) { S[i] = Math.exp(-h0 * Math.exp(lpc[i])); risk[i] = 1 - S[i]; }
    var kmAll = kmCurve(d.time, d.event), k = kmAt(kmAll, tStar), obs = 1 - k.s, se = Math.sqrt(k.v), expd = mean1(risk);
    var cens = new Uint8Array(n); for (i = 0; i < n; i++) cens[i] = d.event[i] ? 0 : 1;
    var G = kmCurve(d.time, cens), Gt = Math.max(0.05, kmAt(G, tStar).s), bs = 0, bs0 = 0, S0 = k.s;
    for (i = 0; i < n; i++) {
      if (d.time[i] <= tStar && d.event[i]) { var g = Math.max(0.05, kmAt(G, d.time[i], true).s); bs += S[i] * S[i] / g; bs0 += S0 * S0 / g; }
      else if (d.time[i] > tStar) { bs += (1 - S[i]) * (1 - S[i]) / Gt; bs0 += (1 - S0) * (1 - S0) / Gt; }
    }
    bs /= n; bs0 /= n;
    var ng = d.events >= 60 ? 4 : d.events >= 30 ? 3 : 2, ord = range(n).sort(function (a, b) { return risk[a] - risk[b]; }), cal = [];
    for (var gI = 0; gI < ng; gI++) {
      var lo = Math.floor(gI * n / ng), hi = Math.floor((gI + 1) * n / ng), idx = ord.slice(lo, hi), pr = 0, ev = 0;
      idx.forEach(function (q) { pr += risk[q]; ev += d.event[q]; });
      var kg = kmCurve(d.time, d.event, idx), kv = kmAt(kg, tStar), ob = 1 - kv.s, sg = Math.sqrt(kv.v);
      cal.push({ n: idx.length, events: ev, pred: pr / idx.length, obs: ob, lo: Math.max(0, ob - 1.96 * sg), hi: Math.min(1, ob + 1.96 * sg) });
    }
    return {
      oe: { obs: obs, exp: expd, ratio: expd > 0 ? obs / expd : NaN, lo: expd > 0 ? Math.max(0, obs - 1.96 * se) / expd : NaN, hi: expd > 0 ? Math.min(1, obs + 1.96 * se) / expd : NaN },
      brier: { bs: bs, bs0: bs0, ipa: bs0 > 0 ? 1 - bs / bs0 : null }, cal: cal
    };
  }
  function kmGroups(d, lp, thr) {
    var g = new Uint8Array(lp.length), lowI = [], highI = [];
    for (var i = 0; i < lp.length; i++) { g[i] = lp[i] > thr ? 1 : 0; (g[i] ? highI : lowI).push(i); }
    if (!lowI.length || !highI.length) return null;
    var lr = logrank(d.time, d.event, g);
    return { low: thinKM(kmCurve(d.time, d.event, lowI)), high: thinKM(kmCurve(d.time, d.event, highI)), nLow: lowI.length, nHigh: highI.length, p: lr.p, chi2: lr.chi2 };
  }
  /* Everything that needs absolute risks: evaluation time, O/E, Brier, calibration curve, risk-group KM curves. */
  function survivalBlock(lpDev, lpExt, dev, ext, thr, isLp) {
    var out = { km: { dev: kmGroups(dev, lpDev, thr), ext: kmGroups(ext, lpExt, thr) } };
    if (!isLp) return out;
    var mu = mean1(lpDev), cD = new Float64Array(lpDev.length), cE = new Float64Array(lpExt.length), i;
    for (i = 0; i < cD.length; i++) cD[i] = lpDev[i] - mu;
    for (i = 0; i < cE.length; i++) cE[i] = lpExt[i] - mu;
    var bh = breslow(cD, dev.time, dev.event), tStar = chooseT(ext.time, ext.event);
    out.tStar = tStar; out.beyondDev = bh.t.length ? tStar > bh.t[bh.t.length - 1] : true;
    out.dev = survivalEval(cD, dev, bh, tStar); out.ext = survivalEval(cE, ext, bh, tStar);
    return out;
  }
  function sharedFeatures(dev, ext) {
    var pos = {}; ext.names.forEach(function (nm, i) { pos[nm] = i; });
    var cd = [], ce = [], names = [];
    dev.names.forEach(function (nm, i) { if (pos[nm] !== undefined) { cd.push(dev.cols[i]); ce.push(ext.cols[pos[nm]]); names.push(nm); } });
    return { cd: cd, ce: ce, names: names };
  }
  function causalModule() {
    if (root.BioAuditCausal) return root.BioAuditCausal;
    try { if (typeof require !== 'undefined') return require('./causal.js'); } catch (e) { /* not available */ }
    return null;
  }
  async function causalBlock(cd, ce, sel, names, seed, say) {
    var C = causalModule();
    if (!C || sel.length < 3) return null;
    try { return await C.compare(cd, ce, sel, names, { maxK: Math.min(10, sel.length), B: 30, seed: seed }, function (m, f) { say(m, f); }); } catch (e) { return null; }
  }
  function cBootVals(risk, time, event, B, rand) {
    var n = risk.length, vals = [], r2 = new Float64Array(n), t2 = new Float64Array(n), e2 = new Uint8Array(n);
    for (var b = 0; b < B; b++) {
      for (var i = 0; i < n; i++) { var k = Math.floor(rand() * n); r2[i] = risk[k]; t2[i] = time[k]; e2[i] = event[k]; }
      var c = cindex(r2, t2, e2); if (isFinite(c)) vals.push(c);
    }
    return vals;
  }
  function pctCI(vals) { if (vals.length < 20) return [NaN, NaN]; var v = vals.slice().sort(function (a, b) { return a - b; }); return [quantile(v, 0.025), quantile(v, 0.975)]; }
  function groupHR(lp, d, thr) {
    var x = new Float64Array(lp.length), hi = 0, i; for (i = 0; i < lp.length; i++) { x[i] = lp[i] > thr ? 1 : 0; hi += x[i]; }
    var r = (hi === 0 || hi === lp.length) ? { beta: NaN, se: NaN } : cox1(x, d.time, d.event);
    return { share: hi / lp.length, hr: Math.exp(r.beta), lo: Math.exp(r.beta - 1.96 * r.se), hi: Math.exp(r.beta + 1.96 * r.se) };
  }
  function verdict(drop, slope, extEvents) {
    if (extEvents < T.minExtEvents) return { status: 'inconclusive', why: ['The external cohort has only ' + extEvents + ' events, too few for a stable verdict.'] };
    var s = isFinite(slope) ? slope : 1;
    if (drop <= T.dropPreserved && s >= T.slopeLo && s <= T.slopeHi) return { status: 'preserved', why: [] };
    if (drop <= T.dropPartial && s >= T.slopeLo2 && s <= T.slopeHi2) return { status: 'partial', why: [] };
    return { status: 'degraded', why: [] };
  }
  function calRecs(slope, rec) {
    if (isFinite(slope) && slope < T.slopeLo) rec.push({ title: 'Predictions are too extreme in the external cohort', detail: 'Calibration slope ' + slope.toFixed(2) + ' (ideal 1). Predicted risk differences are larger than the observed ones; recalibrate before using absolute risks.' });
    if (isFinite(slope) && slope > T.slopeHi) rec.push({ title: 'Predictions are too compressed in the external cohort', detail: 'Calibration slope ' + slope.toFixed(2) + ' (ideal 1). The model under-separates risk groups there.' });
  }
  function survRecs(sv, rec) {
    if (!sv || !sv.ext) return;
    var oe = sv.ext.oe;
    if (isFinite(oe.ratio) && (oe.ratio < 0.8 || oe.ratio > 1.25)) rec.push({ title: oe.ratio > 1 ? 'More events than predicted in the external cohort' : 'Fewer events than predicted in the external cohort', detail: 'At t = ' + sv.tStar.toFixed(1) + ' the observed risk is ' + (oe.obs * 100).toFixed(0) + '% against ' + (oe.exp * 100).toFixed(0) + '% predicted (O/E ' + oe.ratio.toFixed(2) + '). Absolute risks need recalibration to this population before any use.' });
    var km = sv.km && sv.km.ext;
    if (km && isFinite(km.p) && km.p > 0.05) rec.push({ title: 'Risk groups do not separate significantly in the external cohort', detail: 'Log-rank p = ' + (km.p < 0.001 ? '<0.001' : km.p.toFixed(3)) + ' for high vs low predicted risk (split at the development median).' });
  }
  function causalRecs(cs, rec) {
    if (!cs) return;
    if (cs.nonGaussian && cs.nonGaussian.nearGaussian) rec.push({ title: 'Causal structure is unreliable on near-Gaussian features', detail: 'DirectLiNGAM relies on non-Gaussian errors, and these features look close to Gaussian. Treat the structural distance as indicative only; a different transformation of the data may change it.' });
  }
  function medianOf(a) { return median1(a); }

  /* ---------- main audit ---------- */
  var T = { dropPreserved: 0.03, dropPartial: 0.08, slopeLo: 0.8, slopeHi: 1.2, slopeLo2: 0.6, slopeHi2: 1.4, minExtEvents: 20, smd: 0.5, struct: 0.15, epv: 10 };

  async function audit(dev, ext, opts, onProgress) {
    opts = opts || {};
    var K = opts.K || 10, lambda = opts.lambda != null ? opts.lambda : 5, B = opts.B || 200, seed = opts.seed || 1;
    var rand = rng(seed), say = function (m, f) { if (onProgress) onProgress(m, f); };

    /* common features */
    var extPos = {}; ext.names.forEach(function (nm, i) { extPos[nm] = i; });
    var cd = [], ce = [], names = [];
    dev.names.forEach(function (nm, i) { if (extPos[nm] !== undefined) { cd.push(dev.cols[i]); ce.push(ext.cols[extPos[nm]]); names.push(nm); } });
    if (names.length < 3) return { error: 'The two cohorts share only ' + names.length + ' numeric feature columns. Column names must match between files.' };
    K = Math.min(K, names.length);
    var nD = dev.n, nE = ext.n, allD = range(nD), allE = range(nE);

    say('Selecting features in the development cohort…', 0.05); await tick();
    var z = screen(cd, dev.time, dev.event, allD);
    var sel = topK(z, K);
    var sp = stdParams(cd, sel, allD);

    say('Fitting the model…', 0.12); await tick();
    var Md = buildSorted(cd, sel, allD, sp.mean, sp.sd, dev.time, dev.event);
    var fit = coxFit(Md, lambda), beta = fit.beta;

    say('Scoring both cohorts…', 0.2); await tick();
    var lpDev = predict(cd, sel, sp.mean, sp.sd, beta, allD);
    var lpExtDep = predict(ce, sel, sp.mean, sp.sd, beta, allE);
    var spE = stdParams(ce, sel, allE);
    var lpExtRes = predict(ce, sel, spE.mean, spE.sd, beta, allE);

    say('Computing C-indexes with bootstrap intervals…', 0.3); await tick();
    var cDevApp = cindex(lpDev, dev.time, dev.event), ciDevApp = cBoot(lpDev, dev.time, dev.event, B, rand);
    var cExtDep = cindex(lpExtDep, ext.time, ext.event), ciExtDep = cBoot(lpExtDep, ext.time, ext.event, B, rand);
    var cExtRes = cindex(lpExtRes, ext.time, ext.event), ciExtRes = cBoot(lpExtRes, ext.time, ext.event, B, rand);

    say('Cross-validating in the development cohort…', 0.45); await tick();
    var devCVvals = [], foldsD = makeFolds(dev.event, nD, 5, rand), f, q;
    for (f = 0; f < foldsD.length; f++) {
      var test = foldsD[f], inTest = {}; test.forEach(function (i) { inTest[i] = 1; });
      var train = allD.filter(function (i) { return !inTest[i]; });
      var zf = screen(cd, dev.time, dev.event, train), sf = topK(zf, K), pf = stdParams(cd, sf, train);
      var bf = coxFit(buildSorted(cd, sf, train, pf.mean, pf.sd, dev.time, dev.event), lambda).beta;
      var lp = predict(cd, sf, pf.mean, pf.sd, bf, test);
      var c = cindex(lp, sub(dev.time, test, Float64Array), sub(dev.event, test, Uint8Array));
      if (isFinite(c)) devCVvals.push(c);
      await tick();
    }
    var cvD = meanSdArr(devCVvals);

    say('Refitting the same features in the external cohort…', 0.65); await tick();
    var Me = buildSorted(ce, sel, allE, spE.mean, spE.sd, ext.time, ext.event);
    var betaExt = coxFit(Me, lambda).beta;
    var extCVvals = [], foldsE = makeFolds(ext.event, nE, 5, rand);
    for (f = 0; f < foldsE.length; f++) {
      var testE = foldsE[f], inT = {}; testE.forEach(function (i) { inT[i] = 1; });
      var trainE = allE.filter(function (i) { return !inT[i]; });
      var pe = stdParams(ce, sel, trainE);
      var be = coxFit(buildSorted(ce, sel, trainE, pe.mean, pe.sd, ext.time, ext.event), lambda).beta;
      var lpE = predict(ce, sel, pe.mean, pe.sd, be, testE);
      var cE = cindex(lpE, sub(ext.time, testE, Float64Array), sub(ext.event, testE, Uint8Array));
      if (isFinite(cE)) extCVvals.push(cE);
    }
    var cvE = meanSdArr(extCVvals);

    say('Checking calibration and risk groups…', 0.8); await tick();
    var calDep = cox1(lpExtDep, ext.time, ext.event), calRes = cox1(lpExtRes, ext.time, ext.event);
    var thr = (function () { var s = Array.prototype.slice.call(lpDev).sort(function (a, b) { return a - b; }); return quantile(s, 0.5); })();
    var grp = function (lp, d) {
      var x = new Float64Array(lp.length), hi = 0; for (var i = 0; i < lp.length; i++) { x[i] = lp[i] > thr ? 1 : 0; hi += x[i]; }
      var r = (hi === 0 || hi === lp.length) ? { beta: NaN, se: NaN } : cox1(x, d.time, d.event);
      return { share: hi / lp.length, hr: Math.exp(r.beta), lo: Math.exp(r.beta - 1.96 * r.se), hi: Math.exp(r.beta + 1.96 * r.se) };
    };
    var gDev = grp(lpDev, dev), gExt = grp(lpExtDep, ext);
    var survival = null;
    if (!opts.benchmark) { say('Estimating absolute risks, calibration and Kaplan–Meier curves…', 0.84); await tick(); survival = survivalBlock(lpDev, lpExtDep, dev, ext, thr, true); }

    say('Measuring dataset shift…', 0.9); await tick();
    var feats = sel.map(function (g, k) {
      var s = smd(cd[g], ce[g]), bd = beta[k], be2 = betaExt[k];
      var meaningful = Math.abs(bd) >= 0.1;
      var att = meaningful ? 1 - be2 / bd : null;
      return { name: names[g], z: z[g], betaDev: bd, betaExt: be2, att: att, meaningful: meaningful, flipped: meaningful && bd * be2 < 0, smd: s, ks: ks(cd[g], ce[g]) };
    });
    var allSmd = 0, shiftedAll = 0;
    for (q = 0; q < names.length; q++) { var sv = smd(cd[q], ce[q]); if (Math.abs(sv) > T.smd) shiftedAll++; allSmd++; }
    var shiftedModel = feats.filter(function (x) { return Math.abs(x.smd) > T.smd; }).length;
    var pairs = 0, dsum = 0;
    for (var a = 0; a < sel.length; a++) for (var b = a + 1; b < sel.length; b++) { dsum += Math.abs(corr(cd[sel[a]], cd[sel[b]]) - corr(ce[sel[a]], ce[sel[b]])); pairs++; }
    var structShift = pairs ? dsum / pairs : 0;
    var causal = null;
    if (!opts.benchmark && opts.causal !== false) { say('Learning causal structure (DirectLiNGAM)…', 0.92); causal = await causalBlock(cd, ce, sel, names, seed, function (m, f) { say(m, 0.92 + 0.07 * f); }); }
    var useCausal = !!(causal && causal.nonGaussian && !causal.nonGaussian.nearGaussian);
    var structOK = useCausal ? causal.nshd <= causal.nshdBaseline + 0.1 : structShift < T.struct;
    var structText = useCausal ? 'causal structure (DirectLiNGAM) barely moved (normalized SHD ' + causal.nshd.toFixed(2) + ', resampling noise ' + causal.nshdBaseline.toFixed(2) + ')' : 'feature correlation structure barely moved (mean change ' + structShift.toFixed(2) + ')';
    var structChangedText = useCausal ? 'the causal structure among the model features changed (normalized SHD ' + causal.nshd.toFixed(2) + ' vs ' + causal.nshdBaseline.toFixed(2) + ' from resampling alone)' : 'the correlation structure among the model features changed (mean change ' + structShift.toFixed(2) + ')';

    var sbb = 0, sbd = 0, sdd = 0, see = 0;
    for (q = 0; q < sel.length; q++) { sbb += beta[q] * betaExt[q]; sdd += beta[q] * beta[q]; see += betaExt[q] * betaExt[q]; }
    var transfer = sdd > 0 ? sbb / sdd : null, cosine = (sdd > 0 && see > 0) ? sbb / Math.sqrt(sdd * see) : null;
    transfer = transfer; /* regression slope of external on development coefficients */

    /* decomposition of the total gap */
    var comp = {
      optimism: cDevApp - cvD.mean,
      cohort: cvD.mean - cvE.mean,
      relationship: cvE.mean - cExtRes,
      scale: cExtRes - cExtDep
    };
    var total = cDevApp - cExtDep;

    /* verdict */
    var drop = cvD.mean - cExtDep, slope = calDep.beta, status, why = [];
    if (ext.events < T.minExtEvents) { status = 'inconclusive'; why.push('The external cohort has only ' + ext.events + ' events, too few for a stable verdict.'); }
    else if (drop <= T.dropPreserved && slope >= T.slopeLo && slope <= T.slopeHi) status = 'preserved';
    else if (drop <= T.dropPartial && slope >= T.slopeLo2 && slope <= T.slopeHi2) status = 'partial';
    else status = 'degraded';

    /* recommendations */
    var rec = [];
    var driver = [['scale', comp.scale], ['relationship', comp.relationship], ['cohort', comp.cohort]].sort(function (x, y) { return y[1] - x[1]; })[0];
    if (cExtDep < cvD.mean - 0.02) {
      if (driver[0] === 'scale' && driver[1] > 0.01) rec.push({ title: 'Mostly a scale or platform problem', detail: 'The same model ranks the external patients better when each cohort is standardized on its own (C ' + cExtDep.toFixed(2) + ' → ' + cExtRes.toFixed(2) + '). Check assay, normalization and batch effects. Re-standardizing the inputs per cohort may recover most of the loss.' });
      else if (driver[0] === 'relationship' && driver[1] > 0.01) {
        var worst = feats.filter(function (x) { return x.meaningful; }).sort(function (x, y) { return Math.abs(y.betaDev) * Math.abs(y.att) - Math.abs(x.betaDev) * Math.abs(x.att); }).slice(0, 3).map(function (x) { return x.name + (x.flipped ? ' (sign flipped)' : ' (' + Math.round(x.att * 100) + '% weaker)'); });
        rec.push({ title: 'Mostly weaker or changed effects', detail: 'Refitting the same features in the external data recovers more signal than the transferred model uses. The largest changes: ' + worst.join(', ') + '. Consider recalibration or refitting on pooled data rather than deploying as is.' });
      } else if (driver[0] === 'cohort' && driver[1] > 0.01) rec.push({ title: 'The external cohort carries less usable signal', detail: 'Even a model refit inside the external cohort reaches only C ' + cvE.mean.toFixed(2) + ' (development cross-validation: ' + cvD.mean.toFixed(2) + '). The signal available in the external data is weaker, because of weaker true effects, noise, few events, or a different case-mix.' });
    }
    if (transfer !== null && cosine !== null) {
      if (cosine < 0.6) rec.push({ title: 'The pattern of effects changed', detail: 'Model coefficients in the external cohort point in a different direction from development (similarity ' + cosine.toFixed(2) + '). This is a change in which features matter, not just how strongly.' });
      else if (transfer < 0.85 && structOK) rec.push({ title: 'Effect-size attenuation with preserved structure', detail: 'External coefficients follow the development pattern (similarity ' + cosine.toFixed(2) + ') but at about ' + Math.round(transfer * 100) + '% of the strength, and ' + structText + '. This looks like weaker effects, not a different mechanism.' });
      else if (transfer < 0.85) rec.push({ title: 'Weaker effects and a shifted structure', detail: 'External coefficients are at about ' + Math.round(transfer * 100) + '% of development strength and ' + structChangedText + '.' });
    }
    if (comp.optimism > 0.05) rec.push({ title: 'Optimism in the development estimate', detail: 'The apparent C-index (' + cDevApp.toFixed(2) + ') is ' + comp.optimism.toFixed(2) + ' above its cross-validated value (' + cvD.mean.toFixed(2) + '). Use fewer features or stronger shrinkage.' });
    if (isFinite(slope) && slope < T.slopeLo) rec.push({ title: 'Predictions are too extreme in the external cohort', detail: 'Calibration slope ' + slope.toFixed(2) + ' (ideal 1). Predicted risk differences are larger than the observed ones; recalibrate before using absolute risks.' });
    if (isFinite(slope) && slope > T.slopeHi) rec.push({ title: 'Predictions are too compressed in the external cohort', detail: 'Calibration slope ' + slope.toFixed(2) + ' (ideal 1). The model under-separates risk groups there.' });
    var epvD = dev.events / K, epvE = ext.events / K;
    if (epvD < T.epv) rec.push({ title: 'Few events per feature in development', detail: dev.events + ' events for ' + K + ' features (' + epvD.toFixed(1) + ' per feature). Aim for at least ' + T.epv + ' or use stronger shrinkage.' });
    if (ext.events < 40) rec.push({ title: 'Small external cohort', detail: 'Only ' + ext.events + ' external events, so every external estimate is imprecise. Check the intervals before drawing conclusions.' });
    if (Math.abs(gExt.share - gDev.share) > 0.15) rec.push({ title: 'Risk groups are unbalanced in the external cohort', detail: Math.round(gExt.share * 100) + '% of external patients fall above the development median risk, vs ' + Math.round(gDev.share * 100) + '% in development. This suggests a shift in case-mix or input scale.' });
    survRecs(survival, rec); causalRecs(causal, rec);
    if (!rec.length) rec.push({ title: 'No major reliability concerns found', detail: 'Discrimination and calibration held up in this external cohort. Confirm in further independent cohorts and with clinical-utility analysis.' });

    say('Done', 1);
    return {
      ok: true, mode: 'internal', survival: survival, causal: causal,
      pred: { thr: thr, dev: { id: dev.ids, time: dev.time, event: dev.event, lp: lpDev, lpRestd: null }, ext: { id: ext.ids, time: ext.time, event: ext.event, lp: lpExtDep, lpRestd: lpExtRes } },
      status: status, whyStatus: why, thresholds: T, recommendations: rec,
      settings: { K: K, lambda: lambda, B: B, seed: seed, commonFeatures: names.length },
      cohorts: { dev: { n: nD, events: dev.events, epv: epvD, missing: dev.missing, dropped: dev.dropped, capped: dev.capped, removed: dev.removedRows }, ext: { n: nE, events: ext.events, epv: epvE, missing: ext.missing, dropped: ext.dropped, capped: ext.capped, removed: ext.removedRows } },
      perf: {
        devApparent: { v: cDevApp, lo: ciDevApp[0], hi: ciDevApp[1] },
        devCV: { v: cvD.mean, lo: cvD.mean - cvD.sd, hi: cvD.mean + cvD.sd, sd: cvD.sd },
        extDeployed: { v: cExtDep, lo: ciExtDep[0], hi: ciExtDep[1] },
        extRestd: { v: cExtRes, lo: ciExtRes[0], hi: ciExtRes[1] },
        extRefitCV: { v: cvE.mean, lo: cvE.mean - cvE.sd, hi: cvE.mean + cvE.sd, sd: cvE.sd }
      },
      components: comp, total: total,
      calibration: { slopeDeployed: calDep, slopeRestd: calRes },
      groups: { dev: gDev, ext: gExt },
      features: feats,
      shift: { modelShifted: shiftedModel, modelCount: feats.length, allShifted: shiftedAll, allCount: allSmd, structure: structShift },
      transfer: { slope: transfer, cosine: cosine }
    };
  }

  /* ---------- audit the user's OWN model: a risk-score column present in both files ---------- */
  async function auditOwn(dev, ext, opts, onProgress) {
    opts = opts || {};
    var B = opts.B || 200, seed = opts.seed || 1, rand = rng(seed), say = function (m, f) { if (onProgress) onProgress(m, f); };
    var isLp = opts.scoreType !== 'rank', sign = opts.invert ? -1 : 1, K = opts.K || 10, lambda = opts.lambda != null ? opts.lambda : 5, i;
    if (!dev.score || !ext.score) return { error: 'Choose a risk-score column that exists in both files.' };
    var sD = new Float64Array(dev.n), sE = new Float64Array(ext.n);
    for (i = 0; i < dev.n; i++) sD[i] = sign * dev.score[i];
    for (i = 0; i < ext.n; i++) sE[i] = sign * ext.score[i];

    say('Computing C-indexes…', 0.05); await tick();
    var cD = cindex(sD, dev.time, dev.event), cE = cindex(sE, ext.time, ext.event);
    say('Bootstrapping confidence intervals…', 0.12); await tick();
    var vD = cBootVals(sD, dev.time, dev.event, B, rand), vE = cBootVals(sE, ext.time, ext.event, B, rand), diff = [];
    for (i = 0; i < Math.min(vD.length, vE.length); i++) diff.push(vD[i] - vE[i]);
    var ciD = pctCI(vD), ciE = pctCI(vE), ciDiff = pctCI(diff);

    var calDev = isLp ? cox1(sD, dev.time, dev.event) : { beta: NaN, se: NaN }, calExt = isLp ? cox1(sE, ext.time, ext.event) : { beta: NaN, se: NaN };
    var thr = median1(sD), gDev = groupHR(sD, dev, thr), gExt = groupHR(sE, ext, thr);
    say('Estimating absolute risks, calibration and Kaplan–Meier curves…', 0.25); await tick();
    var survival = survivalBlock(sD, sE, dev, ext, thr, isLp);

    var scoreShift = { smd: smd(sD, sE), ks: ks(sD, sE) };
    var sh = sharedFeatures(dev, ext), topShift = [], ref = null, causal = null, components = null;
    if (sh.names.length >= 3) {
      topShift = sh.names.map(function (nm, g) { return { name: nm, smd: smd(sh.cd[g], sh.ce[g]) }; }).sort(function (a, b) { return Math.abs(b.smd) - Math.abs(a.smd); }).slice(0, 8);
      say('Fitting a reference model for comparison…', 0.35); await tick();
      var r0 = await audit(dev, ext, { K: K, lambda: lambda, B: 60, seed: seed, benchmark: true }, function (m, f) { say(m, 0.35 + 0.3 * f); });
      if (r0 && !r0.error) {
        ref = { devCV: r0.perf.devCV, extRefitCV: r0.perf.extRefitCV, features: r0.features.map(function (x) { return x.name; }) };
        var refGap = r0.perf.devCV.v - r0.perf.extRefitCV.v, gapOwn = cD - cE;
        components = { cohort: refGap, modelSpecific: gapOwn - refGap, total: gapOwn };
      }
      say('Learning causal structure (DirectLiNGAM)…', 0.7);
      var z = screen(sh.cd, dev.time, dev.event, range(dev.n)), sel = topK(z, Math.min(K, sh.names.length));
      causal = await causalBlock(sh.cd, sh.ce, sel, sh.names, seed, function (m, f) { say(m, 0.7 + 0.28 * f); });
    }

    var drop = cD - cE, v = verdict(drop, calExt.beta, ext.events), rec = [];
    if (cD < 0.45) rec.push({ title: 'The score may be inverted', detail: 'The development C-index is ' + cD.toFixed(2) + ', below chance. If a higher score means lower risk, tick "Higher score = lower risk" and run again.' });
    if (components && drop > 0.02) {
      if (components.cohort >= 0.6 * drop) rec.push({ title: 'Most of the drop is shared by a freshly refit model', detail: 'A reference model refit inside each cohort also loses ' + components.cohort.toFixed(3) + ' C-index between them, against ' + drop.toFixed(3) + ' for your score. The external data simply carry less usable signal (weaker effects, noise, fewer events or a different case-mix), so the loss is not specific to your model.' });
      else if (components.modelSpecific > 0.03) rec.push({ title: 'The drop is larger than a refit reference model suffers', detail: 'Your score loses ' + drop.toFixed(3) + ' while a reference model refit in each cohort loses only ' + components.cohort.toFixed(3) + '. About ' + components.modelSpecific.toFixed(3) + ' looks specific to how your model transfers: check the score shift and the inputs listed below.' });
    }
    if (Math.abs(scoreShift.smd) > 0.5) rec.push({ title: 'The score distribution shifted between cohorts', detail: 'The mean score differs by ' + Math.abs(scoreShift.smd).toFixed(2) + ' SD (KS distance ' + scoreShift.ks.toFixed(2) + '). That points to a change in input scale, platform or case-mix, and it breaks any fixed risk cut-off.' });
    if (isLp) calRecs(calExt.beta, rec);
    survRecs(survival, rec);
    if (Math.abs(gExt.share - gDev.share) > 0.15) rec.push({ title: 'Risk groups are unbalanced in the external cohort', detail: Math.round(gExt.share * 100) + '% of external patients fall above the development median score, vs ' + Math.round(gDev.share * 100) + '% in development.' });
    if (ext.events < 40) rec.push({ title: 'Small external cohort', detail: 'Only ' + ext.events + ' external events, so every external estimate is imprecise. Check the intervals before drawing conclusions.' });
    if (!isLp) rec.push({ title: 'Absolute-risk checks were skipped', detail: 'You said the score is rank-only, so calibration slope, O/E and Brier score are not shown. Provide a log-hazard linear predictor to enable them.' });
    causalRecs(causal, rec);
    if (!rec.length) rec.push({ title: 'No major reliability concerns found', detail: 'Discrimination and calibration held up in this external cohort. Confirm in further independent cohorts and with clinical-utility analysis.' });

    say('Done', 1);
    return {
      ok: true, mode: 'own', status: v.status, whyStatus: v.why, thresholds: T, recommendations: rec, survival: survival, causal: causal,
      settings: { scoreName: dev.scoreName, scoreType: isLp ? 'lp' : 'rank', inverted: !!opts.invert, B: B, seed: seed, commonFeatures: sh.names.length, K: K },
      cohorts: { dev: { n: dev.n, events: dev.events, missing: dev.missing, dropped: dev.dropped, removed: dev.removedRows }, ext: { n: ext.n, events: ext.events, missing: ext.missing, dropped: ext.dropped, removed: ext.removedRows } },
      perf: { dev: { v: cD, lo: ciD[0], hi: ciD[1] }, ext: { v: cE, lo: ciE[0], hi: ciE[1] }, change: { v: cE - cD, lo: -ciDiff[1], hi: -ciDiff[0] } },
      calibration: { slopeDev: calDev, slopeExt: calExt }, groups: { dev: gDev, ext: gExt }, scoreShift: scoreShift, topShift: topShift, reference: ref, components: components,
      pred: { thr: thr, dev: { id: dev.ids, time: dev.time, event: dev.event, lp: sD, lpRestd: null }, ext: { id: ext.ids, time: ext.time, event: ext.event, lp: sE, lpRestd: null } }
    };
  }

  /* Per-patient predictions as CSV text, for both cohorts. */
  function predictionsCSV(res) {
    var q = function (x) { x = String(x); return /[",\n]/.test(x) ? '"' + x.replace(/"/g, '""') + '"' : x; };
    var r6 = function (x) { return isFinite(x) ? (+x.toFixed(6)).toString() : ''; };
    var rows = ['cohort,patient_id,time,event,risk_score,risk_score_restandardized,risk_group_dev_median_cut'];
    [['dev', 'development'], ['ext', 'external']].forEach(function (c) {
      var p = res.pred[c[0]];
      for (var i = 0; i < p.id.length; i++) rows.push([c[1], q(p.id[i]), p.time[i], p.event[i], r6(p.lp[i]), p.lpRestd ? r6(p.lpRestd[i]) : '', p.lp[i] > res.pred.thr ? 'high' : 'low'].join(','));
    });
    return rows.join('\n');
  }

  /* ---------- synthetic demo (clearly fake) ---------- */
  function makeDemo(seed, o) {
    o = o || {};
    var r = rng(seed || 7), P = 60, F = 6, names = [], g;
    for (g = 0; g < P; g++) names.push('GENE' + (g + 1 < 10 ? '0' : '') + (g + 1));
    var bDev = [0.55, -0.45, 0.40, 0.35, -0.30];
    var bExt = [0.55 * 0.55, -0.45 * 0.85, 0.40 * 0.9, 0.35 * 0.9, -0.30 * 0.9];
    function cohort(n, isExt) {
      var lines = ['PATIENT_ID,OS_MONTHS,OS_STATUS,' + (o.score ? 'MODEL_RISK_SCORE,' : '') + names.join(',')];
      for (var i = 0; i < n; i++) {
        var zf = [], k; for (k = 0; k < F; k++) zf.push(randn(r));
        var x = []; for (g = 0; g < P; g++) x.push(0.5 * zf[g % F] + Math.sqrt(1 - 0.25) * randn(r));
        var lp = 0; var bb = isExt ? bExt : bDev; for (g = 0; g < bb.length; g++) lp += bb[g] * x[g];
        var tt = -Math.log(1 - r()) / (0.02 * Math.exp(lp)), cc = r() * 90;
        var obs = Math.min(tt, cc), ev = tt <= cc ? 1 : 0;
        var row = x.slice();
        if (isExt) { row[2] = row[2] * 1.7 + 1.2; row[3] = row[3] * 1.7 + 1.2; for (g = 10; g < 26; g++) row[g] += 0.6; }
        var sc = 0; if (o.score) for (g = 0; g < bDev.length; g++) sc += bDev[g] * row[g];
        lines.push((isExt ? 'EXT' : 'DEV') + (i + 1) + ',' + Math.max(0.1, obs).toFixed(2) + ',' + (ev ? '1:DECEASED' : '0:LIVING') + ',' + (o.score ? sc.toFixed(4) + ',' : '') + row.map(function (v) { return v.toFixed(3); }).join(','));
      }
      return lines.join('\n');
    }
    return { dev: cohort(420, false), ext: cohort(300, true) };
  }

  var api = { parseCSV: parseCSV, guessColumns: guessColumns, prepare: prepare, audit: audit, auditOwn: auditOwn, predictionsCSV: predictionsCSV, makeDemo: makeDemo, cindex: cindex, coxFit: coxFit, kmCurve: kmCurve, logrank: logrank, breslow: breslow, thresholds: T };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BioAuditCohort = api;
})(typeof window !== 'undefined' ? window : globalThis);
