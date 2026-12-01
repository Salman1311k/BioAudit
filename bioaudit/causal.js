/* BioAudit causal module — DirectLiNGAM in the browser.
   Learns a causal ordering and linear causal graph among a small set of features, then compares the graph
   between a development and an external cohort: structural change (normalized Structural Hamming Distance)
   versus change in edge strength (effect attenuation) on the same edges.

   Method: DirectLiNGAM (Shimizu et al., 2011) with the pairwise likelihood-ratio measure and entropy
   approximation of Hyvarinen & Smith (2013). Edges are then estimated by OLS on each variable's predecessors in
   the causal order and pruned by |t| and |beta|. This is NOT the adaptive-lasso step of the Python `lingam` package,
   so edge sets can differ slightly from it. LiNGAM assumes linear relations and NON-Gaussian errors; the
   result reports a non-Gaussianity check and warns when the data look near-Gaussian. */
(function (root) {
  'use strict';
  var tick = function () { return new Promise(function (r) { setTimeout(r, 0); }); };
  var K1 = 79.047, K2 = 7.4129, GAMMA = 0.37457;

  function rng(seed) {
    var a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) | 0; var t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function mean(x) { var s = 0; for (var i = 0; i < x.length; i++) s += x[i]; return s / x.length; }
  function standardize(x) {
    var n = x.length, m = mean(x), v = 0, i, out = new Float64Array(n);
    for (i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    var sd = Math.sqrt(v / n); if (sd < 1e-12) sd = 1;
    for (i = 0; i < n; i++) out[i] = (x[i] - m) / sd;
    return out;
  }
  function logcosh(u) { var a = Math.abs(u); return a + Math.log1p(Math.exp(-2 * a)) - Math.LN2; }
  /* Maximum-entropy approximation to the differential entropy of a standardized variable. */
  function entropy(u) {
    var n = u.length, a = 0, b = 0;
    for (var i = 0; i < n; i++) { a += logcosh(u[i]); b += u[i] * Math.exp(-u[i] * u[i] / 2); }
    a /= n; b /= n;
    return (1 + Math.log(2 * Math.PI)) / 2 - K1 * (a - GAMMA) * (a - GAMMA) - K2 * b * b;
  }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s / a.length; }

  /* Small dense inverse (Gauss-Jordan) for the predictor correlation matrix. */
  function invert(A, p) {
    var M = new Float64Array(p * 2 * p), i, j, k;
    for (i = 0; i < p; i++) { for (j = 0; j < p; j++) M[i * 2 * p + j] = A[i * p + j] + (i === j ? 1e-8 : 0); M[i * 2 * p + p + i] = 1; }
    for (i = 0; i < p; i++) {
      var piv = i; for (k = i + 1; k < p; k++) if (Math.abs(M[k * 2 * p + i]) > Math.abs(M[piv * 2 * p + i])) piv = k;
      if (Math.abs(M[piv * 2 * p + i]) < 1e-12) return null;
      if (piv !== i) for (j = 0; j < 2 * p; j++) { var t = M[i * 2 * p + j]; M[i * 2 * p + j] = M[piv * 2 * p + j]; M[piv * 2 * p + j] = t; }
      var d = M[i * 2 * p + i]; for (j = 0; j < 2 * p; j++) M[i * 2 * p + j] /= d;
      for (k = 0; k < p; k++) if (k !== i) { var f = M[k * 2 * p + i]; if (f !== 0) for (j = 0; j < 2 * p; j++) M[k * 2 * p + j] -= f * M[i * 2 * p + j]; }
    }
    var inv = new Float64Array(p * p);
    for (i = 0; i < p; i++) for (j = 0; j < p; j++) inv[i * p + j] = M[i * 2 * p + p + j];
    return inv;
  }

  /* OLS of standardized y on standardized predictors X[preds]. Returns coefficients and t statistics. */
  function ols(X, y, preds) {
    var p = preds.length, n = y.length, i, j;
    if (!p) return { beta: [], t: [] };
    var A = new Float64Array(p * p), r = new Float64Array(p);
    for (i = 0; i < p; i++) { r[i] = dot(X[preds[i]], y); for (j = 0; j <= i; j++) { var c = dot(X[preds[i]], X[preds[j]]); A[i * p + j] = c; A[j * p + i] = c; } }
    var inv = invert(A, p);
    if (!inv) return { beta: new Array(p).fill(0), t: new Array(p).fill(0) };
    var beta = [], rss = 1;
    for (i = 0; i < p; i++) { var s = 0; for (j = 0; j < p; j++) s += inv[i * p + j] * r[j]; beta.push(s); rss -= s * r[i]; }
    var sig2 = Math.max(1e-9, rss) * n / Math.max(1, n - p - 1);
    var t = beta.map(function (b, k) { return b / Math.sqrt(Math.max(1e-12, sig2 * inv[k * p + k] / n)); });
    return { beta: beta, t: t };
  }

  /* DirectLiNGAM. cols: array of Float64Array. Returns the causal order (exogenous first) and B,
     where B[i*K+j] is the effect of variable j on variable i (standardized units). */
  function lingam(cols, opts) {
    opts = opts || {};
    var tCut = opts.tCut != null ? opts.tCut : 3, wCut = opts.wCut != null ? opts.wCut : 0.1;
    var K = cols.length, X = cols.map(standardize), R = X.map(function (c) { return Float64Array.from(c); });
    var U = [], i, j, order = [];
    for (i = 0; i < K; i++) U.push(i);
    while (U.length > 1) {
      var Z = {}, H = {};
      U.forEach(function (a) { Z[a] = standardize(R[a]); H[a] = entropy(Z[a]); });
      var best = U[0], bestM = Infinity;
      for (var ii = 0; ii < U.length; ii++) {
        var a = U[ii], M = 0;
        for (var jj = 0; jj < U.length; jj++) {
          var b = U[jj]; if (a === b) continue;
          var rho = dot(Z[a], Z[b]), s = Math.sqrt(Math.max(0, 1 - rho * rho));
          if (s < 1e-6) continue;
          var ra = new Float64Array(Z[a].length), rb = new Float64Array(Z[a].length);
          for (var q = 0; q < ra.length; q++) { ra[q] = (Z[a][q] - rho * Z[b][q]) / s; rb[q] = (Z[b][q] - rho * Z[a][q]) / s; }
          var d = (H[b] + entropy(ra)) - (H[a] + entropy(rb));
          M += Math.min(0, d) * Math.min(0, d);
        }
        if (M < bestM) { bestM = M; best = a; }
      }
      order.push(best);
      var vk = dot(R[best], R[best]) - Math.pow(mean(R[best]), 2), mk = mean(R[best]);
      U = U.filter(function (v) { return v !== best; });
      U.forEach(function (v) {
        var mv = mean(R[v]), cov = 0;
        for (var q = 0; q < R[v].length; q++) cov += (R[v][q] - mv) * (R[best][q] - mk);
        cov /= R[v].length; var beta = vk > 1e-12 ? cov / vk : 0;
        for (var q2 = 0; q2 < R[v].length; q2++) R[v][q2] -= beta * R[best][q2];
      });
    }
    order.push(U[0]);
    var B = new Float64Array(K * K);
    for (var p = 1; p < K; p++) {
      var child = order[p], preds = order.slice(0, p), fit = ols(X, X[child], preds), keep = [];
      for (j = 0; j < preds.length; j++) if (Math.abs(fit.t[j]) >= tCut && Math.abs(fit.beta[j]) >= wCut) keep.push(preds[j]);
      if (keep.length) { var f2 = ols(X, X[child], keep); for (j = 0; j < keep.length; j++) B[child * K + keep[j]] = f2.beta[j]; }
    }
    return { order: order, B: B, K: K };
  }

  /* Edge weights on a FIXED structure (parents[i] = list of parents), estimated on another cohort. */
  function refit(cols, parents) {
    var K = cols.length, X = cols.map(standardize), B = new Float64Array(K * K);
    for (var i = 0; i < K; i++) if (parents[i].length) { var f = ols(X, X[i], parents[i]); for (var j = 0; j < parents[i].length; j++) B[i * K + parents[i][j]] = f.beta[j]; }
    return B;
  }
  function parentsOf(B, K) { var P = []; for (var i = 0; i < K; i++) { var l = []; for (var j = 0; j < K; j++) if (B[i * K + j] !== 0) l.push(j); P.push(l); } return P; }

  /* Normalized Structural Hamming Distance between two directed graphs: each unordered pair of nodes is in one of
     three states (no edge, i->j, j->i); SHD counts pairs whose state differs (a reversed edge counts once);
     divided by the number of node pairs K(K-1)/2. 0 = identical structure, 1 = every pair differs. */
  function shd(B1, B2, K) {
    var d = 0;
    for (var i = 0; i < K; i++) for (var j = i + 1; j < K; j++) {
      var s1 = B1[j * K + i] !== 0 ? 1 : B1[i * K + j] !== 0 ? 2 : 0;   /* 1: i->j (i is parent of j), 2: j->i */
      var s2 = B2[j * K + i] !== 0 ? 1 : B2[i * K + j] !== 0 ? 2 : 0;
      if (s1 !== s2) d++;
    }
    return { shd: d, nshd: K > 1 ? d / (K * (K - 1) / 2) : 0 };
  }

  function nonGaussianity(cols) {
    var sk = [], ku = [];
    cols.forEach(function (c) {
      var z = standardize(c), s = 0, k = 0;
      for (var i = 0; i < z.length; i++) { s += z[i] * z[i] * z[i]; k += z[i] * z[i] * z[i] * z[i]; }
      sk.push(Math.abs(s / z.length)); ku.push(Math.abs(k / z.length - 3));
    });
    var med = function (a) { a = a.slice().sort(function (x, y) { return x - y; }); return a[Math.floor(a.length / 2)]; };
    var mSk = med(sk), mKu = med(ku);
    return { medianAbsSkew: mSk, medianAbsExcessKurtosis: mKu, nearGaussian: mSk < 0.25 && mKu < 0.6 };
  }

  /* Full comparison. cd / ce: arrays of feature columns (development / external); sel: indices of the features to use. */
  async function compare(cd, ce, sel, names, opts, onProgress) {
    opts = opts || {};
    var Kc = Math.min(opts.maxK || 12, sel.length), B = opts.B || 40, seed = opts.seed || 1, rand = rng(seed), say = onProgress || function () {};
    if (Kc < 3) return null;
    var idx = sel.slice(0, Kc), dc = idx.map(function (g) { return cd[g]; }), ec = idx.map(function (g) { return ce[g]; }), nm = idx.map(function (g) { return names[g]; });
    var n = dc[0].length, K = Kc;
    var ng = nonGaussianity(dc);
    var devFit = lingam(dc), extFit = lingam(ec);
    await tick();
    /* bootstrap the development graph: edge stability and a resampling-noise baseline for nSHD */
    var stab = new Float64Array(K * K), baseSum = 0, done = 0, cap = Math.min(n, 3000);
    for (var b = 0; b < B; b++) {
      var rc = dc.map(function () { return new Float64Array(cap); });
      for (var i = 0; i < cap; i++) { var r = Math.floor(rand() * n); for (var k = 0; k < K; k++) rc[k][i] = dc[k][r]; }
      var f = lingam(rc);
      for (var q = 0; q < K * K; q++) if (f.B[q] !== 0) stab[q]++;
      baseSum += shd(devFit.B, f.B, K).nshd; done++;
      if (b % 5 === 4) { say('Bootstrapping causal edges… ' + (b + 1) + '/' + B, (b + 1) / B); await tick(); }
    }
    for (var s = 0; s < K * K; s++) stab[s] /= Math.max(1, done);
    var parents = parentsOf(devFit.B, K), extFixed = refit(ec, parents), cmp = shd(devFit.B, extFit.B, K);
    var edges = [], sxy = 0, sxx = 0, sxyS = 0, sxxS = 0;
    for (var c = 0; c < K; c++) for (var p = 0; p < K; p++) if (devFit.B[c * K + p] !== 0) {
      var wd = devFit.B[c * K + p], we = extFixed[c * K + p];
      var e = { from: nm[p], to: nm[c], wDev: wd, wExt: we, att: 1 - we / wd, flipped: wd * we < 0, stability: stab[c * K + p],
                inExtGraph: extFit.B[c * K + p] !== 0, reversedInExt: extFit.B[p * K + c] !== 0 };
      edges.push(e); sxy += wd * we; sxx += wd * wd;
      if (e.stability >= 0.7) { sxyS += wd * we; sxxS += wd * wd; }
    }
    edges.sort(function (a, b) { return Math.abs(b.wDev) - Math.abs(a.wDev); });
    var stableN = edges.filter(function (e) { return e.stability >= 0.7; }).length;
    var extEdgeN = 0; for (var z = 0; z < K * K; z++) if (extFit.B[z] !== 0) extEdgeN++;
    var baseline = done ? baseSum / done : 0;
    return {
      features: nm, K: K, n: n,
      orderDev: devFit.order.map(function (i) { return nm[i]; }), orderExt: extFit.order.map(function (i) { return nm[i]; }),
      devEdges: edges.length, extEdges: extEdgeN, stableEdges: stableN, edges: edges,
      shd: cmp.shd, nshd: cmp.nshd, nshdBaseline: baseline, bootstrap: done,
      edgeTransfer: sxx > 0 ? sxy / sxx : null, edgeTransferStable: sxxS > 0 ? sxyS / sxxS : null,
      nonGaussian: ng, settings: { tCut: 3, wCut: 0.1, stabilityCut: 0.7 }
    };
  }

  var api = { lingam: lingam, refit: refit, shd: shd, compare: compare, nonGaussianity: nonGaussianity, entropy: entropy, parentsOf: parentsOf };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BioAuditCausal = api;
})(typeof window !== 'undefined' ? window : globalThis);
