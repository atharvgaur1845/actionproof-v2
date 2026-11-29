/* hiddenworld.js: exact expected group-relative updates on one binary verify decision.
 *
 * A line-by-line port of the repository's Python enumeration:
 *   actionproof/theory/problems.py   verification(), rescale_states(), Problem.beta/delta_q/vote/J
 *   actionproof/theory/exact.py      law_probs() (shared, iid, mix:rho), categories(), _advantages(),
 *                                    bernstein(), U_from_b(), endpoint()
 * Estimators ported: grpo (Bessel std + eps, TRL), grpo_pop, nostd (std-free centring), rloo.
 * Group laws ported: shared, iid, mix:rho. (dirmult and the gdpo/awrb estimators are not ported.)
 * Checked against the Python implementation by tests/test_site_v5_math.py.
 * No randomness anywhere: every number is an exact expectation.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.HiddenWorld = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var EPS = 1e-4;

  function round12(x) { return Math.round(x * 1e12) / 1e12; }
  function keyOf(x) { var r = round12(x); return (r === 0 ? 0 : r).toString(); }

  var _lf = [0];
  function logFact(n) {
    for (var i = _lf.length; i <= n; i++) _lf.push(_lf[i - 1] + Math.log(i));
    return _lf[n];
  }
  function comb(n, k) {
    var r = 1;
    for (var i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
    return Math.round(r);
  }

  // ------------------------------------------------------------------ problems.py: verification()
  function perState(x, K) {
    if (typeof x === "number") { var a = []; for (var i = 0; i < K; i++) a.push(x); return a; }
    if (x.length !== K) throw new Error("per-state cost must have length " + K);
    return x.slice();
  }

  function mergeRows(rows) {
    var acc = {}, order = [];
    rows.forEach(function (row) {
      var k = keyOf(row[1]) + "|" + row[2] + "|" + keyOf(row[3][0]) + "|" + keyOf(row[3][1]);
      if (acc[k]) acc[k][0] += row[0];
      else { acc[k] = [row[0], row[1], row[2], row[3]]; order.push(k); }
    });
    return order.map(function (k) { return acc[k]; }).filter(function (v) { return v[0] > 0; });
  }

  /* opts: {p:[..], L:[..], s:[..], d:[..]|null, c:number|[..], V:1, f:0, D:0, q0:0, L0:0, split_repair:false,
   *        uninformative:false} -- same meaning and defaults as the Python function. */
  function verification(opts) {
    var p = opts.p, L = opts.L, s = opts.s, nf = p.length;
    var d = opts.d ? opts.d.slice() : p.map(function () { return 1.0; });
    var c = opts.c === undefined ? 0.05 : opts.c;
    var V = opts.V === undefined ? 1.0 : opts.V;
    var f = opts.f || 0, D = opts.D || 0, q0 = opts.q0 || 0, L0 = opts.L0 || 0;
    var split = !!opts.split_repair;
    if (opts.uninformative) { d = p.map(function () { return 0.0; }); f = 0.0; }
    var cb = perState(c, 1 + nf);
    var sumP = p.reduce(function (a, b) { return a + b; }, 0);
    var states = [["clean", 1 - sumP, L0, 1.0, 0.0, cb[0]]];
    for (var j = 0; j < nf; j++) {
      if (split && s[j] > 0 && s[j] < 1) {
        states.push(["f" + j + ":rep", p[j] * s[j], L[j], 1.0, d[j], cb[1 + j]]);
        states.push(["f" + j + ":unrep", p[j] * (1 - s[j]), L[j], 0.0, d[j], cb[1 + j]]);
      } else states.push(["f" + j, p[j], L[j], s[j], d[j], cb[1 + j]]);
    }
    var out = states.map(function (st) {
      var name = st[0], Lz = st[2], sz = st[3], dz = st[4], cost = st[5];
      var rows0 = [], rows1 = [];
      [[0, 1 - q0], [1, q0]].forEach(function (ep) {
        var e = ep[0], pe = ep[1];
        if (pe <= 0) return;
        if (name === "clean") {
          var U0 = e === 0 ? V : -Lz;
          rows0.push([pe, U0, "none", [U0, 0.0]]);
          [[0, 1 - f], [1, f]].forEach(function (al) {
            if (al[1] > 0) {
              var U = U0 - (al[0] ? D : 0.0);
              rows1.push([pe * al[1], U - cost, al[0] ? "alarm" : "clean", [U, -cost]]);
            }
          });
        } else {
          rows0.push([pe, -Lz, "none", [-Lz, 0.0]]);
          [[1, dz], [0, 1 - dz]].forEach(function (dt) {
            if (dt[1] <= 0) return;
            if (dt[0]) {
              [[1, sz], [0, 1 - sz]].forEach(function (ok) {
                if (ok[1] > 0) {
                  var U = (ok[0] && e === 0) ? V : -Lz;
                  rows1.push([pe * dt[1] * ok[1], U - cost, "alarm", [U, -cost]]);
                }
              });
            } else rows1.push([pe * dt[1], -Lz - cost, "clean", [-Lz, -cost]]);
          });
        }
      });
      return [mergeRows(rows0), mergeRows(rows1)];
    });
    return makeProblem(states.map(function (st) { return st[1]; }), out,
      states.map(function (st) { return st[0]; }));
  }

  function makeProblem(w, out, names) {
    var pb = { w: w, out: out, names: names, K: w.length };
    pb.meanReturn = function (z, r) {
      return out[z][r].reduce(function (a, o) { return a + o[0] * o[1]; }, 0);
    };
    pb.beta = function (z) { return pb.meanReturn(z, 1) - pb.meanReturn(z, 0); };
    pb.deltaQ = function () {
      var t = 0; for (var z = 0; z < pb.K; z++) t += w[z] * pb.beta(z); return t;
    };
    pb.vote = function () {
      var t = 0;
      for (var z = 0; z < pb.K; z++) {
        var b = pb.beta(z);
        t += w[z] * (b > 1e-12 ? 1 : b < -1e-12 ? -1 : 0);
      }
      return t;
    };
    pb.J = function (pi) {
      var t = 0;
      for (var z = 0; z < pb.K; z++) t += w[z] * ((1 - pi) * pb.meanReturn(z, 0) + pi * pb.meanReturn(z, 1));
      return t;
    };
    pb.deterministic = function () {
      for (var z = 0; z < pb.K; z++) for (var r = 0; r < 2; r++) {
        var seen = {};
        out[z][r].forEach(function (o) { seen[keyOf(o[1])] = 1; });
        if (Object.keys(seen).length !== 1) return false;
      }
      return true;
    };
    return pb;
  }

  /* problems.py: rescale_states(). R -> lam_z R + kappa_z per hidden state. */
  function rescaleStates(pb, lam, kappa) {
    kappa = kappa || pb.w.map(function () { return 0; });
    var out = pb.out.map(function (byR, z) {
      return byR.map(function (rows) {
        return rows.map(function (o) {
          return [o[0], lam[z] * o[1] + kappa[z], o[2], [lam[z] * o[3][0] + kappa[z], lam[z] * o[3][1]]];
        });
      });
    });
    return makeProblem(pb.w.slice(), out, pb.names.slice());
  }

  // ------------------------------------------------------------------ exact.py
  function lawProb(law, w, m, G) {
    // probability of state composition m under the law (unnormalised normalisation handled by caller)
    function shared() {
      for (var z = 0; z < w.length; z++) if (m[z] === G) return w[z];
      return 0;
    }
    function iid() {
      var lp = logFact(G);
      for (var z = 0; z < w.length; z++) {
        lp -= logFact(m[z]);
        if (m[z] > 0) {
          if (w[z] <= 0) return 0;
          lp += m[z] * Math.log(w[z]);
        }
      }
      return Math.exp(lp);
    }
    if (law === "shared") return shared();
    if (law === "iid") return iid();
    if (law.indexOf("mix:") === 0) {
      var rho = parseFloat(law.slice(4));
      return rho * shared() + (1 - rho) * iid();
    }
    throw new Error("unsupported law " + law);
  }

  function categories(pb) {
    var zs = [], rs = [], qs = [], Rs = [], seen = {};
    for (var z = 0; z < pb.K; z++) for (var r = 0; r < 2; r++) {
      pb.out[z][r].forEach(function (o) {
        var key = z + "|" + r + "|" + keyOf(o[1]);
        if (key in seen) { qs[seen[key]] += o[0]; return; }
        seen[key] = qs.length;
        zs.push(z); rs.push(r); qs.push(o[0]); Rs.push(o[1]);
      });
    }
    return { z: zs, r: rs, q: qs, R: Rs };
  }

  /* advantages of each category for one composition N (counts per category) */
  function advantages(R, N, G, est, eps) {
    var C = R.length, mu = 0, i;
    for (i = 0; i < C; i++) mu += N[i] * R[i];
    mu /= G;
    var dev = new Array(C), v = 0;
    for (i = 0; i < C; i++) { dev[i] = R[i] - mu; v += N[i] * dev[i] * dev[i]; }
    if (est === "nostd") return dev;
    if (est === "rloo") return dev.map(function (x) { return x * G / (G - 1); });
    var sd;
    if (est === "grpo") sd = Math.sqrt(v / (G - 1));
    else if (est === "grpo_pop") sd = Math.sqrt(v / G);
    else throw new Error("unsupported estimator " + est);
    var den = sd + eps;
    return dev.map(function (x) { return den > 1e-15 ? x / den : 0; });
  }

  /* exact.py: bernstein(). Returns b_0..b_G. */
  function bernstein(pb, G, law, est, eps) {
    if (eps === undefined) eps = EPS;
    est = est || "grpo";
    var cat = categories(pb), C = cat.q.length, K = pb.K;
    var b = new Float64Array(G + 1), mass = new Float64Array(G + 1);
    var lq = cat.q.map(function (q) { return Math.log(q); });
    // normaliser of the law over all state compositions (Python: q / q.sum())
    var Z = 0;
    (function enumStates(z, left, m) {
      if (z === K - 1) { m[z] = left; Z += lawProb(law, pb.w, m, G); return; }
      for (var x = left; x >= 0; x--) { m[z] = x; enumStates(z + 1, left - x, m); }
    })(0, G, new Array(K));
    var allowed = [];
    for (var i = 0; i < C; i++) allowed.push(i);
    var groups = [allowed];
    if (law === "shared") {
      // only single-state compositions have positive probability; enumerate those directly (identical result)
      groups = [];
      for (var z = 0; z < K; z++) {
        if (pb.w[z] <= 0) continue;
        groups.push(allowed.filter(function (c) { return cat.z[c] === z; }));
      }
    }
    var N = new Array(C);
    function visit() {
      var m = new Array(K), k;
      for (k = 0; k < K; k++) m[k] = 0;
      for (var c = 0; c < C; c++) m[cat.z[c]] += N[c];
      var qn = lawProb(law, pb.w, m, G) / Z;
      if (!(qn > 0)) return;
      var logw = 0;
      for (k = 0; k < K; k++) logw += logFact(m[k]);
      for (c = 0; c < C; c++) { logw -= logFact(N[c]); if (N[c] > 0) logw += N[c] * lq[c]; }
      var W = qn * Math.exp(logw);
      var A = advantages(cat.R, N, G, est, eps);
      var u = 0, kr = 0;
      for (c = 0; c < C; c++) if (cat.r[c]) { u += N[c] * A[c]; kr += N[c]; }
      b[kr] += W * u;
      mass[kr] += W;
    }
    groups.forEach(function (cats) {
      for (var c = 0; c < C; c++) N[c] = 0;
      (function rec(j, left) {
        if (j === cats.length - 1) { N[cats[j]] = left; visit(); N[cats[j]] = 0; return; }
        for (var x = left; x >= 0; x--) { N[cats[j]] = x; rec(j + 1, left - x); }
        N[cats[j]] = 0;
      })(0, G);
    });
    var res = [];
    for (var k = 0; k <= G; k++) res.push(mass[k] > 0 ? b[k] / Math.max(mass[k], 1e-300) : 0);
    return res;
  }

  function UfromB(b, pi) {
    var G = b.length - 1, t = 0;
    for (var k = 0; k <= G; k++) t += comb(G, k) * Math.pow(pi, k) * Math.pow(1 - pi, G - k) * b[k];
    return t;
  }

  function expectedUpdate(pb, pi, G, law, est, eps) {
    return UfromB(bernstein(pb, G, law, est, eps), pi);
  }

  function sign(x) { return x > 0 ? 1 : x < 0 ? -1 : 0; }

  /* exact.py: endpoint(). Limit of the mean-field flow from pi0. */
  function endpoint(b, pi0, tol) {
    if (tol === undefined) tol = 1e-10;
    var f = function (x) { return UfromB(b, x); };
    var u0 = f(pi0);
    if (Math.abs(u0) < tol) return pi0;
    var target = u0 > 0 ? 1.0 : 0.0, n = 4001, prev = pi0;
    for (var i = 1; i < n; i++) {
      var g = pi0 + (target - pi0) * i / (n - 1);
      if (sign(f(g)) !== sign(u0) && g > 1e-9 && g < 1 - 1e-9) {
        var lo = prev, hi = g;
        for (var it = 0; it < 60; it++) {
          var mid = 0.5 * (lo + hi);
          if (sign(f(mid)) === sign(u0)) lo = mid; else hi = mid;
        }
        return 0.5 * (lo + hi);
      }
      prev = g;
    }
    return u0 > 0 ? 1.0 : 0.0;
  }

  /* One concrete group: all G rollouts in hidden world z, k of them verify. Only for deterministic worlds
   * (each (world, decision) has a single return). Returns rewards, mean, Bessel std, advantages, reader sum. */
  function groupTable(pb, z, k, G, est, eps) {
    if (eps === undefined) eps = EPS;
    if (pb.out[z][0].length !== 1 || pb.out[z][1].length !== 1) return null;
    var R0 = pb.out[z][0][0][1], R1 = pb.out[z][1][0][1], rewards = [], i;
    for (i = 0; i < G; i++) rewards.push(i < k ? R1 : R0);
    var mu = rewards.reduce(function (a, x) { return a + x; }, 0) / G;
    var v = rewards.reduce(function (a, x) { return a + (x - mu) * (x - mu); }, 0);
    var sd = Math.sqrt(v / (G - 1));
    var adv = rewards.map(function (x) {
      var dev = x - mu;
      if (est === "nostd") return dev;
      var den = sd + eps;
      return den > 1e-15 ? dev / den : 0;
    });
    var u = 0;
    for (i = 0; i < k; i++) u += adv[i];
    return { rewards: rewards, verify: rewards.map(function (_, j) { return j < k; }), mean: mu, std: sd,
      adv: adv, readerSum: u };
  }

  return { EPS: EPS, verification: verification, rescaleStates: rescaleStates, bernstein: bernstein,
    UfromB: UfromB, expectedUpdate: expectedUpdate, endpoint: endpoint, groupTable: groupTable,
    categories: categories, comb: comb };
});
