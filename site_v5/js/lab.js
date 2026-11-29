/* Hidden-world laboratory. All numbers from HiddenWorld (exact enumeration); no sampling. */
(function () {
  "use strict";
  var HW = window.HiddenWorld, U = window.UI, h = U.h;
  var PRESETS = {
    paper: { p1: 0.3, L1: 0, s1: false, p2: 0.02, L2: 1, s2: true, lam: 1, c: 0.05, pi: 0.3, G: 8, law: "shared", eps: 0 },
    paper1000: { p1: 0.3, L1: 0, s1: false, p2: 0.02, L2: 1, s2: true, lam: 1000, c: 0.05, pi: 0.3, G: 8, law: "shared", eps: 0 },
    canon: { p1: 0.3, L1: 0, s1: true, p2: 0, L2: 1, s2: true, lam: 1, c: 0.05, pi: 0.3, G: 8, law: "shared", eps: 0 }
  };
  var st = Object.assign({}, PRESETS.paper), gw = 2, kSel = 3;
  var NAMES = ["No fault", "A: common fault", "B: rare fault"];
  var $ = function (id) { return document.getElementById(id); };

  // ------------------------------------------------------------ controls
  ["p1", "L1", "p2", "L2", "c", "pi"].forEach(function (id) {
    $(id).addEventListener("input", function () {
      st[id] = Number(this.value);
      if (st.p1 + st.p2 > 1) { if (id === "p1") st.p2 = 1 - st.p1; else st.p1 = 1 - st.p2; }
      update();
    });
  });
  ["s1", "s2"].forEach(function (id) { $(id).addEventListener("change", function () { st[id] = this.checked; update(); }); });
  Array.prototype.forEach.call(document.querySelectorAll("[data-seg]"), function (g) {
    var key = g.dataset.seg;
    Array.prototype.forEach.call(g.querySelectorAll("button"), function (b) {
      b.addEventListener("click", function () {
        st[key] = key === "law" ? b.dataset.v : Number(b.dataset.v);
        update();
      });
    });
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-preset]"), function (b) {
    b.addEventListener("click", function () { st = Object.assign({}, PRESETS[b.dataset.preset]); gw = 2; kSel = 3; update(); });
  });
  $("k").addEventListener("input", function () { kSel = Number(this.value); renderGroup(); });

  function syncControls() {
    $("p1").value = st.p1; $("p1o").textContent = st.p1.toFixed(2);
    $("p2").value = st.p2; $("p2o").textContent = st.p2.toFixed(3);
    $("L1").value = st.L1; $("L1o").textContent = st.L1.toFixed(1);
    $("L2").value = st.L2; $("L2o").textContent = st.L2.toFixed(1);
    $("c").value = st.c; $("co").textContent = st.c.toFixed(3);
    $("pi").value = st.pi; $("pio").textContent = st.pi.toFixed(2);
    $("s1").checked = st.s1; $("s2").checked = st.s2;
    Array.prototype.forEach.call(document.querySelectorAll("[data-seg]"), function (g) {
      var key = g.dataset.seg;
      Array.prototype.forEach.call(g.querySelectorAll("button"), function (b) {
        var v = key === "law" ? b.dataset.v : Number(b.dataset.v);
        b.setAttribute("aria-pressed", String(v === st[key]));
      });
    });
  }

  // ------------------------------------------------------------ model
  var M = {};
  function compute() {
    var base = HW.verification({ p: [st.p1, st.p2], L: [st.L1, st.L2], s: [st.s1 ? 1 : 0, st.s2 ? 1 : 0], c: st.c });
    var pb = HW.rescaleStates(base, [1, 1, st.lam]);
    var bg = HW.bernstein(pb, st.G, st.law, "grpo", st.eps), bs = HW.bernstein(pb, st.G, st.law, "nostd", st.eps);
    M = { pb: pb, bg: bg, bs: bs, Ug: HW.UfromB(bg, st.pi), Us: HW.UfromB(bs, st.pi), dq: pb.deltaQ(), vote: pb.vote(),
          eg: HW.endpoint(bg, st.pi), es: HW.endpoint(bs, st.pi) };
    // per-world contributions (shared law, deterministic worlds): w_z * sum_k Binom(k) u_z(k)
    M.contrib = [0, 1, 2].map(function (z) {
      var cg = 0, cs = 0;
      for (var k = 0; k <= st.G; k++) {
        var wk = HW.comb(st.G, k) * Math.pow(st.pi, k) * Math.pow(1 - st.pi, st.G - k);
        cg += wk * HW.groupTable(pb, z, k, st.G, "grpo", st.eps).readerSum;
        cs += wk * HW.groupTable(pb, z, k, st.G, "nostd", st.eps).readerSum;
      }
      return { g: pb.w[z] * cg, s: pb.w[z] * cs };
    });
  }

  function dirWord(x) { return Math.abs(x) < 1e-12 ? "no push" : x > 0 ? "pushes towards verifying" : "pushes towards skipping"; }

  function renderVerdicts() {
    var v = $("verdicts");
    v.innerHTML = "";
    function card(cls, lbl, big, dec, extra) {
      v.appendChild(h("div", { class: "verdict " + cls }, [h("div", { class: "lbl", text: lbl }), h("div", { class: "big", text: big }),
        h("div", { class: "dec", text: dec }), h("div", { class: "meta", text: extra })]));
    }
    card("val", "Value of verifying, ΔQ", U.fx(M.dq, 3), M.dq > 0 ? "Verifying is worth it" : M.dq < 0 ? "Skipping is better" : "Indifferent",
      "Expected reward of verify minus skip");
    card("vote", "Frequency vote, Σ w·sign(β)", U.fx(M.vote, 2), M.vote > 0 ? "Vote says verify" : M.vote < 0 ? "Vote says skip" : "Tie",
      "Ignores how much is at stake");
    card("grpo", "Standard GRPO update U(π)", U.fx(M.Ug, 3), dirWord(M.Ug), "Settles at π = " + M.eg.toFixed(2));
    card("std", "Std-free update U(π)", U.fx(M.Us, 3), dirWord(M.Us), "Settles at π = " + M.es.toFixed(2));
    var agree = (M.Ug > 0) === (M.dq > 0);
    v.setAttribute("aria-label", "GRPO " + (agree ? "agrees" : "disagrees") + " with the value of verifying");
  }

  function renderWorlds() {
    var t = $("worlds"), pb = M.pb;
    t.innerHTML = "<thead><tr><th>World</th><th class='n'>w</th><th class='n'>Reward, skip</th><th class='n'>Reward, verify</th>" +
      "<th class='n'>β</th><th class='n'><span class='key-grpo'>GRPO</span> contribution</th><th class='n'><span class='key-std'>Std-free</span> contribution</th></tr></thead>";
    var tb = h("tbody");
    for (var z = 0; z < 3; z++) {
      var b = pb.beta(z), shared = st.law === "shared";
      tb.appendChild(h("tr", {}, [
        h("td", { html: "<span class='key-world'>" + NAMES[z] + "</span>" + (z === 2 && st.lam !== 1 ? " <span class='meta'>(rewards ×" + st.lam + ")</span>" : "") }),
        h("td", { class: "n", text: pb.w[z].toFixed(3) }),
        h("td", { class: "n", text: U.f(pb.out[z][0][0][1], 3) }),
        h("td", { class: "n", text: U.f(pb.out[z][1][0][1], 3) }),
        h("td", { class: "n", text: U.fx(b, 3) + (Math.abs(b) > 1e-12 ? (b > 0 ? "  helps" : "  hurts") : "") }),
        h("td", { class: "n key-grpo", text: shared ? U.fx(M.contrib[z].g, 3) : "n/a" }),
        h("td", { class: "n key-std", text: shared ? U.fx(M.contrib[z].s, 3) : "n/a" })
      ]));
    }
    tb.appendChild(h("tr", {}, [h("td", { html: "<strong>Total</strong>" }), h("td", { class: "n", text: "1.000" }), h("td"), h("td"),
      h("td", { class: "n", text: "ΔQ " + U.fx(M.dq, 3) }), h("td", { class: "n key-grpo", text: U.fx(M.Ug, 3) }),
      h("td", { class: "n key-std", text: U.fx(M.Us, 3) })]));
    t.appendChild(tb);
    if (st.law !== "shared") {
      t.appendChild(h("caption", { class: "meta", style: "caption-side:bottom;text-align:left;padding-top:6px",
        text: "Independent worlds mix worlds inside a group, so the update does not split into per-world shares." }));
    }
  }

  function renderGroup() {
    var g = $("gw");
    g.innerHTML = "";
    NAMES.forEach(function (n, z) {
      var b = h("button", { type: "button", "aria-pressed": String(z === gw), text: n + " (w " + M.pb.w[z].toFixed(2) + ")" });
      b.addEventListener("click", function () { gw = z; renderGroup(); });
      g.appendChild(b);
    });
    kSel = Math.min(kSel, st.G);
    $("k").max = st.G; $("k").value = kSel; $("ko").textContent = kSel + " of " + st.G;
    var a = HW.groupTable(M.pb, gw, kSel, st.G, "grpo", st.eps), s = HW.groupTable(M.pb, gw, kSel, st.G, "nostd", st.eps);
    var box = $("group");
    box.innerHTML = "";
    box.className = "groupwrap";
    box.style.setProperty("--n", st.G);
    var big = Math.max.apply(null, a.rewards.map(Math.abs)) >= 100;
    function row(label, vals, fmt) {
      var r = h("div", { class: "adv-row" }, [h("span", { text: label })]);
      var sdiv = h("div", { class: "strip", style: "grid-template-columns: repeat(" + st.G + ", minmax(0, 1fr))" });
      vals.forEach(function (v, i) { sdiv.appendChild(h("div", { class: "cell" + (a.verify[i] ? " v" : "") }, [fmt(v, i)])); });
      r.appendChild(sdiv);
      box.appendChild(r);
    }
    row("Decision", a.rewards, function (_, i) { return h("span", { class: "d", text: a.verify[i] ? "verify" : "skip" }); });
    row("Reward r", a.rewards, function (v) { return U.f(v, big ? 0 : 2); });
    row("GRPO A", a.adv, function (v) { return h("span", { class: "key-grpo", text: U.f(v, 2) }); });
    row("Std-free A", s.adv, function (v) { return h("span", { class: "key-std", text: U.f(v, big ? 0 : 2) }); });
    box.appendChild(h("div", { class: "formula", html:
      "mean " + U.f(a.mean, 4) + " &nbsp; std (Bessel) " + U.f(a.std, 4) +
      " &nbsp; Σ A over verifiers: <span class='key-grpo'>GRPO " + U.fx(a.readerSum, 3) + "</span>, <span class='key-std'>std-free " +
      U.fx(s.readerSum, 3) + "</span>" + (a.std === 0 ? "<br>All rewards equal: std = 0, every advantage is 0, this group teaches nothing." : "") }));
  }

  function curve(el, b, U0, end, color, title) {
    el.innerHTML = "";
    var W = 420, H = 230, L = 58, R = 12, T = 22, B = 36, n = 101, xs = [], ys = [];
    for (var i = 0; i < n; i++) { var x = i / (n - 1); xs.push(x); ys.push(HW.UfromB(b, x)); }
    var lo = Math.min(0, Math.min.apply(null, ys)), hi = Math.max(0, Math.max.apply(null, ys));
    if (hi - lo < 1e-12) { hi = 1; lo = -1; }
    var pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
    var X = function (x) { return L + x * (W - L - R); }, Y = function (y) { return T + (hi - y) / (hi - lo) * (H - T - B); };
    var s = U.svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": title + ": U at current pi " + U.fx(U0, 3) + ", settles at " + end.toFixed(2) });
    U.text(s, L, 14, title, { "font-weight": "600", fill: color });
    var g = U.svg("g", { class: "grid" }, s);
    [0, 0.25, 0.5, 0.75, 1].forEach(function (x) {
      U.svg("line", { x1: X(x), x2: X(x), y1: T, y2: H - B }, g);
      U.text(s, X(x), H - B + 16, x.toFixed(2), { "text-anchor": "middle" });
    });
    [lo + pad, 0, hi - pad].forEach(function (y) {
      if (Math.abs(y) < 1e-12 && y !== 0) return;
      U.text(s, L - 6, Y(y) + 4, U.fx(y, Math.abs(hi) >= 100 ? 0 : 2), { "text-anchor": "end" });
    });
    U.svg("line", { class: "zero", x1: L, x2: W - R, y1: Y(0), y2: Y(0) }, s);
    U.svg("polyline", { points: xs.map(function (x, i) { return X(x).toFixed(1) + "," + Y(ys[i]).toFixed(1); }).join(" "),
      fill: "none", stroke: color, "stroke-width": 2 }, s);
    U.svg("circle", { cx: X(st.pi), cy: Y(U0), r: 5, fill: "#fff", stroke: color, "stroke-width": 2 }, s);
    U.svg("rect", { x: X(end) - 4, y: Y(HW.UfromB(b, end)) - 4, width: 8, height: 8, fill: color }, s);
    U.text(s, (L + W - R) / 2, H - 4, "verify probability π", { "text-anchor": "middle" });
    el.appendChild(s);
    el.appendChild(h("figcaption", { text: "U(" + st.pi.toFixed(2) + ") = " + U.fx(U0, 3) + "; from π = " + st.pi.toFixed(2) +
      " training settles at π = " + end.toFixed(2) + ". G = " + st.G + ", " + (st.law === "shared" ? "shared" : "independent") + " worlds." }));
  }

  function update() {
    syncControls();
    compute();
    renderVerdicts();
    renderWorlds();
    renderGroup();
    curve($("cv-grpo"), M.bg, M.Ug, M.eg, "var(--grpo)", "Standard GRPO");
    curve($("cv-std"), M.bs, M.Us, M.es, "var(--stdfree)", "Std-free");
  }
  update();
})();
