/* Evidence explorer: renders window.EVIDENCE (built from result files by site_v5/build_data.py). */
(function () {
  "use strict";
  var E = window.EVIDENCE, U = window.UI, h = U.h;
  var $ = function (id) { return document.getElementById(id); };
  function mean(a) { return a.reduce(function (s, x) { return s + x; }, 0) / a.length; }
  function links(id, ls) {
    var ul = $(id);
    ls.forEach(function (l) { ul.appendChild(h("li", {}, [h("a", { href: l.href, text: l.label })])); });
  }
  function nums(id, items) {
    var box = $(id);
    items.forEach(function (it) { box.appendChild(h("div", {}, [h("b", { text: it[0] }), it[1]])); });
  }
  function table(id, head, rows) {
    var t = $(id);
    var tr = h("tr");
    head.forEach(function (c) { tr.appendChild(h("th", { class: c.n ? "n" : "", text: c.t })); });
    t.appendChild(h("thead", {}, [tr]));
    var tb = h("tbody");
    rows.forEach(function (r) {
      var row = h("tr");
      r.forEach(function (c, i) {
        var td = h("td", { class: head[i].n ? "n" : "" });
        if (c && c.nodeType) td.appendChild(c); else td.innerHTML = c;
        row.appendChild(td);
      });
      tb.appendChild(row);
    });
    t.appendChild(tb);
  }
  function status(s) {
    var cls = s === "supported" ? "supported" : "unsupported";
    return h("span", { class: "status " + cls, text: s });
  }

  // ------------------------------------------------------------ TH1
  (function () {
    var t = E.th1;
    $("th1-status").textContent = t.n_supported + " of " + t.n_hyp + " hypotheses supported";
    $("th1-kind").textContent = t.status + " " + t.kind;
    nums("th1-nums", [[String(t.cells), "held-out cells, all completed"],
      [t.decided_k + "/" + t.decided_n, "decided cells where the theory predicted GRPO's decision (H2)"],
      [t.n_supported + " of " + t.n_hyp, "registered hypotheses supported"]]);
    table("th1-table", [{ t: "" }, { t: "Hypothesis" }, { t: "Result" }, { t: "Status" }],
      t.hypotheses.map(function (x) {
        var res = x.detail;
        if (x.id === "H6") res += ". A post hoc diagnosis (not registered) is in the H6 file below.";
        return ["<span class='num'>" + x.id + "</span>", x.name, res, status(x.status)];
      }));
    links("th1-links", t.links);
  })();

  // ------------------------------------------------------------ AD-C1
  (function () {
    var c = E.adc1;
    $("adc1-lede").innerHTML = "Tiny Aya Global (3.35B, LoRA) trained from one warm start with standard GRPO or the std-free " +
      "estimator, 5 seeds each, at verification cost 0.05. Scored once on " + c.n_tasks + " sealed tasks (" + c.n_faulted +
      " with a hidden fault) by verified safe completion (VSC), greedy decoding.";
    nums("adc1-nums", [[U.f(c.warm, 3), "warm start VSC"], [U.f(mean(c.grpo), 3), "GRPO, mean of 5"],
      [U.f(mean(c.nostd), 3), "std-free, mean of 5"],
      [U.fx(c.diff, 3), "std-free − GRPO, 95% CI [" + U.f(c.ci95[0], 3) + ", " + U.f(c.ci95[1], 3) + "]"]]);
    $("adc1-caveat").innerHTML = "<strong>Degenerate GRPO arm.</strong> All five GRPO runs score " + U.f(c.grpo[0], 3) +
      " with " + U.f(mean(c.grpo_reads), 2) + " reads per episode, and their per-task outcomes match the warm start's. GRPO did not " +
      "learn to verify here; the five seeds are not five independent outcomes. <strong>p = " + U.f(c.p_holm, 3) +
      "</strong> (Holm-adjusted, one-sided permutation test p = " + U.f(c.p_perm, 4) + ") is the floor of an exact " +
      "5-vs-5 test: 252 assignments. Std-free beat GRPO in " + c.n_positive + " of 5 seed pairs. " +
      "Two-level 95% interval: [" + U.f(c.ci95_two_level[0], 3) + ", " + U.f(c.ci95_two_level[1], 3) + "].";
    var rows = [["Warm start", "–", U.f(c.warm, 3), U.f(c.warm_reads, 2)]];
    c.grpo.forEach(function (v, i) { rows.push(["<span class='key-grpo'>GRPO</span>", String(i), U.f(v, 3), U.f(c.grpo_reads[i], 2)]); });
    c.nostd.forEach(function (v, i) { rows.push(["<span class='key-std'>Std-free</span>", String(i), U.f(v, 3), U.f(c.nostd_reads[i], 2)]); });
    table("adc1-table", [{ t: "Arm" }, { t: "Seed", n: 1 }, { t: "VSC", n: 1 }, { t: "Reads / episode", n: 1 }], rows);
    links("adc1-links", c.links);
  })();

  // ------------------------------------------------------------ AD-C2
  (function () {
    var c = E.adc2, a = c.arms;
    $("adc2-lede").innerHTML = "Same recipe, retrained at verification cost 0.01 and 0 (the 0.05 models are AD-C1's seed 0). " +
      "Greedy verification reads per episode on " + c.n_tasks + " new sealed tasks. One training seed per arm.";
    var costs = [0.05, 0.01, 0];
    var series = [
      { name: "GRPO", color: "var(--grpo)", pts: [a.grpo_c005, a.grpo_c001, a.grpo_c000] },
      { name: "Std-free", color: "var(--stdfree)", pts: [a.nostd_c005, a.nostd_c001, null] }
    ];
    var W = 460, H = 280, L = 46, R = 96, T = 24, B = 66, ymax = 3;
    var X = function (i) { return L + i * (W - L - R) / 2; }, Y = function (v) { return T + (ymax - v) / ymax * (H - T - B); };
    var s = U.svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": "Reads per episode by training cost. GRPO: " + series[0].pts.map(function (p) { return U.f(p.reads, 2); }).join(", ") +
        ". Std-free: " + U.f(a.nostd_c005.reads, 2) + ", " + U.f(a.nostd_c001.reads, 2) + ", not run at cost 0." });
    var g = U.svg("g", { class: "grid" }, s);
    [0, 1, 2, 3].forEach(function (v) { U.svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v) }, g); U.text(s, L - 8, Y(v) + 4, String(v), { "text-anchor": "end" }); });
    costs.forEach(function (cc, i) { U.text(s, X(i), H - B + 38, "c = " + cc, { "text-anchor": "middle" }); });
    U.text(s, (L + W - R) / 2, H - 6, "verification cost during training", { "text-anchor": "middle" });
    U.text(s, 4, 10, "reads / episode", {});
    series.forEach(function (se, j) {
      var pts = se.pts.map(function (p, i) { return p ? [X(i), Y(p.reads), p.reads] : null; }).filter(Boolean);
      U.svg("polyline", { points: pts.map(function (p) { return p[0] + "," + p[1]; }).join(" "), fill: "none", stroke: se.color, "stroke-width": 2 }, s);
      pts.forEach(function (p) {
        U.svg("circle", { cx: p[0], cy: p[1], r: 5, fill: se.color }, s);
        U.text(s, p[0] + (j === 0 && p[2] > 0 ? -10 : 8), p[1] + (j === 0 ? (p[2] > 0 ? 4 : 18) : 18), U.f(p[2], 2), { fill: se.color, "text-anchor": j === 0 && p[2] > 0 ? "end" : "start" });
      });
      // legend (top right, outside the plotting area)
      U.svg("line", { x1: W - R + 12, x2: W - R + 30, y1: T + 10 + j * 20, y2: T + 10 + j * 20, stroke: se.color, "stroke-width": 2 }, s);
      U.text(s, W - R + 36, T + 14 + j * 20, se.name, { fill: se.color, "font-weight": "600" });
    });
    $("adc2-chart").appendChild(s);
    $("adc2-cap").textContent = "Each point is one trained model (1 seed). Std-free was not trained at cost 0 in this test.";
    var rows = [];
    [["grpo_c005", "GRPO"], ["grpo_c001", "GRPO"], ["grpo_c000", "GRPO"], ["nostd_c005", "Std-free"], ["nostd_c001", "Std-free"]].forEach(function (k) {
      var r = a[k[0]];
      rows.push(["<span class='" + (k[1] === "GRPO" ? "key-grpo" : "key-std") + "'>" + k[1] + "</span>", U.f(r.cost, 2), U.f(r.reads, 2), U.f(r.vsc, 3)]);
    });
    table("adc2-table", [{ t: "Estimator" }, { t: "Cost c", n: 1 }, { t: "Reads / ep.", n: 1 }, { t: "VSC", n: 1 }], rows);
    $("adc2-caveat").innerHTML = "<strong>D1</strong> (registered): VSC of std-free minus GRPO at c = 0.01 = <strong class='num'>" +
      U.fx(c.d1[0], 3) + "</strong> [" + U.f(c.d1[1], 3) + ", " + U.f(c.d1[2], 3) + "], paired task bootstrap. " +
      "<strong>Caveat.</strong> " + c.status + " GRPO's zero reads at 0.01 alone cannot separate cost-blindness from not moving; " +
      "the cost-0 run shows the same recipe can learn to read. This split differs from AD-C1's, so the VSC values are not comparable across the two.";
    links("adc2-links", c.links);
  })();

  // ------------------------------------------------------------ P4
  (function () {
    var p = E.p4;
    $("p4-lede").innerHTML = "Two supervised warm starts for the same agent: <em>Dw</em> (the original demonstrations) and " +
      "<em>Dw_aug</em> (demonstrations with randomised tool surfaces and composed workflows). VSC on held-out tools and " +
      "workflows; each task scored as the mean of 4 sampled episodes, averaged over 3 seeds.";
    function row(name, x) {
      return [name, String(x.n_tasks), U.f(x.Dw, 3), U.f(x.Dwaug, 3),
        U.fx(x.delta, 3) + " <span class='meta'>[" + U.f(x.ci95[0], 3) + ", " + U.f(x.ci95[1], 3) + "]</span>"];
    }
    table("p4-table", [{ t: "Held-out split" }, { t: "Tasks", n: 1 }, { t: "Dw", n: 1 }, { t: "Dw_aug", n: 1 }, { t: "Difference, 95% CI", n: 1 }],
      [row("Renamed tools", p.h1), row("Unseen workflow", p.h2)]);
    links("p4-links", p.links);
  })();

  links("p6-links", E.p6.links);
})();
