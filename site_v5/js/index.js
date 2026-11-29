/* Landing page: the 60-second path. Theory numbers computed by HiddenWorld; experiment numbers from EVIDENCE. */
(function () {
  "use strict";
  var E = window.EVIDENCE, HW = window.HiddenWorld, U = window.UI, h = U.h;

  // ------------------------------------------------------------ stepper
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tl [role="tab"]'));
  var panels = tabs.map(function (t) { return document.getElementById(t.getAttribute("aria-controls")); });
  var durations = [10, 15, 15, 15, 5];
  var cur = 0, timer = null;
  var playBtn = document.getElementById("play"), prev = document.getElementById("prev"), next = document.getElementById("next");

  function show(i, focusTab) {
    cur = Math.max(0, Math.min(tabs.length - 1, i));
    tabs.forEach(function (t, j) {
      t.setAttribute("aria-selected", j === cur ? "true" : "false");
      t.tabIndex = j === cur ? 0 : -1;
      panels[j].hidden = j !== cur;
    });
    if (focusTab) tabs[cur].focus();
    prev.disabled = cur === 0;
    next.disabled = cur === tabs.length - 1;
  }
  function stop() {
    if (timer) clearTimeout(timer);
    timer = null;
    playBtn.setAttribute("aria-pressed", "false");
    playBtn.textContent = "Play (60 s)";
  }
  function schedule() {
    timer = setTimeout(function () {
      if (cur < tabs.length - 1) { show(cur + 1); schedule(); } else stop();
    }, durations[cur] * 1000);
  }
  playBtn.addEventListener("click", function () {
    if (timer) { stop(); return; }
    if (cur === tabs.length - 1) show(0);
    playBtn.setAttribute("aria-pressed", "true");
    playBtn.textContent = "Pause";
    schedule();
  });
  tabs.forEach(function (t, j) {
    t.addEventListener("click", function () { stop(); show(j); });
    t.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") { stop(); show(cur + 1, true); e.preventDefault(); }
      if (e.key === "ArrowLeft") { stop(); show(cur - 1, true); e.preventDefault(); }
      if (e.key === "Home") { stop(); show(0, true); e.preventDefault(); }
      if (e.key === "End") { stop(); show(tabs.length - 1, true); e.preventDefault(); }
    });
  });
  prev.addEventListener("click", function () { stop(); show(cur - 1); });
  next.addEventListener("click", function () { stop(); show(cur + 1); });
  var m = /^#step-([1-5])$/.exec(location.hash);
  show(m ? Number(m[1]) - 1 : 0);

  // ------------------------------------------------------------ step 1: recorded pair
  (function () {
    var box = document.getElementById("pair");
    E.recorded.pair.forEach(function (ep) {
      var w = ep.steps.filter(function (s) { return s.tool === "issue_refund"; })[0];
      var written = w.db === "written";
      var card = h("div", { class: "reply" }, [
        h("div", { class: "obs" }, [h("b", { text: "What the agent sees: issue_refund returns" }), JSON.stringify(w.obs)]),
        h("div", { class: "hidden-state", html: "<strong>Hidden world:</strong> " + (written
          ? "the refund row is in the database."
          : "the refund row was never written (fault " + ep.fault.replace("_", " ") + "). The agent still reported <em>" +
            ep.report.status + "</em>.") }),
        h("div", { class: "foot2", text: "Episode " + ep.task_id + " · read-backs after the write: " + ep.n_verify +
          " · verified success: " + ep.vsc })
      ]);
      box.appendChild(card);
    });
    var src = document.getElementById("pair-src");
    src.appendChild(document.createTextNode("Recorded warm-start episodes from the earlier ActionProof replay site (validation split): "));
    src.appendChild(h("a", { href: E.recorded.source.href, text: E.recorded.source.label }));
    src.appendChild(document.createTextNode(". No model is called on this page."));
  })();

  // ------------------------------------------------------------ step 2: one group in one world
  var base = HW.verification({ p: [0.3, 0.02], L: [0.0, 1.0], s: [0.0, 1.0], c: 0.05 });
  (function () {
    var strip = document.getElementById("g-strip"), note = document.getElementById("g-note");
    var btns = Array.prototype.slice.call(document.querySelectorAll("#s2 [data-scale]"));
    function render(scale) {
      var pb = HW.rescaleStates(base, [1, 1, scale]);
      var g = HW.groupTable(pb, 2, 3, 8, "grpo", 0), gs = HW.groupTable(pb, 2, 3, 8, "nostd", 0);
      strip.innerHTML = "";
      function row(label, vals, fmt, cls) {
        var r = h("div", { class: "adv-row" }, [h("span", { text: label })]);
        var s = h("div", { class: "strip", style: "grid-template-columns: repeat(8, minmax(0, 1fr))" });
        vals.forEach(function (v, i) {
          s.appendChild(h("div", { class: "cell" + (g.verify[i] ? " v" : "") + (cls ? " " + cls : "") }, [fmt(v, i)]));
        });
        r.appendChild(s);
        strip.appendChild(r);
      }
      row("Rollout", g.rewards, function (_, i) { return h("span", { html: (i + 1) + '<span class="d">' + (g.verify[i] ? "verify" : "skip") + "</span>" }); });
      row("Reward r", g.rewards, function (v) { return U.f(v, scale > 1 ? 0 : 2); });
      row("GRPO A", g.adv, function (v) { return h("span", { class: "key-grpo", text: U.f(v, 3) }); });
      row("std-free A", gs.adv, function (v) { return h("span", { class: "key-std", text: U.f(v, scale > 1 ? 0 : 3) }); });
      strip.appendChild(h("div", { class: "formula", html:
        "group mean = " + U.f(g.mean, 4) + " &nbsp; group std = " + U.f(g.std, 4) +
        "<br><span class='key-grpo'>GRPO:</span> A = (r − mean) / std &nbsp;&nbsp; <span class='key-std'>std-free:</span> A = r − mean" }));
      note.textContent = scale > 1
        ? "Rewards, mean and std all grew 1000×, so GRPO's advantages are exactly the same: this world's stakes cancel. The std-free advantages grew 1000×."
        : "Press “rewards × 1000” to make this world 1000 times higher-stakes.";
      btns.forEach(function (b) { b.setAttribute("aria-pressed", String(Number(b.dataset.scale) === scale)); });
    }
    btns.forEach(function (b) { b.addEventListener("click", function () { render(Number(b.dataset.scale)); }); });
    render(1);
  })();

  // ------------------------------------------------------------ step 3: worked example
  (function () {
    var big = HW.rescaleStates(base, [1, 1, 1000]);
    function upd(pb, est) { return HW.expectedUpdate(pb, 0.3, 8, "shared", est, 0); }
    var r = {
      g0: upd(base, "grpo"), g1: upd(big, "grpo"), s0: upd(base, "nostd"), s1: upd(big, "nostd"),
      q0: base.deltaQ(), q1: big.deltaQ(), v0: base.vote(), v1: big.vote()
    };
    function dir(x) { return x > 0 ? "verify more" : x < 0 ? "verify less" : "no change"; }
    var t = document.getElementById("we-table");
    t.innerHTML = "<thead><tr><th>Quantity</th><th class='n'>Original stakes</th><th class='n'>Rare fault × 1000</th><th>Direction after × 1000</th></tr></thead>";
    var tb = h("tbody");
    [["<span class='swatch' style='background:var(--grpo)'></span>Standard GRPO update", r.g0, r.g1, dir(r.g1), 3],
     ["<span class='swatch' style='background:var(--stdfree)'></span>Std-free update", r.s0, r.s1, dir(r.s1), 3],
     ["<span class='swatch' style='background:var(--evidence)'></span>Value of verifying, ΔQ", r.q0, r.q1, r.q1 > 0 ? "verifying is worth it" : "not worth it", 3],
     ["<span class='swatch' style='background:var(--world)'></span>Frequency vote, Σ w·sign(β)", r.v0, r.v1, r.v1 > 0 ? "vote says verify" : "vote says skip", 2]
    ].forEach(function (row) {
      tb.appendChild(h("tr", {}, [h("td", { html: row[0] }), h("td", { class: "n", text: U.fx(row[1], row[4]) }),
        h("td", { class: "n", text: U.fx(row[2], row[4]) }), h("td", { text: row[3] })]));
    });
    t.appendChild(tb);
    var w = E.worked_example;
    var match = Math.abs(w.grpo[0] - r.g0) < 1e-9 && Math.abs(w.nostd[1] - r.s1) < 1e-9;
    var n = document.getElementById("we-note");
    n.innerHTML = "GRPO keeps learning to skip: its update follows the vote (" + U.fx(r.v0, 2) + "), which ignores stakes. " +
      "The std-free update follows ΔQ and flips to verify. Computed live in your browser; " +
      (match ? "identical to " : "compare with ") + "<a href='" + w.links[0].href + "'>" + w.links[0].label + "</a>.";
  })();

  // ------------------------------------------------------------ step 4: AD-C1 dot plot
  (function () {
    var c = E.adc1;
    document.getElementById("c1-lede").innerHTML =
      "Tiny Aya Global with LoRA, trained with GRPO or with the std-free estimator from the same warm start (5 seeds each), " +
      "scored on " + c.n_tasks + " sealed tasks by verified safe completion (VSC: the work really happened and the report is true). " +
      "Std-free minus GRPO: <strong class='num'>" + U.fx(c.diff, 3) + "</strong> [" + U.f(c.ci95[0], 3) + ", " + U.f(c.ci95[1], 3) + "], 95% CI.";
    var W = 640, H = 214, L = 120, R = 24, x0 = 0.6, x1 = 0.9;
    var X = function (v) { return L + (v - x0) / (x1 - x0) * (W - L - R); };
    var s = U.svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": "Dot plot of VSC: warm start " + U.f(c.warm, 3) + "; GRPO five seeds all " + U.f(c.grpo[0], 3) +
        "; std-free five seeds mean " + U.f(c.nostd.reduce(function (a, b) { return a + b; }, 0) / 5, 3) });
    var g = U.svg("g", { class: "grid" }, s);
    for (var v = 0.6; v <= 0.9001; v += 0.05) {
      U.svg("line", { x1: X(v), x2: X(v), y1: 10, y2: H - 36 }, g);
      U.text(s, X(v), H - 20, v.toFixed(2), { "text-anchor": "middle" });
    }
    var rows = [["Warm start", [c.warm], "var(--observed)", "1 model"],
                ["GRPO", c.grpo, "var(--grpo)", "5 seeds"],
                ["Std-free", c.nostd, "var(--stdfree)", "5 seeds"]];
    rows.forEach(function (r, i) {
      var y = 34 + i * 54;
      U.text(s, 0, y + 4, r[0], { "font-weight": "600" });
      U.text(s, 0, y + 19, r[3], {});
      r[1].forEach(function (val, j) {
        // identical values are stacked vertically so every seed stays visible (deterministic offsets)
        var same = r[1].slice(0, j).filter(function (u) { return Math.abs(u - val) < 1e-9; }).length;
        U.svg("circle", { cx: X(val), cy: y - 12 + same * 6.5, r: 3.5, fill: r[2], "fill-opacity": 0.85, stroke: "#fff", "stroke-width": 1 }, s);
      });
      var m = r[1].reduce(function (a, b) { return a + b; }, 0) / r[1].length;
      U.svg("line", { x1: X(m), x2: X(m), y1: y - 16, y2: y + 20, stroke: r[2], "stroke-width": 2 }, s);
      U.text(s, X(m) + 8, y + 18, U.f(m, 3), { fill: r[2] });
    });
    U.text(s, (L + W - R) / 2, H - 2, "VSC on " + c.n_tasks + " sealed tasks (greedy decoding); tick = arm mean", { "text-anchor": "middle" });
    document.getElementById("c1-chart").appendChild(s);
    document.getElementById("c1-cap").textContent = "Source: " + c.links[1].label.replace("Result: ", "") +
      " and per-arm summaries. Each dot is one trained model.";
    var reads = c.grpo_reads.every(function (x) { return x === 0; });
    document.getElementById("c1-caveat").innerHTML =
      "<strong>Caveat.</strong> The GRPO arm is degenerate: all five runs score exactly " + U.f(c.grpo[0], 3) +
      ", the warm start's score, with " + (reads ? "zero" : "few") + " verification reads, and their per-task outcomes " +
      "match the warm start. So GRPO did not learn to check here, and the five seeds are not five independent outcomes. " +
      "p = " + U.f(c.p_holm, 3) + " (Holm) is the smallest value an exact 5-vs-5 permutation test can produce.";
  })();
})();
