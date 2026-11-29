/* Shared helpers: SVG construction and number formatting. No randomness. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  function svg(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    var style = "";
    for (var k in attrs) {
      if (attrs[k] === undefined || attrs[k] === null) continue;
      // CSS custom properties are applied through style so every browser resolves them
      if ((k === "fill" || k === "stroke") && String(attrs[k]).indexOf("var(") === 0) style += k + ":" + attrs[k] + ";";
      else e.setAttribute(k, attrs[k]);
    }
    if (style) e.setAttribute("style", style);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, str, attrs) {
    var t = svg("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function h(tag, attrs, children) {
    var e = document.createElement(tag);
    attrs = attrs || {};
    for (var k in attrs) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "html") e.innerHTML = attrs[k];
      else if (k === "class") e.className = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    (children || []).forEach(function (c) { if (c) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function fx(x, d) {
    if (d === undefined) d = 3;
    if (!isFinite(x)) return String(x);
    var s = Math.abs(x) >= 1000 ? x.toFixed(0) : x.toFixed(d);
    if (/^-0\.?0*$/.test(s)) s = s.slice(1);
    return (x > 0 && Number(s) !== 0 ? "+" : "") + s;
  }
  function f(x, d) { return Number(x).toFixed(d === undefined ? 3 : d); }
  function pct(x) { return (100 * x).toFixed(1) + "%"; }
  window.UI = { svg: svg, text: text, h: h, fx: fx, f: f, pct: pct };
})();

// Hugging Face shows Spaces inside an iframe; GitHub and HF pages refuse to load in a frame, so external links open in a new tab.
document.addEventListener('click',function(e){var a=e.target.closest&&e.target.closest('a[href]');if(a&&/^https?:/i.test(a.href)&&a.host!==location.host){a.target='_blank';a.rel='noopener';}},true);
