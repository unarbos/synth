/* Synth network skill chart. Reads skill.json (same origin). All times UTC. No third-party code. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var POTN = { "1h": "1h", "24h_crypto": "24h crypto", "24h_eq": "24h equity" };
  var D = null;

  function $(id) { return document.getElementById(id); }
  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function tms(s) { // "2026-11-30T12:00Z" -> ms
    var m = /^(\d+)-(\d+)-(\d+)T(\d+):(\d+)Z$/.exec(s);
    return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]);
  }
  function two(n) { return (n < 10 ? "0" : "") + n; }
  function dmon(ms) { var d = new Date(ms); return d.getUTCDate() + " " + MON[d.getUTCMonth()]; }
  function hm(ms) { var d = new Date(ms); return two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()); }
  function pct(v, dp) {
    if (v === null || v === undefined) return "n/a";
    var x = v * 100, s = Math.abs(x).toFixed(dp === undefined ? 2 : dp);
    if (Math.abs(x) < 0.005 && dp === undefined) return "0.00%";
    return (x < 0 ? "\u2212" : "+") + s + "%";
  }
  function nice(lo, hi) {
    var span = hi - lo, steps = [0.01, 0.02, 0.05, 0.1], st = 0.01;
    for (var i = 0; i < steps.length; i++) { st = steps[i]; if (span / st <= 7) break; }
    var a = Math.floor(lo / st) * st, b = Math.ceil(hi / st) * st, t = [];
    for (var v = a; v <= b + 1e-9; v += st) t.push(Math.round(v * 1000) / 1000);
    return { lo: a, hi: b, ticks: t };
  }

  function start() {
    fetch("skill.json", { cache: "no-cache" }).then(function (r) {
      if (!r.ok) throw new Error("http " + r.status);
      return r.json();
    }).then(function (j) { D = j; build(); }).catch(function () {
      $("readout").innerHTML = '<p class="err">the data file could not be loaded. try again shortly.</p>';
    });
  }

  function build() {
    var B = D.blocks || [];
    var fin = B.filter(function (b) { return b.status === "final"; });
    var prov = B.filter(function (b) { return b.status !== "final"; });
    readout(fin);
    legend(fin, prov);
    table(B);
    $("note").textContent = noteText(fin, prov);
    $("foot").textContent = "data as of " + dmon(tms(D.data_as_of_utc)) + " " + hm(tms(D.data_as_of_utc)) + " utc; " +
      "refreshed about every two hours; the latest final block is " + dmon(tms(D.latest_final_utc)) + " " + hm(tms(D.latest_final_utc)) + " utc.";
    draw();
    var t = null;
    window.addEventListener("resize", function () { clearTimeout(t); t = setTimeout(draw, 80); });
  }

  function noteText(fin, prov) {
    var s = "a block counts as final once the scorer has closed it.";
    if (prov.length) s += " hollow points are complete blocks that are not final yet; they are left out of the mean.";
    if (D.omitted_incomplete_blocks > 0) {
      s += " " + D.omitted_incomplete_blocks + " newer block" + (D.omitted_incomplete_blocks === 1 ? " is" : "s are") + " still filling in and " + (D.omitted_incomplete_blocks === 1 ? "is" : "are") + " not shown.";
    }
    if (D.mixture_first_block_utc) {
      s += " the vertical line is the first block that all three pots scored with the 2.0 mixture (released 1 Dec); earlier blocks were paid with the 1.x blend.";
    }
    return s;
  }

  function readout(fin) {
    var r = $("readout");
    if (!fin.length) { r.innerHTML = '<p class="err">no final blocks yet.</p>'; return; }
    var L = fin[fin.length - 1];
    var seven = L.roll_blocks >= D.roll_target_blocks;
    var w = tms(L.start_utc);
    r.innerHTML = "";
    function stat(cls, lab, num, when) {
      var d = document.createElement("div"); d.className = "stat " + cls;
      var a = document.createElement("p"); a.className = "lab"; a.textContent = lab;
      var b = document.createElement("div"); b.className = "num"; b.textContent = num;
      d.appendChild(a); d.appendChild(b);
      if (when) { var c = document.createElement("div"); c.className = "when"; c.textContent = when; d.appendChild(c); }
      r.appendChild(d);
    }
    var when = "latest final block, " + dmon(w) + " " + hm(w) + " utc";
    stat("", "network skill", pct(L.slp), when);
    stat("sub", "scoring blend as paid", pct(L.paid), when);
    stat("sub", seven ? "7-day mean (14 blocks)" : "mean of final blocks so far", pct(L.roll),
      seven ? "network, last 14 final blocks" : "network, " + L.roll_blocks + " final blocks (becomes the 7-day mean at 14)");
  }

  function legend(fin, prov) {
    var g = $("legend"); g.innerHTML = "";
    function item(drawFn, text) {
      var s = document.createElement("span");
      var v = document.createElementNS(NS, "svg"); v.setAttribute("viewBox", "0 0 28 12");
      drawFn(v); s.appendChild(v);
      s.appendChild(document.createTextNode(text)); g.appendChild(s);
    }
    item(function (v) { el("line", { x1: 0, x2: 28, y1: 6, y2: 6, "class": "net" }, v); el("circle", { cx: 14, cy: 6, r: 3.2, "class": "dot-net" }, v); }, "network (house plus all miners, stacked)");
    item(function (v) { el("line", { x1: 0, x2: 28, y1: 6, y2: 6, "class": "paid" }, v); el("circle", { cx: 14, cy: 6, r: 3, "class": "dot-paid" }, v); }, "scoring blend as paid (1.x, then 2.0 mixture)");
    item(function (v) { el("line", { x1: 0, x2: 28, y1: 6, y2: 6, "class": "mean" }, v); },
      (fin.length && fin[fin.length - 1].roll_blocks >= D.roll_target_blocks) ? "7-day mean, network" : "mean of final blocks, network");
    if (prov.length) item(function (v) { el("circle", { cx: 14, cy: 6, r: 3.4, "class": "prov-net" }, v); }, "not final yet");
  }

  function draw() {
    var B = D.blocks || [], svg = $("svg");
    var W = Math.max(320, Math.round($("stage").clientWidth));
    var H = Math.round(Math.max(300, Math.min(520, W * 0.5)));
    var m = { l: 52, r: 18, t: 28, b: 38 };
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    while (svg.childNodes.length > 1) svg.removeChild(svg.lastChild); // keep <title>
    if (!B.length) return;

    var ts = B.map(function (b) { return tms(b.start_utc); });
    var HALF = 12 * 3600 * 1000;
    var x0 = Math.min.apply(null, ts) - HALF * 0.6, x1 = Math.max.apply(null, ts) + HALF * 0.6;
    var vals = [0];
    B.forEach(function (b) { [b.slp, b.paid, b.roll].forEach(function (v) { if (v !== null && v !== undefined) vals.push(v); }); });
    var yy = nice(Math.min.apply(null, vals) - 0.005, Math.max.apply(null, vals) + 0.005);
    function X(t) { return m.l + (t - x0) / (x1 - x0) * (W - m.l - m.r); }
    function Y(v) { return m.t + (yy.hi - v) / (yy.hi - yy.lo) * (H - m.t - m.b); }

    // grid + y labels
    yy.ticks.forEach(function (v) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), "class": "grid" }, svg);
      var t = el("text", { x: m.l - 10, y: Y(v) + 4, "text-anchor": "end" }, svg);
      t.textContent = v === 0 ? "0" : pct(v, 0);
    });
    // x ticks: each 00:00 utc, thinned to fit
    var days = [], d0 = new Date(x0); d0 = Date.UTC(d0.getUTCFullYear(), d0.getUTCMonth(), d0.getUTCDate());
    for (var d = d0; d <= x1; d += 86400000) if (d >= x0) days.push(d);
    var every = (W - m.l - m.r) / Math.max(1, days.length) < 56 ? 2 : 1;
    days.forEach(function (d, i) {
      el("line", { x1: X(d), x2: X(d), y1: H - m.b, y2: H - m.b + 5, "class": "axis" }, svg);
      if (i % every === 0) {
        var t = el("text", { x: X(d), y: H - m.b + 20, "text-anchor": "middle" }, svg);
        t.textContent = dmon(d);
      }
    });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, "class": "axis" }, svg);
    var xl = el("text", { x: m.l, y: H - 4, "text-anchor": "start" }, svg); xl.textContent = "block start, utc";

    // zero line
    el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), "class": "zero" }, svg);

    // 2.0 marker
    if (D.mixture_first_block_utc) {
      var mx = X(tms(D.mixture_first_block_utc));
      if (mx > m.l && mx < W - m.r) {
        el("line", { x1: mx, x2: mx, y1: m.t - 6, y2: H - m.b, "class": "mix" }, svg);
        var flip = mx + 200 > W - m.r;
        var ml = el("text", { x: flip ? mx - 6 : mx + 6, y: m.t + 4, "text-anchor": flip ? "end" : "start", "class": "mixlab" }, svg);
        ml.textContent = "2.0 mixture scoring from this block";
      }
    }

    function path(rows, key, cls) {
      var pts = rows.filter(function (b) { return b[key] !== null && b[key] !== undefined; });
      if (pts.length < 2) return pts;
      var dstr = pts.map(function (b, i) { return (i ? "L" : "M") + X(tms(b.start_utc)).toFixed(1) + " " + Y(b[key]).toFixed(1); }).join(" ");
      el("path", { d: dstr, "class": cls }, svg);
      return pts;
    }
    var fin = B.filter(function (b) { return b.status === "final"; });
    var prov = B.filter(function (b) { return b.status !== "final"; });
    path(fin, "roll", "mean");
    var pp = path(fin, "paid", "paid");
    path(fin, "slp", "net");
    pp.forEach(function (b) { el("circle", { cx: X(tms(b.start_utc)), cy: Y(b.paid), r: 3, "class": "dot-paid" }, svg); });
    fin.forEach(function (b) { el("circle", { cx: X(tms(b.start_utc)), cy: Y(b.slp), r: 3.4, "class": "dot-net" }, svg); });

    // provisional: dashed link from the last final point, hollow markers
    var last = fin[fin.length - 1];
    prov.forEach(function (b, i) {
      var from = i === 0 ? last : prov[i - 1];
      ["slp", "paid"].forEach(function (k) {
        if (from && from[k] !== null && b[k] !== null) {
          el("line", { x1: X(tms(from.start_utc)), y1: Y(from[k]), x2: X(tms(b.start_utc)), y2: Y(b[k]), "class": "prov-link" }, svg);
        }
      });
    });
    prov.forEach(function (b) {
      if (b.paid !== null) el("circle", { cx: X(tms(b.start_utc)), cy: Y(b.paid), r: 3, "class": "prov-paid" }, svg);
      el("circle", { cx: X(tms(b.start_utc)), cy: Y(b.slp), r: 3.6, "class": "prov-net" }, svg);
    });

    // hover / touch
    var cross = el("line", { y1: m.t, y2: H - m.b, "class": "cross", visibility: "hidden" }, svg);
    var hit = el("rect", { x: m.l, y: m.t - 6, width: W - m.l - m.r, height: H - m.t - m.b + 6, "class": "hit" }, svg);
    var tip = $("tip");
    function show(ev) {
      var rect = svg.getBoundingClientRect();
      var px = (ev.clientX - rect.left) * (W / rect.width);
      var best = null, bd = 1e12;
      B.forEach(function (b) { var dd = Math.abs(X(tms(b.start_utc)) - px); if (dd < bd) { bd = dd; best = b; } });
      if (!best) return;
      var cx = X(tms(best.start_utc));
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
      var t = tms(best.start_utc), s = tip; s.innerHTML = "";
      function row(a, b, cls) {
        var r = document.createElement("div"); r.className = "r" + (cls ? " " + cls : "");
        var x = document.createElement("span"); x.textContent = a; var y = document.createElement("span"); y.textContent = b;
        r.appendChild(x); r.appendChild(y); s.appendChild(r);
      }
      var h = document.createElement("div"); var bb = document.createElement("b");
      bb.textContent = dmon(t) + " " + hm(t) + " utc block"; h.appendChild(bb); s.appendChild(h);
      row(best.status === "final" ? "final" : "not final yet", "", "m");
      row("network", pct(best.slp));
      row("scoring blend as paid", pct(best.paid));
      if (best.roll !== null) row(best.roll_blocks >= D.roll_target_blocks ? "7-day mean" : "mean so far", pct(best.roll));
      ["1h", "24h_crypto", "24h_eq"].forEach(function (p) { if (best.pots[p]) row(POTN[p] + " network", pct(best.pots[p].slp), "m"); });
      s.hidden = false;
      var sw = s.offsetWidth, left = cx / W * rect.width + 14;
      if (left + sw > rect.width) left = cx / W * rect.width - sw - 14;
      s.style.left = Math.max(0, left) + "px"; s.style.top = "8px";
    }
    function hide() { cross.setAttribute("visibility", "hidden"); tip.hidden = true; }
    hit.addEventListener("pointermove", show); hit.addEventListener("pointerdown", show);
    hit.addEventListener("pointerleave", hide);
  }

  function table(B) {
    var t = $("table"); t.innerHTML = "";
    var th = document.createElement("thead"), tr = document.createElement("tr");
    ["block start (utc)", "status", "network", "scoring blend as paid", "1h", "24h crypto", "24h equity", "mean"].forEach(function (h) {
      var c = document.createElement("th"); c.textContent = h; tr.appendChild(c);
    });
    th.appendChild(tr); t.appendChild(th);
    var tb = document.createElement("tbody");
    B.slice().reverse().forEach(function (b) {
      var r = document.createElement("tr"); if (b.status !== "final") r.className = "prov";
      var ms = tms(b.start_utc);
      [dmon(ms) + " " + hm(ms), b.status === "final" ? "final" : "not final yet", pct(b.slp), pct(b.paid),
        pct(b.pots["1h"].slp), pct(b.pots["24h_crypto"].slp), pct(b.pots["24h_eq"].slp), b.roll === null ? "" : pct(b.roll)
      ].forEach(function (x) { var c = document.createElement("td"); c.textContent = x; r.appendChild(c); });
      tb.appendChild(r);
    });
    t.appendChild(tb);
  }

  start();
})();
