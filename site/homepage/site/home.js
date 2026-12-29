/* Synth home: hero + dashboard charts, copy-prompt, mobile menu, in-page nav.
   Same-origin fetches only. Baked values are the first paint and the fallback. */
(function () {
  "use strict";
  var C = window.SynthChart, NS = "http://www.w3.org/2000/svg";
  var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* Shared 1.5s intro clock for the hero canvas and the basket P&L chart.
     Same cubic-bezier(.25,.6,.25,1) as .hsDraw. Starts when both are ready,
     or at a 600ms cap using each chart's inlined seed. */
  var INTRO_MS = 1500, INTRO_CAP = 600;
  function hsEase(t) {
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    var u = t, i, x, d;
    for (i = 0; i < 8; i++) {
      x = 3 * (1 - u) * (1 - u) * u * 0.25 + 3 * (1 - u) * u * u * 0.25 + u * u * u - t;
      d = 3 * (1 - u) * (1 - u) * 0.25 + 3 * u * u * 0.75;
      if (d < 0) d = -d; if (d < 1e-6) break;
      u -= x / d;
      if (u < 0) u = 0;
      if (u > 1) u = 1;
    }
    return 3 * (1 - u) * (1 - u) * u * 0.6 + 3 * (1 - u) * u * u * 1 + u * u * u;
  }
  if (!window.SynthIntro) {
    var introReady = { hero: false, pnl: false }, introStarted = false, introStartT = 0, introSubs = [];
    var introCap = setTimeout(function () { introFire(); }, INTRO_CAP);
    function introFire() {
      if (introStarted) return;
      introStarted = true;
      if (introCap) { clearTimeout(introCap); introCap = 0; }
      introStartT = (typeof performance !== "undefined") ? performance.now() : 0;
      try {
        performance.mark("synth-intro-start");
        document.documentElement.setAttribute("data-synth-intro-start", String(introStartT));
      } catch (e) {}
      var i;
      for (i = 0; i < introSubs.length; i++) {
        try { introSubs[i](introStartT); } catch (e) {}
      }
    }
    window.SynthIntro = {
      DUR: INTRO_MS,
      ease: hsEase,
      mark: function (k) {
        if (k) introReady[k] = true;
        if (introReady.hero && introReady.pnl) introFire();
      },
      onStart: function (fn) {
        if (introStarted) { try { fn(introStartT); } catch (e) {} }
        else introSubs.push(fn);
      },
      started: function () { return introStarted; },
      startT: function () { return introStartT; }
    };
  }

  function svgEl(n, a, p) { var e = document.createElementNS(NS, n); for (var k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
  function lineCls(c) { return c === "a" ? "hsLine" : "hsLine " + c; }
  function num(S, v) { return C.fmtNum(v, S); }
  function parseDisplayed(S, text) {
    var t = String(text).replace("\u2212", "-");
    if (S.fmt === "millinats") return parseFloat(t) / 1000;
    if (S.fmt === "int") {
      var ineg = t.indexOf("-") >= 0;
      var iv = parseFloat(t.replace(/[^0-9.]/g, "")) || 0;
      return ineg ? -iv : iv;
    }
    if (S.fmt === "usd") {
      var neg = t.indexOf("-") >= 0;
      var n = parseFloat(t.replace(/[^0-9.]/g, "")) || 0;
      return neg ? -n : n;
    }
    return (parseFloat(t) || 0) / 100;
  }
  function show(el, root, S, v) {
    if (el) el.textContent = num(S, v);
    var sub = root.querySelector(":scope > .hsTop .hsPct, .hsBig > .hsPct");
    if (!sub) sub = root.querySelector(".hsBig .hsPct");
    if (sub && S.fmt === "usd" && S.startEquity) sub.textContent = C.pct(v / S.startEquity, S.dec);
  }

  function paint(root, S) {
    var L = C.layout(S), svg = root.querySelector("svg"), chart = root.querySelector(".hsChart"), i;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    S.refs.forEach(function (r, k) { svgEl("line", { x1: 0, x2: 1000, y1: L.refY[k].toFixed(1), y2: L.refY[k].toFixed(1), "class": "hsRef" + (r.cls === "z" ? " hsRef2" : "") }, svg); });
    L.paths.forEach(function (d, k) { svgEl("path", { d: d, "class": lineCls(S.lines[k].cls) }, svg); });
    Array.prototype.slice.call(chart.querySelectorAll(".hsDot,.hsVal")).forEach(function (n) { chart.removeChild(n); });
    var dot = document.createElement("i"); dot.className = "hsDot"; dot.style.top = L.dotTop; chart.appendChild(dot);
    L.labels.forEach(function (l) {
      var s = document.createElement("span"); s.className = "hsVal" + (l.cls === "a" ? " hsA" : l.cls === "b" ? " hsB" : "");
      s.style.top = l.top; s.textContent = C.fmtLabel(l, S.dec, S); chart.appendChild(s);
    });
    chart.setAttribute("aria-label", S.label + ": " + num(S, S.num));
    var cmp = root.querySelector(".hsCmp");
    if (cmp) {
      cmp.textContent = "";
      S.cmp.forEach(function (c) {
        var li = document.createElement("li"), k = document.createElement("i"), b = document.createElement("b");
        k.className = "k " + c.cls; b.textContent = c.zero ? "0" : num(S, c.v);
        li.appendChild(k); li.appendChild(b);
        if (c.ret != null) { var sp = document.createElement("span"); sp.className = "hsPct"; sp.textContent = C.pct(c.ret, S.dec); li.appendChild(sp); }
        li.appendChild(document.createTextNode(" " + c.name)); cmp.appendChild(li);
      });
    }
    if (S.summary && root.querySelector(".hsMeaning")) root.querySelector(".hsMeaning").textContent = S.summary;
    var cap = root.querySelector(".hsCap"); if (cap) cap.textContent = S.cap;
    var ax = root.querySelectorAll(".hsAxis span");
    if (ax.length >= 2) { ax[0].textContent = S.axis[0]; ax[1].textContent = S.axis[1]; }
    root.classList.add("ready");
  }


  var MON_STRAT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function parseIsoMs(s) {
    if (!s) return NaN;
    var t = Date.parse(s);
    return isFinite(t) ? t : NaN;
  }
  function fmtDayMon(ms) { var d = new Date(ms); return d.getUTCDate() + " " + MON_STRAT[d.getUTCMonth()]; }
  function fmtStampUtc(ms) {
    var d = new Date(ms), h = d.getUTCHours(), m = d.getUTCMinutes();
    return fmtDayMon(ms) + " " + (h < 10 ? "0" : "") + h + ":" + (m < 10 ? "0" : "") + m + " UTC";
  }
  function fmtUsdAbs(v) {
    var n = Math.round(Math.abs(v)), s = String(n), out = "", i;
    for (i = s.length; i > 0; i -= 3) out = (i > 3 ? "," : "") + s.slice(Math.max(0, i - 3), i) + out;
    return "$" + out;
  }
  function alignBenchmarkBook(book, t0Sec, t1Sec) {
    if (!book || !book.t || !book.t.length) return null;
    var bt = book.t.slice(), br = book.r.slice();
    if (book.last_t != null && book.last_r != null && (bt[bt.length - 1] !== book.last_t)) {
      bt.push(book.last_t); br.push(book.last_r);
    }
    // If benchmark starts at or after version start, no rebase needed
    if (bt[0] >= t0Sec - 3600) {
      return { t: bt, r: br, last_t: bt[bt.length - 1], last_r: br[br.length - 1] };
    }
    // Find base return at or just before t0Sec and rebase to 0% at t0Sec
    var baseIdx = 0, i;
    for (i = 0; i < bt.length; i++) {
      if (bt[i] <= t0Sec) baseIdx = i;
      else break;
    }
    var r0 = br[baseIdx], denom = 1 + r0;
    if (!(denom > 0)) denom = 1;
    var outT = [t0Sec], outR = [0];
    for (i = baseIdx + 1; i < bt.length; i++) {
      if (bt[i] > t1Sec + 3600) break;
      outT.push(bt[i]);
      outR.push((1 + br[i]) / denom - 1);
    }
    return { t: outT, r: outR, last_t: outT[outT.length - 1], last_r: outR[outR.length - 1] };
  }
  var DEFAULT_STRATEGY = "v2_tail_gated_carry";
  var LIVE_COMPARISON_MS = Date.parse("2026-12-24T19:28:25Z");
  function finiteNum(v) { return typeof v === "number" && isFinite(v); }
  function signedUsd(v) {
    if (!finiteNum(v)) return "—";
    if (Math.round(v) === 0) return "$0";
    return (v < 0 ? "−" : "+") + fmtUsdAbs(v);
  }
  function signedReturn(v) {
    if (!finiteNum(v)) return "—";
    return C.pct(v, 2);
  }
  function metricValue(m) {
    if (!m) return "Unavailable";
    var parts = [];
    if (finiteNum(m.net_pnl)) parts.push(signedUsd(m.net_pnl));
    if (finiteNum(m.return_pct)) parts.push("(" + signedReturn(m.return_pct) + ")");
    return parts.length ? parts.join(" ") : "Unavailable";
  }
  function paperWindows(v) {
    var ser = v.series || {}, ts = ser.t || [], rs = ser.r || [];
    var start = v.start_equity_usd || 1000000;
    var t0 = ts.length ? ts[0] * 1000 : NaN;
    var t1 = ser.last_t != null ? ser.last_t * 1000 : (ts.length ? ts[ts.length - 1] * 1000 : NaN);
    var end = isFinite(t1) ? fmtStampUtc(t1) : "now";
    var lastR = finiteNum(ser.last_r) ? ser.last_r : (rs.length ? rs[rs.length - 1] : null);
    var total = finiteNum(lastR) ? { net_pnl: lastR * start, return_pct: lastR } : null;
    var liveMs = parseIsoMs(v.live_since_utc);
    var bw = Array.isArray(v.backtest_window_utc) ? v.backtest_window_utc : [];
    var bt0 = parseIsoMs(bw[0]), bt1 = parseIsoMs(bw[1]);
    var out = { live: null, total: total, liveLabel: "Since 24 Dec (live)", totalLabel: "", liveRange: "", totalRange: "", chart: "", note: "" };
    var range = isFinite(t0) ? fmtStampUtc(t0) + " – " + end : "";
    if (v.source === "backtest_to_live") {
      out.totalLabel = "Including backtest";
      out.totalRange = range;
      out.chart = "Including backtest";
      out.live = v.live_metrics || null;
      out.liveRange = isFinite(liveMs) ? fmtStampUtc(liveMs) + " – " + end : "";
      out.note = "Backtest: " + fmtStampUtc(isFinite(bt0) ? bt0 : t0) + " – " + (isFinite(bt1) ? fmtStampUtc(bt1) : "live start") +
        ". Live paper trading started " + (isFinite(liveMs) ? fmtStampUtc(liveMs) : "24 Dec") + ".";
      if (!isFinite(bt0) && !isFinite(t0)) out.note = "Includes a backtest followed by live paper trading.";
    } else if (v.source === "backtest") {
      out.totalLabel = "Backtest only";
      out.totalRange = isFinite(bt0) && isFinite(bt1) ? fmtStampUtc(bt0) + " – " + fmtStampUtc(bt1) : range;
      out.chart = "Backtest only";
      out.note = "Live paper results are not available for this book.";
    } else {
      var since = isFinite(liveMs) ? liveMs : t0;
      out.totalLabel = isFinite(since) ? "Since " + fmtDayMon(since) + " (live, no backtest)" : "Live (no backtest)";
      out.totalRange = isFinite(since) ? fmtStampUtc(since) + " – " + end : range;
      out.chart = out.totalLabel;
      out.note = "All results for this book are live paper trading.";
      if (v.metrics && finiteNum(v.metrics.net_pnl) && finiteNum(v.metrics.return_pct)) out.total = v.metrics;
      if (v.comparison_live_metrics) {
        out.live = v.comparison_live_metrics;
        var cm = parseIsoMs(v.comparison_live_metrics.start_utc);
        out.liveRange = isFinite(cm) ? fmtStampUtc(cm) + " – " + end : "";
      } else if (isFinite(since) && since >= LIVE_COMPARISON_MS) {
        out.live = v.metrics || total;
        out.liveRange = out.totalRange;
      } else {
        // Hourly points hold the last mark within each hour.
        var base = null;
        for (var j = 0; j < ts.length; j++) {
          if ((ts[j] + 3600) * 1000 <= LIVE_COMPARISON_MS) base = rs[j];
          else break;
        }
        if (finiteNum(base) && finiteNum(lastR) && 1 + base > 0) {
          out.live = { net_pnl: (lastR - base) * start, return_pct: (1 + lastR) / (1 + base) - 1 };
          out.liveRange = "Approximately " + fmtStampUtc(LIVE_COMPARISON_MS) + " – " + end;
        }
      }
    }
    return out;
  }
  function renderPaperWindows(root, vJson, selected) {
    var box = document.getElementById("strategy-windows");
    if (!box) return;
    var versions = vJson && Array.isArray(vJson.versions) ? vJson.versions : [];
    function el(tag, text, parent) {
      var n = document.createElement(tag);
      if (text != null) n.textContent = text;
      if (parent) parent.appendChild(n);
      return n;
    }
    var markupState = JSON.stringify([selected, versions.map(function (v) { return [v.version, paperWindows(v)]; })]);
    if (box.getAttribute("data-state") === markupState) return;
    box.setAttribute("data-state", markupState);
    box.textContent = "";
    if (!versions.length) { box.hidden = true; return; }
    box.hidden = false;
    var wrap = el("div", null, box); wrap.className = "strategyWindowsScroll";
    var table = el("table", null, wrap);
    el("caption", "Paper results by book and time window (UTC)", table);
    var head = el("tr", null, el("thead", null, table));
    ["Book", "Since 24 Dec (live)", "Full chart window"].forEach(function (name) {
      var th = el("th", name, head); th.setAttribute("scope", "col");
    });
    var body = el("tbody", null, table);
    var ordered = versions.slice().sort(function (a, b) {
      return (b.version === DEFAULT_STRATEGY ? 1 : 0) - (a.version === DEFAULT_STRATEGY ? 1 : 0);
    });
    ordered.forEach(function (v) {
      var w = paperWindows(v), tr = el("tr", null, body);
      if (v.version === selected) tr.className = "selected";
      var th = el("th", v.version, tr); th.setAttribute("scope", "row");
      var live = el("td", null, tr);
      el("b", metricValue(w.live), live);
      el("span", w.liveRange, live).className = "strategyWindowRange";
      var total = el("td", null, tr);
      el("span", w.totalLabel, total).className = "strategyWindowLabel";
      el("b", metricValue(w.total), total);
      el("span", w.totalRange, total).className = "strategyWindowRange";
      el("span", w.note, total).className = "strategyWindowRange";
    });
    el("p", "v1 and v2 live-only results are measured on a separate $1,000,000 starting balance. The including-backtest chart chains live returns onto each backtest, so dollar changes differ.", box);
  }

  function buildPaperVersionSpec(eqJson, verJson, verId) {
    var versions = (verJson && Array.isArray(verJson.versions)) ? verJson.versions : [];
    var chosen = null, i;
    for (i = 0; i < versions.length; i++) {
      if (versions[i] && versions[i].version === verId) { chosen = versions[i]; break; }
    }
    if (!chosen && versions.length) chosen = versions[0];
    if (!chosen || !chosen.series || !chosen.series.t || !chosen.series.t.length) {
      return eqJson ? C.paper(eqJson) : null;
    }
    var start = chosen.start_equity_usd || (eqJson && eqJson.start_equity_usd) || 1000000;
    if (!(start > 0) || !isFinite(start)) return eqJson ? C.paper(eqJson) : null;
    function pnl(r) { return Math.round(r * start); }
    function makeLine(b, cls) {
      var x = b.t.map(function (t) { return t * 1000; }), y = b.r.map(pnl);
      if (b.last_t != null && b.last_r != null && (b.t[b.t.length - 1] !== b.last_t)) {
        x.push(b.last_t * 1000); y.push(pnl(b.last_r));
      }
      return { cls: cls, x: x, y: y };
    }
    function makeItem(b, cls, name) { return { cls: cls, v: pnl(b.last_r), ret: b.last_r, name: name }; }
    var ser = chosen.series;
    var t0Sec = ser.t[0], t1Sec = ser.last_t != null ? ser.last_t : ser.t[ser.t.length - 1];
    var lines = [makeLine(ser, "a")], cmp = [];
    var B = eqJson && eqJson.books;
    if (B && B.house) {
      var hBook = alignBenchmarkBook(B.house, t0Sec, t1Sec);
      if (hBook) { lines.push(makeLine(hBook, "b")); cmp.push(makeItem(hBook, "b", "House model only")); }
    }
    if (B && B.hold_btc) {
      var btcBook = alignBenchmarkBook(B.hold_btc, t0Sec, t1Sec);
      if (btcBook) { lines.push(makeLine(btcBook, "c")); cmp.push(makeItem(btcBook, "c", "Hold BTC")); }
    }
    var t0 = t0Sec * 1000, t1 = t1Sec * 1000;
    var lastR = ser.last_r != null ? ser.last_r : ser.r[ser.r.length - 1];
    var gen = parseIsoMs(verJson && verJson.generated_utc);
    if (!isFinite(gen) && eqJson) gen = parseIsoMs(eqJson.generated_utc);
    var asof = parseIsoMs(verJson && verJson.data_as_of_utc);
    if (!isFinite(asof)) asof = t1;
    return {
      id: "paper", kind: "line", dec: 2, fmt: "usd", startEquity: start,
      lines: lines, xEnd: t1, refs: [{ v: 0, cls: "z" }], cmp: cmp,
      num: pnl(lastR), ret: lastR,
      cap: chosen.version + " · " + paperWindows(chosen).chart + " · " + paperWindows(chosen).totalRange + ". Paper trading: simulated fills, no real orders." ,
      axis: [fmtDayMon(t0), fmtStampUtc(t1)],
      label: "Paper trading P&L (" + chosen.version + ", " + paperWindows(chosen).chart + ") on a " + fmtUsdAbs(start) + " simulated account",
      generated: gen, asof: asof, maxAgeMin: 30,
      versionId: chosen.version
    };
  }

  function vSourceLabel(v) {
    if (v.source === "backtest_to_live") return "Including backtest + live";
    if (v.source === "backtest") return "Backtest only";
    var ms = parseIsoMs(v.live_since_utc);
    return isFinite(ms) ? "Live since " + fmtDayMon(ms) : "Live";
  }

  function derive(kind, series, j) {
    if (kind === "skill") return C.skill(j, series);
    if (kind === "paper") return C.paper(j);
    if (kind === "dash") return C.dash(j, series);
    return null;
  }

  function Chart(root) {
    var S = JSON.parse(root.getAttribute("data-spec")), kind = root.getAttribute("data-kind"), src = root.getAttribute("data-src");
    var series = root.getAttribute("data-series");
    var el = root.querySelector(".hsNum"), live = root.querySelector(".hsLive"), target = S.num, counting = !reduce, sig = JSON.stringify([S.num, S.lines[0].y.length, S.asof]);
    var isPaper = kind === "paper" || root.id === "paper";
    paint(root, S);
    if (kind === "skill" && document.getElementById("skill-data")) {
      var picker = document.getElementById("competition");
      var feed = JSON.parse(document.getElementById("skill-data").textContent);
      picker.addEventListener("change", function () {
        series = picker.value;
        var next = C.skill(feed, series);
        if (!next) return;
        S = next;
        target = S.num;
        sig = JSON.stringify([S.num, S.lines[0].y.length, S.asof]);
        paint(root, S);
        show(el, root, S, S.num);
      });
    }
    function beginCount(t0) {
      if (!el) return;
      target = S.num;
      if (reduce) { show(el, root, S, target); counting = false; return; }
      show(el, root, S, 0);
      counting = true;
      var DUR = (window.SynthIntro && window.SynthIntro.DUR) || INTRO_MS;
      var ease = (window.SynthIntro && window.SynthIntro.ease) || hsEase;
      (function step(now) {
        var p = Math.min(1, (now - t0) / DUR), e = ease(p);
        show(el, root, S, target * e);
        if (p < 1) requestAnimationFrame(step); else { counting = false; show(el, root, S, target); }
      })(t0);
    }
    if (isPaper) {
      if (el) show(el, root, S, reduce ? target : 0);
      if (window.SynthIntro) {
        window.SynthIntro.onStart(function (t0) {
          root.classList.add("hsGo");
          beginCount(t0);
        });
      } else beginCount((typeof performance !== "undefined") ? performance.now() : 0);
    } else if (!reduce && el) {
      show(el, root, S, 0);
      var t0 = performance.now(), DUR = 1300;
      (function step(now) {
        var p = Math.min(1, (now - t0) / DUR), e = 1 - Math.pow(1 - p, 3);
        show(el, root, S, target * e);
        if (p < 1) requestAnimationFrame(step); else { counting = false; show(el, root, S, target); }
      })(t0);
    } else if (el) {
      show(el, root, S, target);
    }
    function setNumber(v) {
      target = v;
      if (!el) return;
      if (reduce) { show(el, root, S, v); return; }
      if (counting) return;
      var from = parseDisplayed(S, el.textContent);
      var s0 = performance.now();
      (function g(now) {
        var p = Math.min(1, (now - s0) / 600);
        show(el, root, S, from + (v - from) * p);
        if (p < 1) requestAnimationFrame(g);
        else show(el, root, S, v);
      })(s0);
    }
    var paperEqData = null, paperVerData = null, selectedVersion = DEFAULT_STRATEGY;
    var versionInitialized = false;
    var verPicker = isPaper ? document.getElementById("strategy-version") : null;
    var verCodeLink = isPaper ? document.getElementById("strategy-code-link") : null;
    function syncVersionControls(vJson) {
      if (!verPicker || !vJson || !Array.isArray(vJson.versions) || !vJson.versions.length) return;
      var cur = versionInitialized ? selectedVersion : DEFAULT_STRATEGY;
      var ids = vJson.versions.map(function (v) { return v.version; });
      if (ids.indexOf(cur) < 0) cur = ids.indexOf(DEFAULT_STRATEGY) >= 0 ? DEFAULT_STRATEGY : ids[0];
      versionInitialized = true;
      selectedVersion = cur;
      var existing = Array.prototype.map.call(verPicker.options, function (o) { return [o.value, o.textContent]; });
      var choices = vJson.versions.map(function (v) {
        var name = (v.name || "").split(" (Backtest")[0];
        return [v.version, v.version + (name ? (" — " + name) : "") + " · " + vSourceLabel(v)];
      });
      if (JSON.stringify(existing) !== JSON.stringify(choices)) {
        verPicker.textContent = "";
        choices.forEach(function (choice) {
          var opt = document.createElement("option");
          opt.value = choice[0];
          opt.textContent = choice[1];
          verPicker.appendChild(opt);
        });
      }
      verPicker.value = selectedVersion;
      updateCodeLink(vJson, selectedVersion);
    }
    function updateCodeLink(vJson, verId) {
      if (!verCodeLink || !vJson || !Array.isArray(vJson.versions)) return;
      for (var i = 0; i < vJson.versions.length; i++) {
        var v = vJson.versions[i];
        if (v && v.version === verId) {
          var href = v.github_url || (v.source_path ? ("https://github.com/unarbos/synth/blob/main/" + v.source_path) : "");
          if (href) verCodeLink.setAttribute("href", href);
          break;
        }
      }
    }
    if (verPicker) {
      verPicker.addEventListener("change", function () {
        selectedVersion = verPicker.value;
        versionInitialized = true;
        updateCodeLink(paperVerData, selectedVersion);
        renderPaperWindows(root, paperVerData, selectedVersion);
        var next = buildPaperVersionSpec(paperEqData, paperVerData, selectedVersion);
        if (!next) return;
        S = next;
        sig = JSON.stringify([S.versionId || "", S.num, S.lines[0].y.length, S.asof]);
        paint(root, S);
        setNumber(S.num);
      });
    }
    var stopped = false;
    function poll() {
      if (stopped || document.hidden) return;
      if (isPaper) {
        var eqP = fetch(src, { cache: "no-store" }).then(function (r) {
          if (!r.ok) return null; return r.json();
        }).catch(function () { return null; });
        var verP = fetch("/paper/versions.json", { cache: "no-store" }).then(function (r) {
          if (!r.ok) return null; return r.json();
        }).catch(function () { return null; });
        Promise.all([eqP, verP]).then(function (res) {
          var eqJ = res[0], verJ = res[1];
          if (!eqJ && !verJ) throw 0;
          if (eqJ) paperEqData = eqJ;
          if (verJ) { paperVerData = verJ; syncVersionControls(verJ); renderPaperWindows(root, verJ, selectedVersion); }
          var N = buildPaperVersionSpec(paperEqData, paperVerData, selectedVersion);
          if (!N || !isFinite(N.generated)) throw 0;
          if (!N.versionId) N.cap = "Miner ensemble · live paper fallback, strategy version data unavailable. " + N.cap;
          var nsig = JSON.stringify([N.versionId || "", N.num, N.lines[0].y.length, N.asof, N.cap]);
          if (nsig !== sig) { sig = nsig; S = N; paint(root, N); setNumber(N.num); }
          var fresh = (Date.now() - N.generated) < N.maxAgeMin * 60000;
          if (fresh && live) { live.classList.add("on"); live.title = "Data as of " + new Date(N.asof).toISOString().slice(0, 16).replace("T", " ") + " UTC"; }
          else if (live) live.classList.remove("on");
          if (window.SynthIntro) window.SynthIntro.mark("pnl");
        }).catch(function () {
          if (live) live.classList.remove("on");
          if (window.SynthIntro) window.SynthIntro.mark("pnl");
        });
        return;
      }
      fetch(src, { cache: "no-store" }).then(function (r) {
        if (r.status === 404 || r.status === 410) { stopped = true; throw 0; }
        if (!r.ok) throw 0; return r.json();
      }).then(function (j) {
        var N = derive(kind, series, j); if (!N || !isFinite(N.generated)) throw 0;
        if (kind === "skill") feed = j;
        var nsig = JSON.stringify([N.num, N.lines[0].y.length, N.asof]);
        if (nsig !== sig) { sig = nsig; S = N; paint(root, N); setNumber(N.num); }
        var fresh = (Date.now() - N.generated) < N.maxAgeMin * 60000;
        if (fresh && live) { live.classList.add("on"); live.title = "Data as of " + new Date(N.asof).toISOString().slice(0, 16).replace("T", " ") + " UTC"; }
        else if (live) live.classList.remove("on");
        if (isPaper && window.SynthIntro) window.SynthIntro.mark("pnl");
      }).catch(function () {
        if (live) live.classList.remove("on");
        if (isPaper && window.SynthIntro) window.SynthIntro.mark("pnl");
      });
    }
    if (isPaper && !src && window.SynthIntro) window.SynthIntro.mark("pnl");
    poll(); setInterval(poll, 60000);
    document.addEventListener("visibilitychange", function () { if (!document.hidden) poll(); });
  }
  Array.prototype.forEach.call(document.querySelectorAll(".homeHero[data-spec]"), Chart);

  Array.prototype.forEach.call(document.querySelectorAll("[data-copy-prompt]"), function (b) {
    b.addEventListener("click", function () {
      var t = b.getAttribute("data-copy-prompt") || "";
      (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(function () {
        var prev = b.textContent; b.textContent = "Copied"; setTimeout(function () { b.textContent = prev; }, 1400);
      }).catch(function () {});
    });
  });

  Array.prototype.forEach.call(document.querySelectorAll("[data-copy-url]"), function (b) {
    b.addEventListener("click", function () {
      var u = b.getAttribute("data-copy-url") || "";
      fetch(u, { cache: "no-store" }).then(function (r) {
        if (!r.ok) throw 0; return r.text();
      }).then(function (text) {
        return navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject();
      }).then(function () {
        var prev = b.textContent; b.textContent = "Copied"; setTimeout(function () { b.textContent = prev; }, 1400);
      }).catch(function () {});
    });
  });

  var tog = document.querySelector(".toggle"), nav = document.getElementById("nav");
  if (tog) tog.addEventListener("click", function () { var o = nav.classList.toggle("open"); tog.setAttribute("aria-expanded", o); });

  var links = Array.prototype.slice.call(document.querySelectorAll('.navigation a[href^="#"]'));
  var secs = links.map(function (a) { return document.querySelector(a.getAttribute("href")); }).filter(Boolean);
  function setCurrent() {
    if (!secs.length) return;
    var cur = document.getElementById("live"), closest = -Infinity;
    secs.forEach(function (section) {
      var top = section.getBoundingClientRect().top;
      if (top <= 96 && top > closest) {
        cur = section;
        closest = top;
      }
    });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 8) cur = secs[secs.length - 1];
    links.forEach(function (a) {
      if (a.getAttribute("href") === "#" + cur.id) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", setCurrent, { passive: true });
  setCurrent();
  document.querySelectorAll('a[href^="#"]').forEach(function (a) {
    a.addEventListener("click", function (e) {
      var t = document.querySelector(a.getAttribute("href")); if (!t) return;
      e.preventDefault();
      t.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      history.replaceState(null, "", a.getAttribute("href"));
      if (nav) nav.classList.remove("open");
      if (tog) tog.setAttribute("aria-expanded", "false");
      setTimeout(setCurrent, reduce ? 0 : 400);
    });
  });
})();
