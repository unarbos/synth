(function () {
  const COLORS = ["#60a5fa", "#34d399", "#f59e0b", "#c084fc", "#f472b6", "#22d3ee"];

  function fmtUsd(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const sign = v > 0 ? "+" : (v < 0 ? "-" : "");
    return sign + "$" + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 });
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const sign = v > 0 ? "+" : "";
    return sign + (v * 100).toFixed(2) + "%";
  }

  function fmtNum(v, d = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(d);
  }

  const DEFAULT_STRATEGY = "v2_tail_gated_carry";
  function finite(v) { return typeof v === "number" && Number.isFinite(v); }
  function stamp(value) {
    if (value == null || value === "") return "—";
    const d = new Date(typeof value === "number" ? value * 1000 : value);
    if (!Number.isFinite(d.getTime())) return "—";
    return d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
  }
  function day(value) {
    const d = new Date(typeof value === "number" ? value * 1000 : value);
    return Number.isFinite(d.getTime()) ? d.getUTCDate() + " " + ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][d.getUTCMonth()] : "start";
  }
  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[c]));
  }
  function windowsFor(v) {
    const s = v.series || {}, ts = s.t || [], rs = s.r || [];
    const start = v.start_equity_usd || 1000000;
    const end = s.last_t ?? ts[ts.length - 1];
    const r = finite(s.last_r) ? s.last_r : rs[rs.length - 1];
    const total = finite(r) ? { net_pnl: r * start, return_pct: r } : {};
    const bw = Array.isArray(v.backtest_window_utc) ? v.backtest_window_utc : [];
    let w;
    if (v.source === "backtest_to_live") {
      w = {
        live: v.live_metrics || null, liveLabel: "Since 24 Dec (live)",
        liveRange: stamp(v.live_since_utc) + " – " + stamp(end),
        total, totalLabel: "Including backtest",
        totalRange: stamp(ts[0]) + " – " + stamp(end),
        note: "Backtest: " + stamp(bw[0] ?? ts[0]) + " – " + stamp(bw[1]) + ". Live began " + stamp(v.live_since_utc) + "."
      };
    } else if (v.source === "backtest") {
      w = {
        live: null, liveLabel: "Since 24 Dec (live)", liveRange: "",
        total, totalLabel: "Backtest only", totalRange: stamp(bw[0] ?? ts[0]) + " – " + stamp(bw[1] ?? end), note: ""
      };
    } else {
      w = {
        live: v.comparison_live_metrics || null, liveLabel: "Since 24 Dec (live)", liveRange: "",
        total: v.metrics && finite(v.metrics.net_pnl) && finite(v.metrics.return_pct) ? v.metrics : total, totalLabel: "Since " + day(v.live_since_utc || ts[0]) + " (live, no backtest)",
        totalRange: stamp(v.live_since_utc || ts[0]) + " – " + stamp(end), note: "Live paper trading only."
      };
      if (w.live) w.liveRange = stamp(w.live.start_utc) + " – " + stamp(end);
      else {
        const cutoff = Date.parse("2026-12-24T19:28:25Z") / 1000;
        if (Date.parse(v.live_since_utc) / 1000 >= cutoff) {
          w.live = v.metrics || total;
          w.liveRange = w.totalRange;
        } else {
          let base = null;
          for (let i = 0; i < ts.length; i++) {
            if (ts[i] + 3600 <= cutoff) base = rs[i];
            else break;
          }
          if (finite(base) && finite(r) && 1 + base > 0) {
            w.live = { net_pnl: (r - base) * start, return_pct: (1 + r) / (1 + base) - 1 };
            w.liveRange = "Approximately " + stamp(cutoff) + " – " + stamp(end);
          }
        }
      }
    }
    return w;
  }
  function windowCell(label, metric, range, note) {
    return "<b>" + escapeHtml(label) + "</b><div>" +
      (metric ? fmtUsd(metric.net_pnl) + " (" + fmtPct(metric.return_pct) + ")" : "Unavailable") + "</div>" +
      '<span class="ver-desc">' + escapeHtml(range || "") + "</span>" +
      (note ? '<span class="ver-desc">' + escapeHtml(note) + "</span>" : "");
  }
  function renderWindows(versions) {
    const body = document.getElementById("windows-body");
    if (!versions.length) {
      body.innerHTML = '<tr><td colspan="3" class="empty">No strategy versions recorded yet.</td></tr>';
      return;
    }
    body.innerHTML = versions.map(v => {
      const w = windowsFor(v);
      return '<tr><td><span class="ver-name">' + escapeHtml(v.version) + '</span></td><td>' +
        windowCell(w.liveLabel, w.live, w.liveRange, "") + "</td><td>" +
        windowCell(w.totalLabel, w.total, w.totalRange, w.note) + "</td></tr>";
    }).join("");
  }

  function renderChart(versions) {
    const svg = document.getElementById("chart");
    const legend = document.getElementById("legend");
    svg.innerHTML = "";
    legend.innerHTML = "";

    const valid = versions.filter(v => v.series && v.series.t && v.series.t.length >= 2);
    if (!valid.length) {
      svg.innerHTML = '<text x="460" y="170" text-anchor="middle" fill="#8b97a8" font-size="14">Collecting forward paper marks…</text>';
      return;
    }

    const W = 920, H = 340, PAD_L = 56, PAD_R = 16, PAD_T = 16, PAD_B = 28;
    let minT = Infinity, maxT = -Infinity, minR = 0, maxR = 0;
    valid.forEach(v => {
      v.series.t.forEach(t => { if (t < minT) minT = t; if (t > maxT) maxT = t; });
      v.series.r.forEach(r => { if (r < minR) minR = r; if (r > maxR) maxR = r; });
    });
    if (maxT === minT) maxT = minT + 3600;
    const spanR = Math.max(maxR - minR, 0.005);
    minR -= spanR * 0.1;
    maxR += spanR * 0.1;

    const xOf = t => PAD_L + ((t - minT) / (maxT - minT)) * (W - PAD_L - PAD_R);
    const yOf = r => H - PAD_B - ((r - minR) / (maxR - minR)) * (H - PAD_T - PAD_B);

    const ns = "http://www.w3.org/2000/svg";
    const addEl = (tag, attrs, text) => {
      const el = document.createElementNS(ns, tag);
      Object.entries(attrs).forEach(([k, val]) => el.setAttribute(k, String(val)));
      if (text !== undefined) el.textContent = text;
      svg.appendChild(el);
      return el;
    };

    // Horizontal gridlines
    for (let i = 0; i <= 4; i++) {
      const r = minR + (i / 4) * (maxR - minR);
      const y = yOf(r);
      addEl("line", { x1: PAD_L, y1: y, x2: W - PAD_R, y2: y, stroke: "#1f2631", "stroke-width": 1 });
      addEl("text", { x: PAD_L - 8, y: y + 4, "text-anchor": "end", fill: "#8b97a8", "font-size": 11 }, (r * 100).toFixed(1) + "%");
    }

    // Zero baseline
    const y0 = yOf(0);
    addEl("line", { x1: PAD_L, y1: y0, x2: W - PAD_R, y2: y0, stroke: "#3b4658", "stroke-dasharray": "4,4", "stroke-width": 1 });

    // Date ticks
    for (let i = 0; i <= 4; i++) {
      const t = minT + (i / 4) * (maxT - minT);
      const d = new Date(t * 1000).toISOString().slice(5, 16).replace("T", " ");
      addEl("text", { x: xOf(t), y: H - 8, "text-anchor": "middle", fill: "#8b97a8", "font-size": 11 }, d);
    }

    valid.forEach((v, idx) => {
      const color = COLORS[idx % COLORS.length];
      const pts = v.series.t.map((t, i) => xOf(t).toFixed(1) + "," + yOf(v.series.r[i]).toFixed(1)).join(" ");
      addEl("polyline", { fill: "none", stroke: color, "stroke-width": 2, points: pts });

      const item = document.createElement("span");
      item.className = "legend-item";
      const w = windowsFor(v);
      item.innerHTML = '<span class="swatch" style="background:' + color + '"></span>' + escapeHtml(v.version) + ' · ' + escapeHtml(w.totalLabel) + ' (' + fmtPct(w.total.return_pct) + ')';
      legend.appendChild(item);
    });
  }

  function renderTable(versions) {
    const tbody = document.getElementById("versions-body");
    if (!versions.length) {
      tbody.innerHTML = '<tr><td colspan="11" class="empty">No strategy versions recorded yet.</td></tr>';
      return;
    }
    const rows = [];
    versions.forEach(v => {
      const w = windowsFor(v);
      if (v.source === "backtest_to_live") {
        if (v.live_metrics) rows.push({ v, m: v.live_metrics, label: w.liveLabel, range: w.liveRange });
        const bw = v.backtest_window_utc || [];
        rows.push({ v, m: v.metrics || {}, label: "Backtest only", range: stamp(bw[0]) + " – " + stamp(bw[1]) });
        rows.push({ v, m: w.total, label: w.totalLabel, range: w.totalRange });
      } else {
        if (v.source !== "backtest" && w.live && v.comparison_live_metrics) {
          rows.push({ v, m: w.live, label: w.liveLabel, range: w.liveRange });
        }
        rows.push({ v, m: v.metrics || {}, label: w.totalLabel, range: w.totalRange });
      }
    });
    tbody.innerHTML = rows.map(({ v, m, label, range }) => {
      const pnlCls = (m.net_pnl || 0) >= 0 ? "pos" : "neg";
      const grossCls = (m.gross_pnl || 0) >= 0 ? "pos" : "neg";
      const fundCls = (m.funding || 0) >= 0 ? "pos" : "neg";
      const n = key => finite(m[key]) ? m[key] : null;
      return (
        "<tr>" +
        '<td><span class="ver-name">' + escapeHtml(v.version) + '</span><span class="ver-desc">' + escapeHtml(v.name || "") + "</span></td>" +
        '<td class="windowCell"><b>' + escapeHtml(label) + '</b><span class="ver-desc">' + escapeHtml(range) + "</span></td>" +
        '<td class="num ' + pnlCls + '">' + fmtUsd(n("net_pnl")) + "</td>" +
        '<td class="num ' + pnlCls + '">' + fmtPct(n("return_pct")) + "</td>" +
        '<td class="num">' + fmtNum(n("sharpe"), 2) + "</td>" +
        '<td class="num neg">' + fmtPct(n("max_dd") == null ? null : -m.max_dd) + "</td>" +
        '<td class="num ' + grossCls + '">' + fmtUsd(n("gross_pnl")) + "</td>" +
        '<td class="num">' + fmtUsd(n("fees") == null ? null : -m.fees) + "</td>" +
        '<td class="num ' + fundCls + '">' + fmtUsd(n("funding")) + "</td>" +
        '<td class="num">' + (m.n_trades ?? "—") + "</td>" +
        '<td><a class="code-link" href="' + escapeHtml(v.github_url || "") + '" target="_blank" rel="noopener">source ↗</a></td>' +
        "</tr>"
      );
    }).join("");
  }

  fetch("/paper/versions.json", { cache: "no-store" })
    .then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .then(data => {
      const asOf = document.getElementById("as-of");
      asOf.textContent = data.data_as_of_utc ? ("Data as of " + data.data_as_of_utc) : "Awaiting first tick";
      const versions = (data.versions || []).slice().sort((a, b) =>
        (b.version === DEFAULT_STRATEGY ? 1 : 0) - (a.version === DEFAULT_STRATEGY ? 1 : 0));
      renderWindows(versions);
      renderChart(versions);
      renderTable(versions);
    })
    .catch(() => {
      document.getElementById("as-of").textContent = "versions.json not yet published";
      document.getElementById("windows-body").innerHTML = '<tr><td colspan="3" class="empty">Waiting for /paper/versions.json export.</td></tr>';
      document.getElementById("versions-body").innerHTML =
        '<tr><td colspan="11" class="empty">Waiting for /paper/versions.json export.</td></tr>';
    });
})();
