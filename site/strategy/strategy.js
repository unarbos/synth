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
      item.innerHTML = '<span class="swatch" style="background:' + color + '"></span>' + v.version + ' (' + fmtPct(v.metrics.return_pct) + ')';
      legend.appendChild(item);
    });
  }

  function renderTable(versions) {
    const tbody = document.getElementById("versions-body");
    if (!versions.length) {
      tbody.innerHTML = '<tr><td colspan="11" class="empty">No strategy versions recorded yet.</td></tr>';
      return;
    }
    tbody.innerHTML = versions.map(v => {
      const m = v.metrics || {};
      const pnlCls = (m.net_pnl || 0) >= 0 ? "pos" : "neg";
      const grossCls = (m.gross_pnl || 0) >= 0 ? "pos" : "neg";
      const fundCls = (m.funding || 0) >= 0 ? "pos" : "neg";
      const liveDate = (v.live_since_utc || "").slice(0, 10);
      return (
        "<tr>" +
        '<td><span class="ver-name">' + v.version + '</span><span class="ver-desc">' + (v.name || "") + "</span></td>" +
        "<td>" + liveDate + "</td>" +
        '<td class="num ' + pnlCls + '">' + fmtUsd(m.net_pnl) + "</td>" +
        '<td class="num ' + pnlCls + '">' + fmtPct(m.return_pct) + "</td>" +
        '<td class="num">' + fmtNum(m.sharpe, 2) + "</td>" +
        '<td class="num neg">' + fmtPct(-(m.max_dd || 0)) + "</td>" +
        '<td class="num ' + grossCls + '">' + fmtUsd(m.gross_pnl) + "</td>" +
        '<td class="num">' + fmtUsd(-(m.fees || 0)) + "</td>" +
        '<td class="num ' + fundCls + '">' + fmtUsd(m.funding) + "</td>" +
        '<td class="num">' + (m.n_trades ?? "—") + "</td>" +
        '<td><a class="code-link" href="' + v.github_url + '" target="_blank" rel="noopener">source ↗</a></td>' +
        "</tr>"
      );
    }).join("");
  }

  fetch("/paper/versions.json", { cache: "no-store" })
    .then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .then(data => {
      const asOf = document.getElementById("as-of");
      asOf.textContent = data.data_as_of_utc ? ("Data as of " + data.data_as_of_utc) : "Awaiting first tick";
      const versions = data.versions || [];
      renderChart(versions);
      renderTable(versions);
    })
    .catch(() => {
      document.getElementById("as-of").textContent = "versions.json not yet published";
      document.getElementById("versions-body").innerHTML =
        '<tr><td colspan="11" class="empty">Waiting for /paper/versions.json export.</td></tr>';
    });
})();
