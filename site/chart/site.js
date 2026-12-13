/* Synth full-bleed live fan chart. WebGL additive paths + live BTC. Times are UTC. */
(function () {
  "use strict";

  var PATHS = 2000;
  var STEPS = 192;
  var HIST_MS = 24 * 60 * 60 * 1000;
  var FWD_MS = 24 * 60 * 60 * 1000;
  var HL_INFO = "https://api.hyperliquid.xyz/info";
  var HL_WS = "wss://api.hyperliquid.xyz/ws";
  var FALLBACK = "/data/btc_1m.json";
  var BG = [5 / 255, 6 / 255, 8 / 255, 1];

  var canvas = document.getElementById("chart");
  var gl = canvas.getContext("webgl", {
    alpha: false,
    antialias: true,
    premultipliedAlpha: false,
    preserveDrawingBuffer: true
  });
  if (!gl) return;

  var state = {
    times: [],
    closes: [],
    livePx: 0,
    liveTs: 0,
    ratios: null,
    q5: null,
    q95: null,
    sigma: 0,
    seedKey: "",
    lo: 0,
    hi: 1,
    tLo: 0,
    tHi: 1,
    dirtyPaths: true,
    ws: null,
    wsRetry: 0
  };

  function hash32(s) {
    var h = 2166136261;
    for (var i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }
  function mulberry32(a) {
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function randnPair(rng, hold) {
    var u = Math.max(rng(), 1e-12);
    var v = rng();
    var r = Math.sqrt(-2 * Math.log(u));
    var t = 2 * Math.PI * v;
    hold[0] = r * Math.cos(t);
    hold[1] = r * Math.sin(t);
  }
  function utcMinuteKey(ms) {
    return new Date(ms).toISOString().slice(0, 16) + "Z";
  }
  function percentile(col, p) {
    var a = Array.prototype.slice.call(col);
    a.sort(function (x, y) { return x - y; });
    var i = (a.length - 1) * p;
    var lo = Math.floor(i), hi = Math.ceil(i);
    if (lo === hi) return a[lo];
    return a[lo] * (hi - i) + a[hi] * (i - lo);
  }

  function parseCandles(candles) {
    var rows = [];
    for (var i = 0; i < candles.length; i++) {
      var c = candles[i];
      var t = Number(c.t || c.T);
      var px = Number(c.c);
      if (isFinite(t) && isFinite(px) && px > 0) rows.push({ t: t, c: px });
    }
    rows.sort(function (a, b) { return a.t - b.t; });
    return rowsToHist(rows);
  }
  function parseFallback(j) {
    var ts = j.t || j.times || [];
    var cs = j.c || j.closes || [];
    var rows = [];
    for (var i = 0; i < ts.length && i < cs.length; i++) {
      var t = Number(ts[i]);
      if (t < 1e12) t *= 1000;
      var px = Number(cs[i]);
      if (isFinite(t) && isFinite(px) && px > 0) rows.push({ t: t, c: px });
    }
    return rowsToHist(rows);
  }
  function rowsToHist(rows) {
    if (!rows.length) return null;
    var cutoff = rows[rows.length - 1].t - HIST_MS;
    var times = [], closes = [];
    for (var i = 0; i < rows.length; i++) {
      if (rows[i].t >= cutoff) {
        times.push(rows[i].t);
        closes.push(rows[i].c);
      }
    }
    if (times.length > 24 * 60 + 2) {
      times = times.slice(-(24 * 60 + 1));
      closes = closes.slice(-(24 * 60 + 1));
    }
    return { times: times, closes: closes };
  }
  function applyHist(hist) {
    if (!hist || hist.closes.length < 30) return;
    state.times = hist.times;
    state.closes = hist.closes;
    if (!state.livePx) {
      state.livePx = hist.closes[hist.closes.length - 1];
      state.liveTs = hist.times[hist.times.length - 1];
    }
    maybeReseed();
  }
  function upsertCandle(t, close) {
    if (!isFinite(t) || !isFinite(close) || close <= 0) return;
    var ts = state.times;
    if (ts.length && t < ts[ts.length - 1]) {
      for (var i = ts.length - 1; i >= 0; i--) {
        if (ts[i] === t) { state.closes[i] = close; return; }
        if (ts[i] < t) break;
      }
    }
    if (ts.length && ts[ts.length - 1] === t) {
      state.closes[state.closes.length - 1] = close;
    } else if (!ts.length || t > ts[ts.length - 1]) {
      ts.push(t);
      state.closes.push(close);
      var cut = t - HIST_MS;
      while (ts.length > 2 && ts[0] < cut) { ts.shift(); state.closes.shift(); }
    }
  }
  function setLive(px, ts) {
    if (!isFinite(px) || px <= 0) return;
    state.livePx = px;
    if (ts) state.liveTs = ts;
    else if (!state.liveTs) state.liveTs = Date.now();
  }

  async function fetchHlCandles() {
    var end = Date.now();
    var start = end - HIST_MS - 10 * 60 * 1000;
    var r = await fetch(HL_INFO, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        type: "candleSnapshot",
        req: { coin: "BTC", interval: "1m", startTime: start, endTime: end }
      })
    });
    if (!r.ok) return null;
    var candles = await r.json();
    if (Array.isArray(candles) && candles.length > 30) return parseCandles(candles);
    return null;
  }
  async function fetchCache() {
    var f = await fetch(FALLBACK, { cache: "no-store" });
    if (!f.ok) return null;
    return parseFallback(await f.json());
  }
  async function fetchHttpHistory() {
    var cached = null;
    try { cached = await fetchCache(); } catch (e) {}
    var hlP = fetchHlCandles().catch(function () { return null; });
    if (cached && cached.closes && cached.closes.length >= 30) {
      hlP.then(function (h) { if (h) applyHist(h); });
      return cached;
    }
    var hl = await hlP;
    if (hl) return hl;
    if (cached) return cached;
    throw new Error("no price data");
  }
  async function fetchMids() {
    var r = await fetch(HL_INFO, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: "allMids" })
    });
    if (!r.ok) return;
    var j = await r.json();
    var mids = (j && j.mids) || j;
    var px = mids && Number(mids.BTC || mids.UBTC);
    if (px) setLive(px, Date.now());
  }

  function realizedSigma(closes) {
    var rets = [];
    for (var i = 1; i < closes.length; i++) {
      var a = closes[i - 1], b = closes[i];
      if (a > 0 && b > 0) rets.push(Math.log(b / a));
    }
    if (rets.length < 10) return 0.0006;
    rets.sort(function (x, y) { return x - y; });
    var lo = rets[Math.floor(rets.length * 0.005)];
    var hi = rets[Math.floor(rets.length * 0.995)];
    var n = 0, s = 0, v = 0;
    for (var j = 0; j < rets.length; j++) {
      var x = rets[j];
      if (x < lo) x = lo;
      if (x > hi) x = hi;
      s += x; n++;
    }
    var mean = s / n;
    for (var k = 0; k < rets.length; k++) {
      var y = rets[k];
      if (y < lo) y = lo;
      if (y > hi) y = hi;
      v += (y - mean) * (y - mean);
    }
    return Math.sqrt(v / Math.max(1, n - 1));
  }
  function maybeReseed() {
    if (state.closes.length < 30) return;
    var lastT = state.times[state.times.length - 1];
    var key = utcMinuteKey(lastT);
    if (key === state.seedKey && state.ratios) return;
    state.sigma = realizedSigma(state.closes);
    state.seedKey = key;
    var rng = mulberry32(hash32("sn50-hero|BTC|" + key));
    var half = PATHS >> 1;
    var dt = (24 * 60) / (STEPS - 1);
    var sig = state.sigma * Math.sqrt(dt);
    var drift = -0.5 * sig * sig;
    var ratios = new Float32Array(PATHS * STEPS);
    var hold = [0, 0];
    for (var i = 0; i < half; i++) {
      var logp = 0, logn = 0;
      ratios[i * STEPS] = 1;
      ratios[(i + half) * STEPS] = 1;
      for (var s = 1; s < STEPS; s++) {
        if ((s - 1) % 2 === 0) randnPair(rng, hold);
        var z = ((s - 1) % 2 === 0) ? hold[0] : hold[1];
        logp += drift + sig * z;
        logn += drift - sig * z;
        ratios[i * STEPS + s] = Math.exp(logp);
        ratios[(i + half) * STEPS + s] = Math.exp(logn);
      }
    }
    var q5 = new Float32Array(STEPS);
    var q95 = new Float32Array(STEPS);
    var col = new Float64Array(PATHS);
    for (var t = 0; t < STEPS; t++) {
      for (var p = 0; p < PATHS; p++) col[p] = ratios[p * STEPS + t];
      q5[t] = percentile(col, 0.05);
      q95[t] = percentile(col, 0.95);
    }
    state.ratios = ratios;
    state.q5 = q5;
    state.q95 = q95;
    state.dirtyPaths = true;
  }

  function onWsMsg(ev) {
    var msg;
    try { msg = JSON.parse(ev.data); } catch (e) { return; }
    var ch = msg.channel || msg.type;
    var data = msg.data;
    if (ch === "allMids" && data) {
      var mids = data.mids || data;
      var px = Number(mids.BTC || mids.UBTC);
      if (px) setLive(px, Date.now());
    } else if (ch === "candle" && data) {
      var d = Array.isArray(data) ? data[0] : data;
      if (d && (d.s === "BTC" || !d.s)) {
        var t = Number(d.t || d.T);
        var c = Number(d.c);
        if (t && c) {
          upsertCandle(t, c);
          setLive(c, Date.now());
          maybeReseed();
        }
      }
    } else if (ch === "trades" && data) {
      var arr = Array.isArray(data) ? data : [data];
      for (var i = 0; i < arr.length; i++) {
        var tr = arr[i];
        var p = Number(tr.px || tr.price);
        var ts = Number(tr.time || tr.t) || Date.now();
        if (p) setLive(p, ts);
      }
    }
  }
  function connectWs() {
    try {
      var ws = new WebSocket(HL_WS);
      state.ws = ws;
      ws.onopen = function () {
        state.wsRetry = 0;
        ws.send(JSON.stringify({ method: "subscribe", subscription: { type: "allMids" } }));
        ws.send(JSON.stringify({ method: "subscribe", subscription: { type: "candle", coin: "BTC", interval: "1m" } }));
        ws.send(JSON.stringify({ method: "subscribe", subscription: { type: "trades", coin: "BTC" } }));
      };
      ws.onmessage = onWsMsg;
      ws.onclose = function () { scheduleWs(); };
      ws.onerror = function () { try { ws.close(); } catch (e) {} };
    } catch (e) {
      scheduleWs();
    }
  }
  function scheduleWs() {
    state.ws = null;
    var wait = Math.min(15000, 800 * Math.pow(1.7, state.wsRetry++));
    setTimeout(connectWs, wait);
  }

  function compile(type, src) {
    var sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh));
    }
    return sh;
  }
  function program(vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p));
    }
    return p;
  }

  var VS_PATH = [
    "attribute float a_t;",
    "attribute float a_ratio;",
    "uniform vec4 u_view;",
    "uniform float u_px;",
    "uniform float u_nowX;",
    "uniform float u_fade;",
    "varying float v_a;",
    "void main(){",
    "  float x = u_nowX + a_t * (1.0 - u_nowX);",
    "  float price = u_px * a_ratio;",
    "  float y = (price - u_view.z) / max(u_view.w - u_view.z, 1e-9);",
    "  gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);",
    "  float near = exp(-1.6 * a_t);",
    "  float fade = mix(1.0, smoothstep(0.0, 0.05, a_t), u_fade);",
    "  v_a = 0.045 * (0.85 + 0.30 * near) * fade;",
    "}"
  ].join("\n");
  var FS_PATH = [
    "precision mediump float;",
    "varying float v_a;",
    "void main(){ gl_FragColor = vec4(0.243, 0.910, 1.0, v_a); }"
  ].join("\n");

  var VS_BAND = [
    "attribute float a_t;",
    "attribute float a_lo;",
    "attribute float a_hi;",
    "attribute float a_side;",
    "uniform vec4 u_view;",
    "uniform float u_px;",
    "uniform float u_nowX;",
    "varying float v_a;",
    "void main(){",
    "  float x = u_nowX + a_t * (1.0 - u_nowX);",
    "  float ratio = mix(a_lo, a_hi, a_side);",
    "  float price = u_px * ratio;",
    "  float y = (price - u_view.z) / max(u_view.w - u_view.z, 1e-9);",
    "  gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);",
    "  float edge = 1.0 - abs(a_side * 2.0 - 1.0);",
    "  v_a = 0.050 * edge * (0.7 + 0.6 * exp(-2.0 * a_t));",
    "}"
  ].join("\n");
  var FS_BAND = [
    "precision mediump float;",
    "varying float v_a;",
    "void main(){ gl_FragColor = vec4(0.10, 0.65, 0.77, v_a); }"
  ].join("\n");

  var VS_FLAT = [
    "attribute vec2 a_xy;",
    "void main(){ gl_Position = vec4(a_xy, 0.0, 1.0); }"
  ].join("\n");
  var FS_FLAT = [
    "precision mediump float;",
    "uniform vec4 u_color;",
    "void main(){ gl_FragColor = u_color; }"
  ].join("\n");

  var VS_GLOW = [
    "attribute vec2 a_uv;",
    "uniform vec2 u_pos;",
    "uniform vec2 u_size;",
    "varying vec2 v_uv;",
    "void main(){",
    "  v_uv = a_uv;",
    "  gl_Position = vec4(u_pos + a_uv * u_size, 0.0, 1.0);",
    "}"
  ].join("\n");
  var FS_GLOW = [
    "precision mediump float;",
    "varying vec2 v_uv;",
    "void main(){",
    "  float r = length(v_uv);",
    "  float a = exp(-r * r * 3.2) * 0.42;",
    "  gl_FragColor = vec4(0.35, 0.95, 1.0, a);",
    "}"
  ].join("\n");

  var VS_TONE = [
    "attribute vec2 a_uv;",
    "varying vec2 v_uv;",
    "void main(){",
    "  v_uv = a_uv * 0.5 + 0.5;",
    "  gl_Position = vec4(a_uv, 0.0, 1.0);",
    "}"
  ].join("\n");
  var FS_TONE = [
    "precision highp float;",
    "varying vec2 v_uv;",
    "uniform sampler2D u_hdr;",
    "uniform float u_scale;",
    "void main(){",
    "  vec3 c = texture2D(u_hdr, v_uv).rgb;",
    "  vec3 x = max(c, 0.0) / max(u_scale, 1e-4);",
    "  vec3 film = 1.0 - exp(-x * 1.35);",
    "  float m = max(max(film.r, film.g), film.b);",
    "  if (m > 0.82) {",
    "    float target = 0.82 + 0.14 * (1.0 - exp(-(m - 0.82) * 3.0));",
    "    film *= target / m;",
    "  }",
    "  vec3 bg = vec3(5.0, 6.0, 8.0) / 255.0;",
    "  gl_FragColor = vec4(bg + film * (1.0 - bg), 1.0);",
    "}"
  ].join("\n");

  var progPath = program(VS_PATH, FS_PATH);
  var progBand = program(VS_BAND, FS_BAND);
  var progFlat = program(VS_FLAT, FS_FLAT);
  var progGlow = program(VS_GLOW, FS_GLOW);
  var progTone = program(VS_TONE, FS_TONE);

  var bufPathT = gl.createBuffer();
  var bufPathR = gl.createBuffer();
  var bufBand = gl.createBuffer();
  var bufHist = gl.createBuffer();
  var bufNow = gl.createBuffer();
  var bufGlow = gl.createBuffer();
  var pathCount = 0;
  var bandCount = 0;
  var histCount = 0;

  gl.bindBuffer(gl.ARRAY_BUFFER, bufGlow);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
    -1, -1,  1, -1,  -1, 1,  1, 1
  ]), gl.STATIC_DRAW);

  var hdr = { ok: false, fbo: null, tex: null, w: 0, h: 0, type: 0 };
  (function initHdr() {
    var half = gl.getExtension("OES_texture_half_float");
    var halfBuf = gl.getExtension("EXT_color_buffer_half_float");
    var fl = gl.getExtension("OES_texture_float");
    var flBuf = gl.getExtension("WEBGL_color_buffer_float") || gl.getExtension("EXT_color_buffer_float");
    if (half && halfBuf) { hdr.type = half.HALF_FLOAT_OES; hdr.ok = true; }
    else if (fl && flBuf) { hdr.type = gl.FLOAT; hdr.ok = true; }
  })();
  function resizeHdr(w, h) {
    if (!hdr.ok) return false;
    if (hdr.tex && hdr.w === w && hdr.h === h) return true;
    if (hdr.fbo) {
      gl.deleteFramebuffer(hdr.fbo);
      gl.deleteTexture(hdr.tex);
      hdr.fbo = null; hdr.tex = null;
    }
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, hdr.type, null);
    var fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    var ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    if (!ok) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      hdr.ok = false;
      return false;
    }
    hdr.fbo = fbo; hdr.tex = tex; hdr.w = w; hdr.h = h;
    return true;
  }

  function loc(p, name) { return gl.getAttribLocation(p, name); }
  function uloc(p, name) { return gl.getUniformLocation(p, name); }

  function packPaths() {
    if (!state.ratios) return;
    var segs = PATHS * (STEPS - 1);
    var t = new Float32Array(segs * 2);
    var r = new Float32Array(segs * 2);
    var o = 0;
    for (var i = 0; i < PATHS; i++) {
      var base = i * STEPS;
      for (var s = 0; s < STEPS - 1; s++) {
        t[o] = s / (STEPS - 1);
        r[o] = state.ratios[base + s];
        o++;
        t[o] = (s + 1) / (STEPS - 1);
        r[o] = state.ratios[base + s + 1];
        o++;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, bufPathT);
    gl.bufferData(gl.ARRAY_BUFFER, t, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufPathR);
    gl.bufferData(gl.ARRAY_BUFFER, r, gl.STATIC_DRAW);
    pathCount = segs * 2;

    var bv = new Float32Array(STEPS * 2 * 4);
    var b = 0;
    for (var k = 0; k < STEPS; k++) {
      var tt = k / (STEPS - 1);
      bv[b++] = tt; bv[b++] = state.q5[k]; bv[b++] = state.q95[k]; bv[b++] = 0;
      bv[b++] = tt; bv[b++] = state.q5[k]; bv[b++] = state.q95[k]; bv[b++] = 1;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, bufBand);
    gl.bufferData(gl.ARRAY_BUFFER, bv, gl.STATIC_DRAW);
    bandCount = STEPS * 2;
    state.dirtyPaths = false;
  }

  function priceToNdcY(price, lo, hi) {
    return ((price - lo) / Math.max(hi - lo, 1e-9)) * 2 - 1;
  }

  function packHist(nowX) {
    var ts = state.times, cs = state.closes;
    if (cs.length < 2) { histCount = 0; return; }
    var tLo = state.tLo, span = state.tHi - state.tLo;
    var live = state.livePx || cs[cs.length - 1];
    var xs = [];
    var ys = [];
    for (var i = 0; i < cs.length; i++) {
      var x = (ts[i] - tLo) / span;
      if (x > nowX) x = nowX;
      xs.push(x);
      ys.push(cs[i]);
    }
    if (nowX - xs[xs.length - 1] < 1e-5) {
      xs[xs.length - 1] = nowX;
      ys[ys.length - 1] = live;
    } else {
      xs.push(nowX);
      ys.push(live);
    }
    var n = xs.length;
    var w = canvas.width, h = canvas.height;
    var lo = state.lo, hi = state.hi;
    var px = new Float32Array(n * 2);
    for (var j = 0; j < n; j++) {
      px[j * 2] = xs[j] * w;
      px[j * 2 + 1] = ((ys[j] - lo) / Math.max(hi - lo, 1e-9)) * h;
    }
    function normal(i0, i1) {
      var dx = px[i1 * 2] - px[i0 * 2];
      var dy = px[i1 * 2 + 1] - px[i0 * 2 + 1];
      var len = Math.sqrt(dx * dx + dy * dy) || 1;
      return [-dy / len, dx / len];
    }
    var arr = new Float32Array(n * 4);
    var half = Math.max(1.45, Math.min(2.6, h / 520));
    for (var k = 0; k < n; k++) {
      var nrm;
      if (k === 0) nrm = normal(0, 1);
      else if (k === n - 1) nrm = normal(n - 2, n - 1);
      else {
        var a = normal(k - 1, k), b = normal(k, k + 1);
        var nx = a[0] + b[0], ny = a[1] + b[1];
        var nl = Math.sqrt(nx * nx + ny * ny) || 1;
        nrm = [nx / nl, ny / nl];
      }
      var cx = xs[k] * 2 - 1;
      var cy = priceToNdcY(ys[k], lo, hi);
      var ox = nrm[0] * half * 2 / w;
      var oy = nrm[1] * half * 2 / h;
      arr[k * 4] = cx - ox;
      arr[k * 4 + 1] = cy - oy;
      arr[k * 4 + 2] = cx + ox;
      arr[k * 4 + 3] = cy + oy;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, bufHist);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.DYNAMIC_DRAW);
    histCount = n * 2;
  }

  function resize() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    var h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
  }

  function updateView(now) {
    var tLo = now - HIST_MS;
    var tHi = now + FWD_MS;
    var lo = Infinity, hi = -Infinity;
    var cs = state.closes;
    for (var i = 0; i < cs.length; i++) {
      if (cs[i] < lo) lo = cs[i];
      if (cs[i] > hi) hi = cs[i];
    }
    var px = state.livePx || (cs.length ? cs[cs.length - 1] : 0);
    if (px && px < lo) lo = px;
    if (px && px > hi) hi = px;
    if (state.q5 && px) {
      for (var s = 0; s < STEPS; s++) {
        var a = px * state.q5[s], b = px * state.q95[s];
        if (a < lo) lo = a;
        if (b > hi) hi = b;
      }
    }
    if (!isFinite(lo) || !isFinite(hi) || hi <= lo) { lo = px * 0.98; hi = px * 1.02; }
    var pad = (hi - lo) * 0.12;
    lo -= pad; hi += pad;
    if (state.lo && state.hi > state.lo) {
      state.lo += (lo - state.lo) * 0.12;
      state.hi += (hi - state.hi) * 0.12;
    } else {
      state.lo = lo; state.hi = hi;
    }
    state.tLo = tLo; state.tHi = tHi;
  }

  function draw() {
    resize();
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!state.closes.length) return;

    var now = Date.now();
    updateView(now);
    if (state.dirtyPaths) packPaths();
    var nowX = HIST_MS / (HIST_MS + FWD_MS);
    packHist(nowX);

    var view = [state.tLo, state.tHi, state.lo, state.hi];
    var px = state.livePx || state.closes[state.closes.length - 1];

    var useHdr = resizeHdr(canvas.width, canvas.height);
    if (useHdr) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, hdr.fbo);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    gl.disableVertexAttribArray(0);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.disableVertexAttribArray(3);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.lineWidth(1);

    if (bandCount) {
      gl.useProgram(progBand);
      gl.uniform4fv(uloc(progBand, "u_view"), view);
      gl.uniform1f(uloc(progBand, "u_px"), px);
      gl.uniform1f(uloc(progBand, "u_nowX"), nowX);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufBand);
      var b0 = loc(progBand, "a_t");
      var b1 = loc(progBand, "a_lo");
      var b2 = loc(progBand, "a_hi");
      var b3 = loc(progBand, "a_side");
      gl.enableVertexAttribArray(b0); gl.vertexAttribPointer(b0, 1, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(b1); gl.vertexAttribPointer(b1, 1, gl.FLOAT, false, 16, 4);
      gl.enableVertexAttribArray(b2); gl.vertexAttribPointer(b2, 1, gl.FLOAT, false, 16, 8);
      gl.enableVertexAttribArray(b3); gl.vertexAttribPointer(b3, 1, gl.FLOAT, false, 16, 12);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, bandCount);
    }

    if (pathCount) {
      gl.useProgram(progPath);
      gl.uniform4fv(uloc(progPath, "u_view"), view);
      gl.uniform1f(uloc(progPath, "u_px"), px);
      gl.uniform1f(uloc(progPath, "u_nowX"), nowX);
      gl.uniform1f(uloc(progPath, "u_fade"), useHdr ? 0.0 : 1.0);
      var p0 = loc(progPath, "a_t");
      var p1 = loc(progPath, "a_ratio");
      gl.bindBuffer(gl.ARRAY_BUFFER, bufPathT);
      gl.enableVertexAttribArray(p0);
      gl.vertexAttribPointer(p0, 1, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufPathR);
      gl.enableVertexAttribArray(p1);
      gl.vertexAttribPointer(p1, 1, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, pathCount);
    }

    /* faint now + horizon */
    var y0 = priceToNdcY(state.lo, state.lo, state.hi);
    var y1 = priceToNdcY(state.hi, state.lo, state.hi);
    var nx = nowX * 2 - 1;
    var hy = priceToNdcY(px, state.lo, state.hi);
    var nowVerts = new Float32Array([
      nx, y0, nx, y1,
      -1, hy, 1, hy
    ]);
    gl.useProgram(progFlat);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufNow);
    gl.bufferData(gl.ARRAY_BUFFER, nowVerts, gl.DYNAMIC_DRAW);
    var lx = loc(progFlat, "a_xy");
    gl.enableVertexAttribArray(lx);
    gl.vertexAttribPointer(lx, 2, gl.FLOAT, false, 0, 0);
    gl.uniform4f(uloc(progFlat, "u_color"), 0.60, 1.0, 0.97, 0.16);
    gl.drawArrays(gl.LINES, 0, 2);
    gl.uniform4f(uloc(progFlat, "u_color"), 0.60, 1.0, 0.97, 0.06);
    gl.drawArrays(gl.LINES, 2, 2);

    /* origin glow only as a soft hook in 8-bit mode; HDR gets this from stacked paths */
    if (!useHdr) {
      gl.useProgram(progGlow);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufGlow);
      var gu = loc(progGlow, "a_uv");
      gl.enableVertexAttribArray(gu);
      gl.vertexAttribPointer(gu, 2, gl.FLOAT, false, 0, 0);
      gl.uniform2f(uloc(progGlow, "u_pos"), nx, hy);
      gl.uniform2f(uloc(progGlow, "u_size"), 18 * 2 / canvas.width, 14 * 2 / canvas.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    if (histCount > 2) {
      gl.useProgram(progFlat);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufHist);
      gl.enableVertexAttribArray(lx);
      gl.vertexAttribPointer(lx, 2, gl.FLOAT, false, 0, 0);
      if (useHdr) {
        gl.uniform4f(uloc(progFlat, "u_color"), 0.486, 1.0, 0.961, 0.55);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, histCount);
        gl.uniform4f(uloc(progFlat, "u_color"), 0.486, 1.0, 0.961, 1.2);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, histCount);
      } else {
        gl.uniform4f(uloc(progFlat, "u_color"), 0.49, 1.0, 0.96, 0.28);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, histCount);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform4f(uloc(progFlat, "u_color"), 0.49, 1.0, 0.96, 1.0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, histCount);
      }
    }

    if (useHdr) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.disable(gl.BLEND);
      gl.useProgram(progTone);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, hdr.tex);
      gl.uniform1i(uloc(progTone, "u_hdr"), 0);
      gl.uniform1f(uloc(progTone, "u_scale"), 2.15);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufGlow);
      var tu = loc(progTone, "a_uv");
      gl.enableVertexAttribArray(tu);
      gl.vertexAttribPointer(tu, 2, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.enable(gl.BLEND);
    }
  }

  function loop() {
    draw();
    requestAnimationFrame(loop);
  }

  var pollMs = 8000;
  async function pollFallback() {
    try {
      var stale = !state.liveTs || (Date.now() - state.liveTs > 2500);
      var wsDown = !state.ws || state.ws.readyState !== 1;
      if (wsDown || stale) await fetchMids();
      if (wsDown) {
        var hist = await fetchCache();
        if (hist) applyHist(hist);
      }
    } catch (e) { /* keep last frame */ }
  }

  async function start() {
    try {
      var hist = await fetchHttpHistory();
      applyHist(hist);
      try { await fetchMids(); } catch (e) {}
    } catch (e) {}
    maybeReseed();
    connectWs();
    requestAnimationFrame(loop);
    setInterval(function () {
      maybeReseed();
      pollFallback();
    }, pollMs);
  }

  window.addEventListener("resize", function () { resize(); });
  start();
})();
