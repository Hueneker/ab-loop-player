// Minimal pure-JS runner for the static transcription graph (graph.json + weights.bin).
// No WebAssembly, no external engine. Works in browsers, Web Workers and node.
(function (root) {
  const T = (d, s) => ({ d, s });
  const size = s => s.reduce((a, b) => a * b, 1);
  const stridesOf = s => { const r = new Array(s.length); let k = 1; for (let i = s.length - 1; i >= 0; i--) { r[i] = k; k *= s[i]; } return r; };
  const ax = (a, n) => (a < 0 ? a + n : a);

  function bcast(a, b, f) {
    const n = Math.max(a.s.length, b.s.length);
    const sa = Array(n - a.s.length).fill(1).concat(a.s), sb = Array(n - b.s.length).fill(1).concat(b.s);
    const so = sa.map((x, i) => Math.max(x, sb[i])), N = size(so), out = new Float32Array(N);
    if (a.d.length === N && b.d.length === N) { for (let i = 0; i < N; i++) out[i] = f(a.d[i], b.d[i]); return T(out, so); }
    if (b.d.length === 1) { const v = b.d[0]; for (let i = 0; i < N; i++) out[i] = f(a.d[i], v); return T(out, so); }
    if (a.d.length === 1) { const v = a.d[0]; for (let i = 0; i < N; i++) out[i] = f(v, b.d[i]); return T(out, so); }
    const ta = stridesOf(sa).map((x, i) => (sa[i] === 1 ? 0 : x)), tb = stridesOf(sb).map((x, i) => (sb[i] === 1 ? 0 : x)), to = stridesOf(so);
    for (let i = 0; i < N; i++) {
      let r = i, ia = 0, ib = 0;
      for (let k = 0; k < n; k++) { const c = Math.floor(r / to[k]); r -= c * to[k]; ia += c * ta[k]; ib += c * tb[k]; }
      out[i] = f(a.d[ia], b.d[ib]);
    }
    return T(out, so);
  }
  const unary = f => x => { const o = new Float32Array(x.d.length); for (let i = 0; i < o.length; i++) o[i] = f(x.d[i]); return T(o, x.s.slice()); };

  function transpose(x, perm) {
    const s = x.s, so = perm.map(p => s[p]), ti = stridesOf(s), N = x.d.length, out = new Float32Array(N), n = s.length;
    const st = perm.map(p => ti[p]), idx = new Array(n).fill(0);
    for (let o = 0; o < N; o++) {
      let off = 0; for (let k = 0; k < n; k++) off += idx[k] * st[k];
      out[o] = x.d[off];
      for (let k = n - 1; k >= 0; k--) { if (++idx[k] < so[k]) break; idx[k] = 0; }
    }
    return T(out, so);
  }
  function pad(x, pads, mode, cval) {
    const n = x.s.length, b = pads.slice(0, n), e = pads.slice(n), so = x.s.map((v, i) => v + b[i] + e[i]);
    const out = new Float32Array(size(so)).fill(cval || 0), ti = stridesOf(x.s), N = out.length, idx = new Array(n).fill(0);
    for (let o = 0; o < N; o++) {
      let off = 0, ok = true;
      for (let k = 0; k < n; k++) {
        let i = idx[k] - b[k];
        if (i < 0 || i >= x.s[k]) { if (mode === 'reflect') { const L = x.s[k]; while (i < 0 || i >= L) i = i < 0 ? -i : 2 * (L - 1) - i; } else { ok = false; break; } }
        off += i * ti[k];
      }
      if (ok) out[o] = x.d[off];
      for (let k = n - 1; k >= 0; k--) { if (++idx[k] < so[k]) break; idx[k] = 0; }
    }
    return T(out, so);
  }
  function slice(x, starts, ends, axes, steps) {
    const n = x.s.length, st = new Array(n).fill(0), en = x.s.slice(), sp = new Array(n).fill(1);
    axes = axes || starts.map((_, i) => i);
    axes.forEach((a0, j) => {
      const a = ax(a0, n), L = x.s[a], step = steps ? steps[j] : 1;
      let s0 = starts[j], e0 = ends[j];
      if (s0 < 0) s0 += L; if (e0 < 0) e0 += L;
      if (step > 0) { s0 = Math.max(0, Math.min(L, s0)); e0 = Math.max(0, Math.min(L, e0)); }
      else { s0 = Math.max(-1, Math.min(L - 1, s0)); e0 = Math.max(-1, Math.min(L - 1, e0)); }
      st[a] = s0; en[a] = e0; sp[a] = step;
    });
    const so = x.s.map((_, k) => Math.max(0, Math.ceil((en[k] - st[k]) / sp[k]))), ti = stridesOf(x.s), N = size(so), out = new Float32Array(N), idx = new Array(n).fill(0);
    for (let o = 0; o < N; o++) {
      let off = 0; for (let k = 0; k < n; k++) off += (st[k] + idx[k] * sp[k]) * ti[k];
      out[o] = x.d[off];
      for (let k = n - 1; k >= 0; k--) { if (++idx[k] < so[k]) break; idx[k] = 0; }
    }
    return T(out, so);
  }
  function concat(xs, a0) {
    const n = xs[0].s.length, a = ax(a0, n), so = xs[0].s.slice(); so[a] = xs.reduce((t, x) => t + x.s[a], 0);
    const outer = size(so.slice(0, a)), out = new Float32Array(size(so)); let o = 0;
    for (let i = 0; i < outer; i++) for (const x of xs) { const blk = size(x.s.slice(a)); out.set(x.d.subarray(i * blk, (i + 1) * blk), o); o += blk; }
    return T(out, so);
  }
  function reduce(x, axes, keep, f, init) {
    const n = x.s.length; axes = (axes && axes.length ? axes : x.s.map((_, i) => i)).map(a => ax(a, n));
    const so = x.s.map((v, i) => (axes.includes(i) ? 1 : v)), to = stridesOf(so), ti = stridesOf(x.s);
    const out = new Float32Array(size(so)).fill(init), idx = new Array(n).fill(0);
    for (let i = 0; i < x.d.length; i++) {
      let o = 0; for (let k = 0; k < n; k++) if (!axes.includes(k)) o += idx[k] * to[k];
      out[o] = f(out[o], x.d[i]);
      for (let k = n - 1; k >= 0; k--) { if (++idx[k] < x.s[k]) break; idx[k] = 0; }
    }
    return T(out, keep ? so : so.filter((_, i) => !axes.includes(i)));
  }
  function conv(x, w, b, a) {
    const [N, C, H, W] = x.s, [M, Cg, KH, KW] = w.s, G = a.group || 1;
    const [sh, sw] = a.strides || [1, 1], [dh, dw] = a.dilations || [1, 1], p = a.pads || [0, 0, 0, 0];
    const OH = Math.floor((H + p[0] + p[2] - dh * (KH - 1) - 1) / sh) + 1, OW = Math.floor((W + p[1] + p[3] - dw * (KW - 1) - 1) / sw) + 1;
    const out = new Float32Array(N * M * OH * OW), Mg = M / G, X = x.d, Wt = w.d;
    for (let n = 0; n < N; n++) for (let m = 0; m < M; m++) {
      const g = Math.floor(m / Mg), ob = (n * M + m) * OH * OW, bias = b ? b.d[m] : 0;
      out.fill(bias, ob, ob + OH * OW);
      for (let c = 0; c < Cg; c++) {
        const xc = (n * C + g * Cg + c) * H * W;
        for (let kh = 0; kh < KH; kh++) for (let kw = 0; kw < KW; kw++) {
          const wv = Wt[((m * Cg + c) * KH + kh) * KW + kw]; if (wv === 0) continue;
          const ow0 = Math.max(0, Math.ceil((p[1] - kw * dw) / sw)), ow1 = Math.min(OW, Math.floor((W - 1 + p[1] - kw * dw) / sw) + 1);
          for (let oh = 0; oh < OH; oh++) {
            const ih = oh * sh - p[0] + kh * dh; if (ih < 0 || ih >= H) continue;
            const xr = xc + ih * W - p[1] + kw * dw, orow = ob + oh * OW;
            for (let ow = ow0; ow < ow1; ow++) out[orow + ow] += wv * X[xr + ow * sw];
          }
        }
      }
    }
    return T(out, [N, M, OH, OW]);
  }

  function load(graph, weights) {
    const C = {};
    for (const [k, v] of Object.entries(graph.consts)) C[k] = v.f ? T(weights.subarray(v.f[0], v.f[0] + size(v.f[1])), v.f[1]) : T(v.i, v.s);
    return function run(input) {
      const E = Object.assign({}, C); E[graph.input] = T(input, [1, input.length, 1]);
      const ints = t => Array.from(t.d, Number);
      for (const nd of graph.nodes) {
        const i = nd.in.map(k => (k ? E[k] : null)), a = nd.a; let r;
        switch (nd.op) {
          case 'Reshape': { const sh = ints(i[1]).map((v, k) => (v === 0 ? i[0].s[k] : v)); const neg = sh.indexOf(-1); if (neg >= 0) sh[neg] = i[0].d.length / -size(sh); r = T(i[0].d, sh); break; }
          case 'Unsqueeze': { const ax0 = i[1] ? ints(i[1]) : a.axes, n = i[0].s.length + ax0.length, sh = i[0].s.slice(); ax0.map(v => ax(v, n)).sort((p, q) => p - q).forEach(v => sh.splice(v, 0, 1)); r = T(i[0].d, sh); break; }
          case 'Transpose': r = transpose(i[0], a.perm); break;
          case 'Concat': r = concat(i, a.axis); break;
          case 'Slice': r = slice(i[0], ints(i[1]), ints(i[2]), i[3] ? ints(i[3]) : null, i[4] ? ints(i[4]) : null); break;
          case 'Pad': r = pad(i[0], ints(i[1]), a.mode || 'constant', i[2] ? i[2].d[0] : 0); break;
          case 'Conv': r = conv(i[0], i[1], i[2], a); break;
          case 'Neg': r = unary(v => -v)(i[0]); break;
          case 'Relu': r = unary(v => (v > 0 ? v : 0))(i[0]); break;
          case 'Sigmoid': r = unary(v => 1 / (1 + Math.exp(-v)))(i[0]); break;
          case 'Sqrt': r = unary(Math.sqrt)(i[0]); break;
          case 'Log': r = unary(Math.log)(i[0]); break;
          case 'Mul': r = bcast(i[0], i[1], (p, q) => p * q); break;
          case 'Add': r = bcast(i[0], i[1], (p, q) => p + q); break;
          case 'Sub': r = bcast(i[0], i[1], (p, q) => p - q); break;
          case 'Div': r = bcast(i[0], i[1], (p, q) => p / q); break;
          case 'Equal': r = bcast(i[0], i[1], (p, q) => (p === q ? 1 : 0)); break;
          case 'Where': r = bcast(bcast(i[0], i[1], (c, x) => (c ? x : NaN)), i[2], (x, y) => (Number.isNaN(x) ? y : x)); break;
          case 'ReduceSum': { const axs = i[1] ? ints(i[1]) : a.axes; r = reduce(i[0], axs, a.keepdims !== 0, (s, v) => s + v, 0); break; }
          case 'ReduceMin': r = reduce(i[0], a.axes, a.keepdims !== 0, Math.min, Infinity); break;
          case 'ReduceMax': r = reduce(i[0], a.axes, a.keepdims !== 0, Math.max, -Infinity); break;
          default: throw new Error('unsupported op ' + nd.op);
        }
        E[nd.out[0]] = r;
      }
      return { note: E[graph.outputs.note].d, onset: E[graph.outputs.onset].d };
    };
  }
  const api = { load };
  if (typeof module !== 'undefined') module.exports = api; else root.NN = api;
})(typeof self !== 'undefined' ? self : globalThis);
