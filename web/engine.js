// Transcription engine: shared by the page (window.Engine) and node tests (module.exports).
(function (root) {
  const SR = 22050, HOP = 256, WIN = 43844, NF = 172, KEEP0 = 43, KEEP = 86, FPS = SR / HOP;

  // ---- model I/O ---------------------------------------------------------
  function windowsOf(audio) {
    const pad = new Float32Array(KEEP0 * HOP + audio.length + WIN);
    pad.set(audio, KEEP0 * HOP);
    const starts = [];
    for (let i = 0; i < audio.length; i += KEEP * HOP) starts.push(i);
    const nT = Math.floor(audio.length / HOP) + 1;
    return { pad, starts, nT };
  }
  // runOne(windowFloat32) -> Promise<{note, onset}> (each 172*88); `par` windows are processed concurrently
  async function infer(audio, runOne, onProgress, par = 1) {
    const { pad, starts, nT } = windowsOf(audio);
    const note = new Float32Array(starts.length * KEEP * 88), onset = new Float32Array(note.length);
    let next = 0, done = 0;
    async function lane() {
      while (next < starts.length) {
        const j = next++, x = pad.slice(starts[j], starts[j] + WIN), o = await runOne(x);
        note.set(o.note.subarray(KEEP0 * 88, (KEEP0 + KEEP) * 88), j * KEEP * 88);
        onset.set(o.onset.subarray(KEEP0 * 88, (KEEP0 + KEEP) * 88), j * KEEP * 88);
        done++; if (onProgress) onProgress(done / starts.length);
      }
    }
    await Promise.all(Array.from({ length: Math.max(1, par) }, lane));
    return { note: note.subarray(0, nT * 88), onset: onset.subarray(0, nT * 88), nT };
  }

  // ---- Basic Pitch note creation (port of output_to_notes_polyphonic) -----
  function notesFrom(out, onTh = 0.5, frTh = 0.3, minLen = 11, tol = 11) {
    const T = out.nT, F = 88, fr = out.note;
    const on = Float32Array.from(out.onset);
    // inferred onsets
    const diff = new Float32Array(T * F); let mx = 0, mo = 0;
    for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) {
      const v = fr[t * F + f];
      const d1 = v - (t >= 1 ? fr[(t - 1) * F + f] : 0), d2 = v - (t >= 2 ? fr[(t - 2) * F + f] : 0);
      let d = Math.min(d1, d2); if (d < 0 || t < 2) d = 0;
      diff[t * F + f] = d; if (d > mx) mx = d; if (on[t * F + f] > mo) mo = on[t * F + f];
    }
    if (mx > 0) for (let i = 0; i < on.length; i++) on[i] = Math.max(on[i], mo * diff[i] / mx);
    const peaks = [];
    for (let t = 1; t < T - 1; t++) for (let f = 0; f < F; f++) {
      const v = on[t * F + f];
      if (v >= onTh && v > on[(t - 1) * F + f] && v > on[(t + 1) * F + f]) peaks.push([t, f]);
    }
    // numpy order reversed: descending time, then descending freq
    peaks.sort((a, b) => b[0] - a[0] || b[1] - a[1]);
    const rem = Float32Array.from(fr), ev = [];
    for (const [s, f] of peaks) {
      if (s >= T - 1) continue;
      let i = s + 1, k = 0;
      while (i < T - 1 && k < tol) { k = rem[i * F + f] < frTh ? k + 1 : 0; i++; }
      i -= k;
      if (i - s <= minLen) continue;
      for (let t = s; t < i; t++) { rem[t * F + f] = 0; if (f < 87) rem[t * F + f + 1] = 0; if (f > 0) rem[t * F + f - 1] = 0; }
      ev.push([s, i, f + 21]);
    }
    // melodia trick: visit cells in descending energy (values only ever drop to 0)
    const idx = [];
    for (let i = 0; i < rem.length; i++) if (rem[i] > frTh) idx.push(i);
    idx.sort((a, b) => rem[b] - rem[a]);
    for (const c of idx) {
      if (rem[c] <= frTh) continue;
      const m = Math.floor(c / F), f = c % F; rem[c] = 0;
      let i = m + 1, k = 0;
      while (i < T - 1 && k < tol) {
        k = rem[i * F + f] < frTh ? k + 1 : 0;
        rem[i * F + f] = 0; if (f < 87) rem[i * F + f + 1] = 0; if (f > 0) rem[i * F + f - 1] = 0; i++;
      }
      const e = i - 1 - k;
      i = m - 1; k = 0;
      while (i > 0 && k < tol) {
        k = rem[i * F + f] < frTh ? k + 1 : 0;
        rem[i * F + f] = 0; if (f < 87) rem[i * F + f + 1] = 0; if (f > 0) rem[i * F + f - 1] = 0; i--;
      }
      const s = i + 1 + k;
      if (e - s <= minLen) continue;
      ev.push([s, e, f + 21]);
    }
    return ev.map(([s, e, p]) => ({ t0: s / FPS, t1: e / FPS, p })).sort((a, b) => a.t0 - b.t0 || a.p - b.p);
  }

  // ---- tempo ---------------------------------------------------------------
  function estimateTempo(notes) {
    if (notes.length < 8) return { bpm: 120, t0: notes.length ? notes[0].t0 : 0 };
    const res = 0.01, L = Math.ceil((notes[notes.length - 1].t0 + 1) / res), env = new Float32Array(L);
    for (const n of notes) { const i = Math.round(n.t0 / res); for (let d = -2; d <= 2; d++) if (env[i + d] !== undefined) env[i + d] += 1 - Math.abs(d) * 0.3; }
    let best = 0, bpm = 120;
    for (let b = 60; b <= 220; b += 0.5) {
      const lag = 60 / b / res; let s = 0;
      for (let i = 0; i + lag * 2 < L; i++) s += env[i] * (env[Math.round(i + lag)] + 0.5 * env[Math.round(i + 2 * lag)]);
      s *= Math.exp(-0.5 * Math.log2(b / 120) ** 2 / 0.6 ** 2); // prefer ~120
      if (s > best) { best = s; bpm = b; }
    }
    // phase: grid offset that best fits onsets
    const beat = 60 / bpm; let bp = 0, bs = -1;
    for (let ph = 0; ph < beat; ph += 0.01) {
      let s = 0; for (const n of notes) { const r = ((n.t0 - ph) / beat * 4) % 1; s += Math.cos(2 * Math.PI * r); }
      if (s > bs) { bs = s; bp = ph; }
    }
    return { bpm, t0: bp };
  }

  // ---- MusicXML --------------------------------------------------------------
  const MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  function keyFifths(notes) {
    const h = new Array(12).fill(0); for (const n of notes) h[n.p % 12] += Math.min(1, n.t1 - n.t0) + 0.2;
    let best = -1e9, tonic = 0;
    for (let k = 0; k < 12; k++) { let s = 0; for (let i = 0; i < 12; i++) s += h[(i + k) % 12] * MAJ[i]; if (s > best) { best = s; tonic = k; } }
    const f = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5][tonic];
    return f === 6 ? -6 : f;
  }
  function spell(p, fifths) {
    const pc = p % 12, oct = Math.floor(p / 12) - 1;
    const sharp = [['C', 0], ['C', 1], ['D', 0], ['D', 1], ['E', 0], ['F', 0], ['F', 1], ['G', 0], ['G', 1], ['A', 0], ['A', 1], ['B', 0]];
    const flat = [['C', 0], ['D', -1], ['D', 0], ['E', -1], ['E', 0], ['F', 0], ['G', -1], ['G', 0], ['A', -1], ['A', 0], ['B', -1], ['B', 0]];
    const [s, a] = (fifths < 0 ? flat : sharp)[pc];
    return { step: s, alter: a, octave: oct };
  }
  const TYPES = { 16: ['whole', 0], 12: ['half', 1], 8: ['half', 0], 6: ['quarter', 1], 4: ['quarter', 0], 3: ['eighth', 1], 2: ['eighth', 0], 1: ['16th', 0] };
  const pieces = d => { const out = []; for (const v of [16, 12, 8, 6, 4, 3, 2, 1]) while (d >= v) { out.push(v); d -= v; } return out; };

  // ---- chord symbols: template matching on duration-weighted pitch classes --
  const CHORDS = [ // [suffix, MusicXML kind, intervals, complexity]
    ['', 'major', [0, 4, 7], 0], ['m', 'minor', [0, 3, 7], 0], ['7', 'dominant', [0, 4, 7, 10], 1],
    ['maj7', 'major-seventh', [0, 4, 7, 11], 1], ['m7', 'minor-seventh', [0, 3, 7, 10], 1],
    ['6', 'major-sixth', [0, 4, 7, 9], 1], ['m6', 'minor-sixth', [0, 3, 7, 9], 1.2],
    ['m7b5', 'half-diminished', [0, 3, 6, 10], 1.3], ['dim7', 'diminished-seventh', [0, 3, 6, 9], 1.5],
    ['dim', 'diminished', [0, 3, 6], 1], ['sus4', 'suspended-fourth', [0, 5, 7], 1.2],
    ['aug', 'augmented', [0, 4, 8], 1.5], ['mMaj7', 'major-minor', [0, 3, 7, 11], 2]];
  function detectChords(ev, total, unit) {
    const res = []; let prev = '';
    for (let S = 0; S < total; S += unit) {
      const E = S + unit, w = new Array(12).fill(0); let bass = null, tot = 0;
      for (const e of ev) {
        const ov = Math.min(e.e, E) - Math.max(e.s, S); if (ov <= 0) continue;
        const v = ov * (e.s >= S ? 1.3 : 1) * (e.p < 55 ? 1.4 : 1); w[e.p % 12] += v; tot += v;
        if (!bass || e.p < bass.p) bass = e;
      }
      if (tot < unit * 0.5) continue; // too little sound to name a chord
      let best = null;
      for (let r = 0; r < 12; r++) for (const [suf, kind, iv, cx] of CHORDS) {
        let inside = 0; const pcs = iv.map(i => (r + i) % 12);
        pcs.forEach((pc, j) => { inside += w[pc] * (j === 0 ? 1.1 : 1); });
        const missing = pcs.filter(pc => w[pc] === 0).length;
        let sc = (inside - 0.8 * (tot - pcs.reduce((a, pc) => a + w[pc], 0))) / tot - 0.12 * missing - 0.03 * cx;
        if (bass && bass.p % 12 === r) sc += 0.25;
        if (!best || sc > best.sc) best = { sc, r, suf, kind };
      }
      const name = best.r + best.suf;
      if (name !== prev) { res.push({ pos: S, root: best.r, kind: best.kind, suf: best.suf }); prev = name; }
    }
    return res;
  }
  const ROOTS_FLAT = [['C', 0], ['D', -1], ['D', 0], ['E', -1], ['E', 0], ['F', 0], ['F', 1], ['G', 0], ['A', -1], ['A', 0], ['B', -1], ['B', 0]];
  const ROOTS_SHARP = [['C', 0], ['C', 1], ['D', 0], ['D', 1], ['E', 0], ['F', 0], ['F', 1], ['G', 0], ['G', 1], ['A', 0], ['A', 1], ['B', 0]];
  const chordName = (c, fifths) => { const [st, al] = (fifths >= 3 ? ROOTS_SHARP : ROOTS_FLAT)[c.root]; return st + (al > 0 ? '#' : al < 0 ? 'b' : '') + c.suf; };

  // ---- MusicXML: per-beat grid (16th / 32nd / swing 8ths / 8th- and 16th-triplets), tuplets, grace notes ----
  const U = 24, BAR = 96, DZ = 1.2;
  const BIN = [96, 72, 48, 36, 24, 18, 12, 9, 6, 3];
  const TYB = { 96: ['whole', 0], 72: ['half', 1], 48: ['half', 0], 36: ['quarter', 1], 24: ['quarter', 0], 18: ['eighth', 1], 12: ['eighth', 0], 9: ['16th', 1], 6: ['16th', 0], 3: ['32nd', 0] };
  const TYT = { 16: 'quarter', 8: 'eighth', 4: '16th' };
  // grid candidates: map a beat fraction (0..1) to units, ideal position for error, penalty per onset
  const GRIDS = {
    g6: { map: f => Math.round(f * 4) * 6, ideal: f => Math.round(f * 4) / 4, pen: 0, end: 6 },
    sw: { map: f => (f < 0.33 ? 0 : f < 0.86 ? 12 : 24), ideal: f => (f < 0.33 ? 0 : f < 0.86 ? 2 / 3 : 1), pen: 0.6, end: 6 },
    g3: { map: f => Math.round(f * 8) * 3, ideal: f => Math.round(f * 8) / 8, pen: 1.6, end: 3 },
    t8: { map: f => Math.round(f * 3) * 8, ideal: f => Math.round(f * 3) / 3, pen: 1.0, end: 8, tri: 8 },
    t4: { map: f => Math.round(f * 6) * 4, ideal: f => Math.round(f * 6) / 6, pen: 1.3, end: 4, tri: 4 }
  };
  function toMusicXML(notes, opt) {
    const { bpm, t0, split = 60, title = '채보 결과', chords = true, chordUnit = 8 } = opt, mark = Math.round(opt.markBpm || bpm);
    const qs = 60 / bpm, fifths = keyFifths(notes), staffOf = p => (p >= split ? 1 : 2);
    const N = notes.map(n => ({ ...n, x0: (n.t0 - t0) / qs, x1: (n.t1 - t0) / qs })).filter(n => n.x1 > 0).sort((a, b) => a.x0 - b.x0 || a.p - b.p);
    // grace notes: very short note right before another note in the same hand (turns, ornaments)
    for (let i = 0; i < N.length; i++) {
      const n = N[i], st = staffOf(n.p), dur = n.t1 - n.t0; if (dur >= 0.07) continue;
      if (N.some((m, j) => j !== i && staffOf(m.p) === st && Math.abs(m.t0 - n.t0) < 0.02)) continue; // part of a chord
      const nx = N.find((m, j) => j > i && staffOf(m.p) === st && m.t0 > n.t0 + 0.015);
      const pv = N.slice(0, i).reverse().find(m => staffOf(m.p) === st && m.t0 < n.t0 - 0.015);
      const isolated = !pv || n.t0 - pv.t0 > 0.09 || pv.t1 - pv.t0 >= 0.07 || pv.graceOf; // ornament, not part of a fast run
      if (nx && isolated && nx.t0 - n.t0 < 0.09 && nx.t1 - nx.t0 >= Math.max(0.12, 2.5 * dur)) n.graceOf = nx;
    }
    // choose a grid per beat from the onsets falling in it
    const byBeat = new Map();
    for (const n of N) { if (n.graceOf) continue; const b = Math.floor(Math.max(0, n.x0) + 1e-6); if (!byBeat.has(b)) byBeat.set(b, []); byBeat.get(b).push(Math.max(0, n.x0) - b); }
    const gridOf = new Map();
    for (const [b, fr] of byBeat) {
      let best = 'g6', bc = Infinity;
      for (const [k, g] of Object.entries(GRIDS)) {
        let c = g.pen * fr.length; for (const f of fr) { const e = (f - g.ideal(f)) * U; c += e * e; } // a finer grid must beat the coarse one by more than timing jitter would
        if (k === 'sw' && !fr.some(f => f > 0.5 && f < 0.8)) c += 99; // swing only when there is an off-beat ~2/3
        if (c < bc - 1e-9) { bc = c; best = k; }
      }
      gridOf.set(b, best);
    }
    const G = b => GRIDS[gridOf.get(b) || 'g6'];
    const qOn = x => { x = Math.max(0, x); const b = Math.floor(x + 1e-6); return b * U + G(b).map(x - b); };
    const qEnd = x => { const b = Math.floor(x + 1e-6), g = G(b), step = g.end; return b * U + Math.round((x - b) * U / step) * step; };
    const ev = [], grace = [];
    for (const n of N) { if (n.graceOf) { grace.push(n); continue; } const s = qOn(n.x0), e = Math.max(s + G(Math.floor(s / U)).end, qEnd(n.x1)); n.qs = s; ev.push({ s, e, p: n.p }); }
    const total = Math.max(BAR, Math.ceil((Math.max(0, ...ev.map(e => e.e)) + 1) / BAR) * BAR), nMeas = total / BAR;
    // chord symbols (computed on a 16th grid, positions converted to units)
    const ev16 = ev.map(e => ({ s: Math.floor(e.s / 6), e: Math.max(Math.floor(e.s / 6) + 1, Math.round(e.e / 6)), p: e.p }));
    const CH = chords ? detectChords(ev16, total / 6, chordUnit).map(c => ({ ...c, u: c.pos * 6 })) : [], cuts = new Set(CH.map(c => c.u));
    const isTri = b => !!G(b).tri;
    function staffSegs(staff) {
      const es = ev.filter(e => staffOf(e.p) === staff);
      const by = new Map(); for (const e of es) { if (!by.has(e.s)) by.set(e.s, []); by.get(e.s).push(e); }
      const starts = [...by.keys()].sort((a, b) => a - b), segs = []; let cur = 0;
      starts.forEach((s, i) => {
        if (s < cur) return;
        if (s > cur) segs.push({ s: cur, d: s - cur, ps: null });
        const next = i + 1 < starts.length ? starts[i + 1] : total;
        const end = Math.min(next, Math.max(...by.get(s).map(e => e.e)));
        const ps = [...new Set(by.get(s).map(e => e.p))].sort((a, b) => a - b);
        segs.push({ s, d: Math.max(1, end - s), ps }); cur = s + Math.max(1, end - s);
      });
      if (cur < total) segs.push({ s: cur, d: total - cur, ps: null });
      const out = [];
      for (const g of segs) {
        let s = g.s, left = g.d, first = true;
        while (left > 0) {
          const b = Math.floor(s / U); let room = BAR - (s % BAR);
          // cut at beat edges of triplet beats, and (treble) at chord-symbol positions
          for (let c = s + 1; c < s + room; c++) {
            const atBeat = c % U === 0 && (isTri(c / U) || isTri(c / U - 1));
            if (atBeat || (staff === 1 && cuts.has(c))) { room = c - s; break; }
          }
          if (isTri(b) && (b + 1) * U - s < room) room = (b + 1) * U - s;
          const take = Math.min(left, room), tri = isTri(b) && take < U ? G(b).tri : 0, pcs = [];
          let r = take;
          if (tri) { for (const v of (tri === 8 ? [16, 8] : [16, 8, 4])) while (r >= v) { pcs.push(v); r -= v; } }
          else for (const v of BIN) while (r >= v) { pcs.push(v); r -= v; }
          if (r > 0) pcs.push(r); // safety: should not happen
          pcs.forEach((d, k) => { out.push({ s, d, ps: g.ps, tri: tri && TYT[d] ? tri : 0, segStart: first && k === 0, tieStart: !!g.ps && (k < pcs.length - 1 || left > take) }); s += d; });
          first = false; left -= take;
        }
      }
      for (let i = 0; i < out.length; i++) out[i].tieStop = !!out[i].ps && i > 0 && out[i - 1].tieStart && out[i - 1].ps === out[i].ps;
      // tuplet brackets: first/last triplet piece in each beat
      for (let i = 0; i < out.length; i++) if (out[i].tri) {
        const b = Math.floor(out[i].s / U), prev = out[i - 1], nxt = out[i + 1];
        out[i].tupStart = !(prev && prev.tri && Math.floor(prev.s / U) === b);
        out[i].tupStop = !(nxt && nxt.tri && Math.floor(nxt.s / U) === b);
      }
      return out;
    }
    const S = [staffSegs(1), staffSegs(2)];
    // attach grace notes to the segment their main note starts
    const graceAt = [new Map(), new Map()];
    for (const gn of grace) { const st = staffOf(gn.p) - 1, key = gn.graceOf.qs; if (key === undefined) continue; if (!graceAt[st].has(key)) graceAt[st].set(key, []); graceAt[st].get(key).push(gn.p); }
    const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' }[c]));
    const pitchXML = p => { const sp = spell(p, fifths); return `<pitch><step>${sp.step}</step>${sp.alter ? `<alter>${sp.alter}</alter>` : ''}<octave>${sp.octave}</octave></pitch>`; };
    const noteXML = (g, staff) => {
      const tm = g.tri ? '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>' : '';
      const [type, dot] = g.tri ? [TYT[g.d], 0] : (TYB[g.d] || ['16th', 0]);
      const tup = (g.tupStart ? '<tuplet type="start" bracket="yes"/>' : '') + (g.tupStop ? '<tuplet type="stop"/>' : '');
      const common = `<duration>${g.d}</duration>`, tail = `<voice>${staff}</voice><type>${type}</type>${dot ? '<dot/>' : ''}${tm}<staff>${staff}</staff>`;
      let pre = '';
      const gl = g.ps && g.segStart ? graceAt[staff - 1].get(g.s) : null;
      if (gl) pre = gl.map(p => `<note><grace slash="yes"/>${pitchXML(p)}<voice>${staff}</voice><type>16th</type><staff>${staff}</staff></note>`).join('');
      if (!g.ps) return g.d === BAR ? `<note><rest measure="yes"/>${common}<voice>${staff}</voice><staff>${staff}</staff></note>` : `<note><rest/>${common}${tail}${tup ? `<notations>${tup}</notations>` : ''}</note>`;
      return pre + g.ps.map((p, i) => {
        const ties = (g.tieStop ? '<tie type="stop"/>' : '') + (g.tieStart ? '<tie type="start"/>' : '');
        const nots = (g.tieStop ? '<tied type="stop"/>' : '') + (g.tieStart ? '<tied type="start"/>' : '') + (i === 0 ? tup : '');
        return `<note>${i ? '<chord/>' : ''}${pitchXML(p)}${common}${ties}${tail}${nots ? `<notations>${nots}</notations>` : ''}</note>`;
      }).join('');
    };
    let parts = '';
    for (let m = 0; m < nMeas; m++) {
      let x = `<measure number="${m + 1}">`;
      if (m === 0) x += `<attributes><divisions>${U}</divisions><key><fifths>${fifths}</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves><clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes><direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>${mark}</per-minute></metronome></direction-type><sound tempo="${mark}"/></direction>`;
      S.forEach((segs, k) => {
        if (k === 1) x += `<backup><duration>${BAR}</duration></backup>`;
        x += segs.filter(g => g.s >= m * BAR && g.s < (m + 1) * BAR).map(g => {
          const c = k === 0 ? CH.find(h => h.u === g.s) : null;
          if (!c) return noteXML(g, k + 1);
          const [st, al] = (fifths >= 3 ? ROOTS_SHARP : ROOTS_FLAT)[c.root];
          return `<harmony print-frame="no"><root><root-step>${st}</root-step>${al ? `<root-alter>${al}</root-alter>` : ''}</root><kind text="${c.suf}">${c.kind}</kind></harmony>` + noteXML(g, k + 1);
        }).join('');
      });
      parts += x + '</measure>';
    }
    return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0"><work><work-title>${esc(title)}</work-title></work><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">${parts}</part></score-partwise>`;
  }

  // ---- MIDI (performance timing) ------------------------------------------
  function toMidi(notes, bpm) {
    const ppq = 480, tps = ppq * bpm / 60, evs = [];
    for (const n of notes) { evs.push([Math.round(n.t0 * tps), 0x90, n.p, 80]); evs.push([Math.round(n.t1 * tps), 0x80, n.p, 0]); }
    evs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const vlq = v => { const b = [v & 127]; while ((v >>= 7)) b.unshift((v & 127) | 128); return b; };
    const us = Math.round(60e6 / bpm), trk = [0, 0xff, 0x51, 3, us >> 16 & 255, us >> 8 & 255, us & 255];
    let last = 0; for (const [t, c, p, v] of evs) { trk.push(...vlq(t - last), c, p, v); last = t; }
    trk.push(0, 0xff, 0x2f, 0);
    const u32 = v => [v >>> 24 & 255, v >>> 16 & 255, v >>> 8 & 255, v & 255];
    return new Uint8Array([0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, ppq >> 8, ppq & 255, 0x4d, 0x54, 0x72, 0x6b, ...u32(trk.length), ...trk]);
  }

  // ---- zip (stored) ----------------------------------------------------------
  const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
  const crc32 = d => { let c = 0xffffffff; for (const b of d) c = CRC[(c ^ b) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
  function zip(files) {
    const enc = new TextEncoder(), chunks = [], cent = []; let off = 0;
    const u16 = v => [v & 255, v >> 8 & 255], u32 = v => [v & 255, v >> 8 & 255, v >> 16 & 255, v >>> 24 & 255];
    for (const f of files) {
      const name = enc.encode(f.name), data = typeof f.data === 'string' ? enc.encode(f.data) : f.data, c = crc32(data);
      const h = [0x50, 0x4b, 3, 4, ...u16(20), ...u16(0x800), ...u16(0), 0, 0, 0x21, 0, ...u32(c), ...u32(data.length), ...u32(data.length), ...u16(name.length), ...u16(0)];
      chunks.push(new Uint8Array(h), name, data);
      cent.push(new Uint8Array([0x50, 0x4b, 1, 2, ...u16(20), ...u16(20), ...u16(0x800), ...u16(0), 0, 0, 0x21, 0, ...u32(c), ...u32(data.length), ...u32(data.length), ...u16(name.length), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...u32(off)]), name);
      off += h.length + name.length + data.length;
    }
    const cs = cent.reduce((a, b) => a + b.length, 0);
    const end = new Uint8Array([0x50, 0x4b, 5, 6, 0, 0, 0, 0, ...u16(files.length), ...u16(files.length), ...u32(cs), ...u32(off), 0, 0]);
    return new Blob([...chunks, ...cent, end], { type: 'application/zip' });
  }

  // ---- MIDI reading (format 0/1, running status, tempo map) ----------------
  function parseMidi(buf) {
    const b = new Uint8Array(buf); let p = 0;
    const u32 = () => (b[p++] << 24 | b[p++] << 16 | b[p++] << 8 | b[p++]) >>> 0, u16 = () => (b[p++] << 8) | b[p++];
    const vlq = () => { let v = 0, c; do { c = b[p++]; v = (v << 7) | (c & 127); } while (c & 128); return v; };
    if (String.fromCharCode(...b.slice(0, 4)) !== 'MThd') throw new Error('MIDI 파일이 아니에요');
    p = 4; const hl = u32(); u16(); const nt = u16(), div = u16(); p = 8 + hl;
    if (div & 0x8000) throw new Error('SMPTE 시간 형식 MIDI는 지원하지 않아요');
    const tempos = [[0, 500000]], raw = [];
    for (let t = 0; t < nt && p < b.length; t++) {
      if (String.fromCharCode(...b.slice(p, p + 4)) !== 'MTrk') break;
      p += 4; const end = u32() + p; let tick = 0, rs = 0; const open = new Map();
      while (p < end) {
        tick += vlq(); let s = b[p];
        if (s & 0x80) p++; else s = rs;
        if (s === 0xff) { const ty = b[p++], len = vlq(); if (ty === 0x51) tempos.push([tick, b[p] << 16 | b[p + 1] << 8 | b[p + 2]]); p += len; continue; }
        if (s === 0xf0 || s === 0xf7) { p += vlq(); continue; }
        rs = s; const hi = s & 0xf0, ch = s & 15;
        if (hi === 0x80 || hi === 0x90) {
          const k = b[p++], v = b[p++], key = ch * 128 + k;
          if (hi === 0x90 && v > 0) { if (!open.has(key)) open.set(key, []); open.get(key).push(tick); }
          else if (open.has(key) && open.get(key).length) raw.push([open.get(key).shift(), tick, k, ch]);
        } else p += (hi === 0xc0 || hi === 0xd0) ? 1 : 2;
      }
      p = end;
    }
    tempos.sort((x, y) => x[0] - y[0]);
    const sec = tk => { let s = 0, lt = 0, us = 500000; for (const [t0, u] of tempos) { if (t0 >= tk) break; s += (t0 - lt) * us / div / 1e6; lt = t0; us = u; } return s + (tk - lt) * us / div / 1e6; };
    const at0 = tempos.filter(t => t[0] === 0), firstTempo = at0[at0.length - 1][1];
    const mel = raw.filter(r => r[3] !== 9);
    const notes = mel.map(([a, z, k]) => ({ t0: sec(a), t1: Math.max(sec(z), sec(a) + 0.03), p: k })).sort((x, y) => x.t0 - y.t0 || x.p - y.p);
    // does the file's own beat grid mean anything? (notation-software MIDI: onsets sit on a 16th/triplet grid)
    const g16 = div / 4, g12 = div / 3, tol = div / 24;
    const onGrid = mel.filter(([a]) => { const r16 = a % g16, r12 = a % g12; return Math.min(r16, g16 - r16) <= tol || Math.min(r12, g12 - r12) <= tol; }).length;
    const gridFit = mel.length ? onGrid / mel.length : 0;
    const lastTick = Math.max(0, ...mel.map(r => r[1]));
    const beats = []; for (let k = 0; k * div <= lastTick + 2 * div; k++) beats.push(sec(k * div));
    return { notes, bpm: Math.round(60e6 / firstTempo * 10) / 10, gridFit, beats };
  }

  // ---- PDF from page images (JPEG bytes + pixel size), A4 portrait --------
  function pdfFromJpegs(pages) {
    const enc = new TextEncoder(), parts = [], offs = []; let len = 0;
    const put = x => { const u = typeof x === 'string' ? enc.encode(x) : x; parts.push(u); len += u.length; };
    const obj = (n, body) => { offs[n] = len; put(`${n} 0 obj\n`); body(); put('\nendobj\n'); };
    const W = 595.28, H = 841.89, M = 28, n = pages.length;
    put('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n');
    obj(1, () => put('<< /Type /Catalog /Pages 2 0 R >>'));
    obj(2, () => put(`<< /Type /Pages /Count ${n} /Kids [${pages.map((_, i) => `${3 + i * 3} 0 R`).join(' ')}] >>`));
    pages.forEach((pg, i) => {
      const po = 3 + i * 3, co = po + 1, io = po + 2;
      const s = Math.min((W - 2 * M) / pg.w, (H - 2 * M) / pg.h), dw = pg.w * s, dh = pg.h * s;
      const cs = `q ${dw.toFixed(2)} 0 0 ${dh.toFixed(2)} ${((W - dw) / 2).toFixed(2)} ${(H - M - dh).toFixed(2)} cm /Im0 Do Q`;
      obj(po, () => put(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${W} ${H}] /Resources << /XObject << /Im0 ${io} 0 R >> >> /Contents ${co} 0 R >>`));
      obj(co, () => put(`<< /Length ${cs.length} >>\nstream\n${cs}\nendstream`));
      obj(io, () => { put(`<< /Type /XObject /Subtype /Image /Width ${pg.w} /Height ${pg.h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${pg.jpeg.length} >>\nstream\n`); put(pg.jpeg); put('\nendstream'); });
    });
    const xref = len, total = 3 + n * 3;
    let x = `xref\n0 ${total}\n0000000000 65535 f \n`;
    for (let k = 1; k < total; k++) x += String(offs[k]).padStart(10, '0') + ' 00000 n \n';
    put(x + `trailer\n<< /Size ${total} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`);
    const out = new Uint8Array(len); let o = 0; for (const u of parts) { out.set(u, o); o += u.length; }
    return out;
  }

  const cos = (a, b) => { let x = 0, y = 0, z = 0; for (let i = 0; i < 12; i++) { x += a[i] * b[i]; y += a[i] * a[i]; z += b[i] * b[i]; } return y && z ? x / Math.sqrt(y * z) : 0; };
  // ---- beat tracking (dynamic programming, Ellis 2007) over note onsets ----
  // returns beat times (s) covering the whole song; follows tempo drift
  function beatTrack(notes, bpm) {
    if (!notes.length) return [];
    const R = 100, end = notes.reduce((m, n) => Math.max(m, n.t1), 0), T = Math.ceil((end + 1) * R);
    const raw = new Float32Array(T);
    for (const n of notes) { const i = Math.round(n.t0 * R); if (i < T) raw[i] += n.p < 55 ? 1.5 : 1; }
    const env = new Float32Array(T), ker = [-4, -3, -2, -1, 0, 1, 2, 3, 4].map(d => [d, Math.exp(-d * d / 8)]);
    for (let t = 0; t < T; t++) { let v = 0; for (const [d, w] of ker) { const j = t + d; if (j >= 0 && j < T) v += raw[j] * w; } env[t] = v; }
    let m = 0, sd = 0; for (const v of env) m += v; m /= T; for (const v of env) sd += (v - m) ** 2; sd = Math.sqrt(sd / T) || 1;
    for (let t = 0; t < T; t++) env[t] /= sd;
    // pass 1: fixed tempo; pass 2+: local tempo (smoothed inter-beat interval of the previous pass)
    let tauAt = () => 60 / bpm * R, beats = [];
    for (let pass = 0; pass < 3; pass++) {
      const A = pass ? 120 : 60, sc = new Float32Array(T), back = new Int32Array(T).fill(-1);
      for (let t = 0; t < T; t++) {
        const tau = tauAt(t), lo = Math.max(1, Math.round(tau * 0.6)), hi = Math.round(tau * 1.6);
        let best = -Infinity, bp = -1;
        for (let p = t - hi; p <= t - lo; p++) { if (p < 0) continue; const v = sc[p] - A * Math.log((t - p) / tau) ** 2; if (v > best) { best = v; bp = p; } }
        sc[t] = env[t] + (bp >= 0 && best > 0 ? best : 0); back[t] = bp >= 0 && best > 0 ? bp : -1;
      }
      const tl = tauAt(T - 1); let t = T - 1, bestv = -Infinity;
      for (let k = Math.max(0, T - Math.round(tl)); k < T; k++) if (sc[k] > bestv) { bestv = sc[k]; t = k; }
      beats = []; while (t >= 0) { beats.push(t); t = back[t]; } beats.reverse();
      if (beats.length < 8) break;
      // local tempo curve: median IBI over +-8 beats, as a function of frame
      const ibis = beats.slice(1).map((b, i) => b - beats[i]), mids = beats.slice(1).map((b, i) => (b + beats[i]) / 2);
      const loc = ibis.map((_, i) => { const w = ibis.slice(Math.max(0, i - 8), i + 9).sort((x, y) => x - y); return w[w.length >> 1]; });
      tauAt = t => { let a = 0, b = mids.length - 1; if (t <= mids[0]) return loc[0]; if (t >= mids[b]) return loc[b]; while (b - a > 1) { const m = (a + b) >> 1; if (mids[m] <= t) a = m; else b = m; } return loc[a] + (loc[b] - loc[a]) * (t - mids[a]) / (mids[b] - mids[a]); };
    }
    beats = beats.map(b => b / R);
    // extend to cover the song start and end at the local beat spacing
    const ibi = k => (beats.length > 1 ? beats[Math.min(beats.length - 1, k + 1)] - beats[Math.min(beats.length - 2, k)] : 60 / bpm);
    while (beats[0] > 0.05) beats.unshift(beats[0] - ibi(0));
    while (beats[beats.length - 1] < end + 0.5) beats.push(beats[beats.length - 1] + ibi(beats.length - 2));
    return beats;
  }
  // which beat (0-3) is beat 1 of the bar: bass onsets and chord changes land there
  function downbeatPhase(notes, beats) {
    const pcs = beats.map(() => new Float32Array(12)), on = new Float32Array(beats.length), bass = new Float32Array(beats.length);
    const idxOf = t => { let a = 0, b = beats.length - 1; while (a < b) { const m = (a + b + 1) >> 1; if (beats[m] <= t) a = m; else b = m - 1; } return a; };
    for (const n of notes) {
      const k = idxOf(n.t0 + 0.06); if (Math.abs(n.t0 - beats[k]) < 0.08) { on[k] += 1; if (n.p < 55) bass[k] += 1; }
      for (let j = idxOf(n.t0); j < beats.length && beats[j] < n.t1; j++) pcs[j][n.p % 12] += 1;
    }
    const nov = beats.map((_, k) => { if (k < 2 || k + 2 > beats.length) return 0; const a = new Float32Array(12), b = new Float32Array(12); for (let i = 0; i < 12; i++) { a[i] = pcs[k - 1][i] + pcs[k - 2][i]; b[i] = pcs[k][i] + pcs[k + 1][i]; } return 1 - cos(a, b); });
    let best = -1, ph = 0;
    for (let p = 0; p < 4; p++) { let s = 0; for (let k = p; k < beats.length; k += 4) s += on[k] + 1.5 * bass[k] + 3 * nov[k]; if (s > best) { best = s; ph = p; } }
    return ph;
  }
  // map real time -> continuous beat number
  function warper(beats) {
    return t => {
      if (t <= beats[0]) return (t - beats[0]) / (beats[1] - beats[0]);
      let a = 0, b = beats.length - 1;
      if (t >= beats[b]) return b + (t - beats[b]) / (beats[b] - beats[b - 1]);
      while (b - a > 1) { const m = (a + b) >> 1; if (beats[m] <= t) a = m; else b = m; }
      return a + (t - beats[a]) / (beats[b] - beats[a]);
    };
  }
  // live chord from what is sounding around time t (real seconds)
  function chordAt(notes, t, win, fifths) {
    // notes sounding at t, plus ones released within the last ~third of a beat (short comping stabs)
    const ev = [];
    for (const n of notes) {
      if (n.t0 > t + 0.03) break;
      if (n.t1 <= t - win / 3) continue;
      const fresh = n.t0 > t - win; // attacked within the last beat: weigh more than long-held notes
      ev.push({ s: 0, e: fresh ? 16 : 8, p: n.p });
    }
    const c = detectChords(ev, 16, 16)[0];
    return c ? chordName(c, fifths) : '';
  }

  // ---- tempo-free bar alignment: follow the harmony against the song's chord template ----
  // chord symbol -> 12-d pitch-class template (root weighted), tolerant of jazz spellings
  function chordVec(sym) {
    const v = new Float32Array(12), m = /^([A-Ga-g])([#♯b♭]?)(.*)$/.exec(String(sym).trim()); if (!m) return null;
    let root = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1].toUpperCase()] + (m[2] === '#' || m[2] === '♯' ? 1 : m[2] ? -1 : 0);
    root = (root + 12) % 12; let q = m[3], bass = null;
    const sl = q.indexOf('/'); if (sl >= 0) { const bm = /^([A-G])([#b]?)/.exec(q.slice(sl + 1)); if (bm) bass = ({ C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[bm[1]] + (bm[2] === '#' ? 1 : bm[2] ? -1 : 0) + 12) % 12; q = q.slice(0, sl); }
    q = q.replace(/^(min|mi|-)/, 'm').replace(/^(Maj|MA|M|Δ)/, 'maj').replace(/ø7?/, 'm7b5').replace(/^(°|o)7/, 'dim7').replace(/^(°|o)/, 'dim').replace(/[()]/g, '');
    let iv;
    if (/^m7b5/.test(q)) iv = [0, 3, 6, 10]; else if (/^dim7/.test(q)) iv = [0, 3, 6, 9]; else if (/^dim/.test(q)) iv = [0, 3, 6];
    else if (/^m(maj|M)/.test(q)) iv = [0, 3, 7, 11]; else if (/^maj/.test(q)) iv = [0, 4, 7, 11];
    else if (/^m6/.test(q)) iv = [0, 3, 7, 9]; else if (/^m(7|9|11|13)/.test(q)) iv = [0, 3, 7, 10]; else if (/^m/.test(q)) iv = [0, 3, 7];
    else if (/^(7|9|11|13)?sus/.test(q)) iv = [0, 5, 7, 10]; else if (/^(aug|\+)/.test(q)) iv = [0, 4, 8];
    else if (/^6/.test(q)) iv = [0, 4, 7, 9]; else if (/^(7|9|11|13)/.test(q)) iv = [0, 4, 7, 10]; else iv = [0, 4, 7];
    iv.forEach((i, k) => { v[(root + i) % 12] += k === 0 ? 1.5 : 1; });
    if (bass !== null) v[bass] += 1;
    return v;
  }
  // notes -> chroma frames at R fps (attack-weighted, bass emphasised)
  function chromaFrames(notes, R, T) {
    const F = Array.from({ length: T }, () => new Float32Array(12));
    for (const n of notes) {
      const a = Math.max(0, Math.floor(n.t0 * R)), b = Math.min(T, Math.ceil(n.t1 * R)), w = n.p < 55 ? 1.6 : 1;
      for (let f = a; f < b; f++) F[f][n.p % 12] += w * (f - a < R / 2 ? 1 : 0.6);
    }
    return F;
  }
  // Tempo-free alignment of a beat-level chord template to the music (DTW over 10 fps chroma).
  // tmpl: array of 12-d vectors, one per template beat. starts/ends: allowed first/last template beats.
  // Returns entry time (s) for every template beat up to the matched end (null after it).
  function alignBeats(notes, tmpl, starts, ends, lead = { max: 15, cost: 0.05 }) {
    const M = tmpl.length, endT = notes.reduce((m, n) => Math.max(m, n.t1), 0), R = M * (endT + 0.5) * 10 > 6e6 ? 5 : 10, Ta = Math.ceil((endT + 0.5) * R);
    const raw = chromaFrames(notes, R, Ta), A = raw.map(v => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s); return s ? v.map(x => x / s) : null; });
    const on = new Float32Array(Ta); for (const n of notes) { const f = Math.round(n.t0 * R); if (f < Ta) on[f] += n.p < 55 ? 1.5 : 1; }
    let mx = 0; for (const v of on) mx = Math.max(mx, v); if (mx) for (let f = 0; f < Ta; f++) on[f] = Math.min(1, on[f] / (0.5 * mx));
    const TN = tmpl.map(v => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return v.map(x => x / s); });
    const cost = (i, a) => { const x = A[a]; if (!x) return 0.35; const t = TN[i]; let d = 0; for (let k = 0; k < 12; k++) d += t[k] * x[k]; return 1 - d; };
    const INF = 1e9, D = new Float32Array(M * Ta).fill(INF), P = new Int8Array(M * Ta); // 0 enter from i-1 at a-1, 1 stay, 2 skip (enter from i-1 at a), 3 start
    const isStart = new Uint8Array(M); for (const s0 of starts) if (s0 < M) isStart[s0] = 1;
    const SKIP = 0.6, BON = 0.25;
    for (let a = 0; a < Ta; a++) for (let i = 0; i < M; i++) {
      const c = cost(i, a); let best = INF, bp = 1;
      if (a > 0 && D[i * Ta + a - 1] < best) { best = D[i * Ta + a - 1]; bp = 1; }
      if (i > 0 && a > 0 && D[(i - 1) * Ta + a - 1] - BON * on[a] < best) { best = D[(i - 1) * Ta + a - 1] - BON * on[a]; bp = 0; }
      if (i > 0 && D[(i - 1) * Ta + a] + SKIP < best) { best = D[(i - 1) * Ta + a] + SKIP; bp = 2; }
      if (isStart[i] && a < lead.max * R && lead.cost * a < best) { best = lead.cost * a; bp = 3; } // template may start after a lead-in (intro)
      D[i * Ta + a] = best + c; P[i * Ta + a] = bp;
    }
    let ie = -1, bv = INF; for (const e of ends) if (e < M && D[e * Ta + Ta - 1] < bv) { bv = D[e * Ta + Ta - 1]; ie = e; }
    const entry = new Array(M).fill(null); let i = ie, a = Ta - 1;
    while (i >= 0 && a >= 0) {
      const p = P[i * Ta + a];
      if (p === 1) { a--; continue; }
      entry[i] = a / R;
      if (p === 0) { i--; a--; } else if (p === 2) { i--; } else break;
    }
    return { entry, end: ie };
  }
  // ---- chord-change detection: features per attack event (shared by training and the page) ----
  const CF_NAMES = ['bias', 'size', 'bothHands', 'bassAttack', 'bassChange', 'novelty', 'chordChange', 'gap', 'phraseStart', 'onBeat', 'onHalfBar', 'sustain', 'densityAfter'];
  function changeFeatures(notes, beats, phase) {
    const ev = []; // clusters of attacks within 40 ms
    for (const n of notes) { const e = ev[ev.length - 1]; if (e && n.t0 - e.t < 0.04) e.n.push(n); else ev.push({ t: n.t0, n: [n] }); }
    const ibiAt = t => { let a = 0, b = beats.length - 1; if (b < 1) return 0.5; while (b - a > 1) { const m = (a + b) >> 1; if (beats[m] <= t) a = m; else b = m; } return Math.max(0.15, beats[b] - beats[a]); };
    const nearestBeat = t => { let a = 0, b = beats.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (beats[m] <= t) a = m; else b = m; } return Math.abs(beats[a] - t) <= Math.abs(beats[b] - t) ? a : b; };
    const pcsIn = (a, z) => { const v = new Float32Array(12); for (const n of notes) { if (n.t0 >= z) break; const ov = Math.min(n.t1, z) - Math.max(n.t0, a); if (ov > 0) v[n.p % 12] += ov * (n.p < 55 ? 1.5 : 1); } return v; };
    const bestChord = v => { const ev2 = []; for (let i = 0; i < 12; i++) if (v[i] > 0) ev2.push({ s: 0, e: Math.max(1, Math.min(16, Math.round(v[i] * 8))), p: 48 + i }); const c = detectChords(ev2, 16, 16)[0]; return c ? c.root * 100 + c.suf.length : -1; };
    let lastBass = -1, lastRhEnd = -1, prevT = -10;
    const X = [], T = [];
    for (const e of ev) {
      const t = e.t, ibi = ibiAt(t), lo = Math.min(...e.n.map(n => n.p)), hi = Math.max(...e.n.map(n => n.p));
      const before = pcsIn(t - ibi, t - 0.01), after = pcsIn(t, t + ibi);
      const bassNow = lo < 60 ? lo % 12 : -1;
      const k = beats.length > 1 ? nearestBeat(t) : 0, dist = beats.length > 1 ? Math.abs(beats[k] - t) / (0.5 * ibi) : 1;
      const rhStart = e.n.some(n => n.p >= 60) && lastRhEnd >= 0 && t - lastRhEnd > 0.25 * ibi;
      X.push([1, Math.min(6, e.n.length) / 6, lo < 60 && hi >= 60 ? 1 : 0, lo < 55 ? 1 : 0, bassNow >= 0 && lastBass >= 0 && bassNow !== lastBass ? 1 : 0,
        1 - cos(before, after), bestChord(before) !== bestChord(after) ? 1 : 0, Math.min(1, Math.log1p((t - prevT) / ibi) / Math.log(5)), rhStart ? 1 : 0,
        Math.max(0, 1 - dist), Math.max(0, 1 - dist) * (((k - phase) % 2 + 2) % 2 === 0 ? 1 : 0),
        Math.min(1, e.n.reduce((s, n) => s + (n.t1 - n.t0), 0) / e.n.length / ibi / 2), Math.min(1, notes.filter(n => n.t0 >= t && n.t0 < t + ibi).length / 8)]);
      T.push(t);
      if (bassNow >= 0) lastBass = bassNow;
      for (const n of e.n) if (n.p >= 60) lastRhEnd = Math.max(lastRhEnd, n.t1);
      prevT = t;
    }
    return { T, X };
  }
  // logistic score per event, then peak picking (min spacing in beats)
  const CF_W_RULE = [-3.2, 0.6, 1.0, 0.8, 1.0, 2.2, 1.2, 0.4, 0.3, 0.5, 0.6, 0.4, 0.0];
  // learned from Hank Jones transcriptions (Like Someone in Love, Just Friends, Confirmation), logistic regression
  const CF_W_LEARNED = [-2.4863, 2.2377, 1.2861, 0.8767, 0.2008, 0.8412, -0.0554, 0.6632, -0.3895, 0.2578, -0.0592, 1.6578, -1.2622], CF_TH = 0.37;
  let CF_W = CF_W_LEARNED;
  function changePoints(notes, beats, phase, opt = {}) {
    const { T, X } = changeFeatures(notes, beats, phase), w = opt.w || CF_W, th = opt.th ?? CF_TH, minBeats = opt.minBeats ?? 0.9;
    const P = X.map(x => 1 / (1 + Math.exp(-x.reduce((s, v, i) => s + v * w[i], 0))));
    const idx = P.map((p, i) => i).filter(i => P[i] >= th).sort((a, b) => P[b] - P[a]), chosen = [];
    const ibi = t => { let a = 0, b = beats.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (beats[m] <= t) a = m; else b = m; } return beats[b] - beats[a] || 0.5; };
    for (const i of idx) if (chosen.every(j => Math.abs(T[j] - T[i]) > minBeats * ibi(T[i]))) chosen.push(i);
    return chosen.sort((a, b) => T[a] - T[b]).map(i => ({ t: T[i], p: P[i] }));
  }
  function setChangeWeights(w) { CF_W = w; }
  // Bar boundaries from the music itself: downbeats are placed on detected chord changes (dynamic programming),
  // with the tracked tempo only as a loose prior. Where nothing changes, boundaries fall on attacks.
  function barsFromChanges(notes, beats, cps) {
    if (!notes.length || beats.length < 5) return [];
    const end = notes.reduce((m, n) => Math.max(m, n.t1), 0);
    const ibiAt = t => { let a = 0, b = beats.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (beats[m] <= t) a = m; else b = m; } return Math.max(0.15, beats[b] - beats[a]); };
    // candidates: chord changes (strong) + other attack clusters (weak)
    const C = cps.map(c => ({ t: c.t, s: 1.5 + 2 * c.p }));
    let last = -1; for (const n of notes) if (n.t0 - last > 0.12) { last = n.t0; if (!cps.some(c => Math.abs(c.t - n.t0) < 0.08)) C.push({ t: n.t0, s: 0.15 }); }
    C.sort((a, b) => a.t - b.t);
    const N = C.length, S = new Float64Array(N).fill(-1e9), back = new Int32Array(N).fill(-1), A = 6;
    for (let j = 0; j < N; j++) {
      if (C[j].t < 4 * ibiAt(C[j].t) * 1.6) S[j] = C[j].s; // can be the first downbeat
      const L = 4 * ibiAt(C[j].t);
      for (let i = j - 1; i >= 0; i--) {
        const d = C[j].t - C[i].t; if (d < 0.55 * L) continue; if (d > 1.8 * L) break;
        const v = S[i] + C[j].s - A * Math.log(d / L) ** 2;
        if (v > S[j]) { S[j] = v; back[j] = i; }
      }
    }
    let j = -1, bv = -1e9; for (let k = 0; k < N; k++) if (C[k].t > end - 4 * ibiAt(end) * 1.8 && S[k] > bv) { bv = S[k]; j = k; }
    const out = []; while (j >= 0) { out.push(C[j].t); j = back[j]; }
    out.reverse(); if (out.length) out.push(Math.max(end, out[out.length - 1] + 0.5));
    return out;
  }
  // per-bar info (chords, pitch-class vectors) for bars given as real start times
  function barInfoFromTimes(notes, bars, fifths) {
    const nBars = bars.length - 1, vecs = [], chords = [];
    for (let b = 0; b < nBars; b++) {
      const a = bars[b], z = bars[b + 1], v = new Float32Array(12);
      for (const n of notes) { if (n.t0 >= z) break; const ov = Math.min(n.t1, z) - Math.max(n.t0, a); if (ov > 0) v[n.p % 12] += ov * (n.p < 55 ? 1.5 : 1); }
      vecs.push(v); chords.push(spanChords(notes, a, z, fifths));
    }
    return { nBars, chords, vecs, fifths, tonic: ((fifths * 7) % 12 + 12) % 12 };
  }

  // stable chord per segment between change points (no flicker)
  function segmentChords(notes, times, fifths) {
    const end = notes.reduce((m, n) => Math.max(m, n.t1), 0), ts = [...times].sort((a, b) => a - b), seg = [];
    for (let i = 0; i < ts.length; i++) {
      const a = ts[i], z = i + 1 < ts.length ? ts[i + 1] : end, L = z - a; if (L <= 0.05) continue;
      const ev = []; for (const n of notes) { if (n.t0 >= z) break; if (n.t1 <= a) continue; ev.push({ s: Math.max(0, Math.round((n.t0 - a) / L * 16)), e: Math.min(16, Math.max(1, Math.round((n.t1 - a) / L * 16))), p: n.p }); }
      const c = detectChords(ev.filter(e => e.e > e.s), 16, 16)[0], name = c ? chordName(c, fifths) : '';
      if (seg.length && seg[seg.length - 1].name === name) { seg[seg.length - 1].t1 = z; continue; }
      seg.push({ t0: a, t1: z, name });
    }
    return seg;
  }

  // chord names for the two halves of a real-time span (for the small "played" row)
  function spanChords(notes, t0, t1, fifths) {
    const out = [];
    for (const [a, z] of [[t0, (t0 + t1) / 2], [(t0 + t1) / 2, t1]]) {
      const ev = [], L = z - a; if (L <= 0) continue;
      for (const n of notes) { if (n.t0 >= z) break; if (n.t1 <= a) continue; ev.push({ s: Math.max(0, Math.round((n.t0 - a) / L * 8)), e: Math.min(8, Math.max(1, Math.round((n.t1 - a) / L * 8))), p: n.p }); }
      const c = detectChords(ev.filter(e => e.e > e.s), 8, 8)[0]; out.push(c ? chordName(c, fifths) : '');
    }
    return out[0] === out[1] || !out[1] ? [out[0]].filter(Boolean) : out[0] ? out : [out[1]];
  }
  // anchors at chord changes; beats inside a stretch of unchanged harmony are spread evenly between anchors,
  // then nudged to the nearest attack
  function refineBeats(entry, tmpl, notes, cps = []) {
    const M = entry.length, t = entry.slice(), last = t.reduce((m, v, k) => (v !== null ? k : m), -1);
    if (last < 0) return t;
    const same = (x, y) => { let d = 0, s1 = 0, s2 = 0; for (let k = 0; k < 12; k++) { d += x[k] * y[k]; s1 += x[k] * x[k]; s2 += y[k] * y[k]; } return d / Math.sqrt(s1 * s2 || 1) > 0.97; };
    const anchors = []; for (let k = 0; k <= last; k++) if (t[k] !== null && (k === 0 || !same(tmpl[k], tmpl[k - 1]) || t[k - 1] === null)) anchors.push(k);
    if (anchors[anchors.length - 1] !== last) anchors.push(last);
    const beatLen = k => { const q = anchors.findIndex(a => a > k); const k0 = q > 0 ? anchors[q - 1] : anchors[0], k1 = q > 0 ? anchors[q] : last; return k1 > k0 ? (t[k1] - t[k0]) / (k1 - k0) : 0.5; };
    // 1) chord changes in the progression move onto detected change points (within ~0.6 beat)
    const snapped = anchors.map(k => { const span = beatLen(k); let bc = null, bd = 0.6 * span; for (const c of cps) { const d = Math.abs(c - t[k]); if (d < bd) { bd = d; bc = c; } } return bc; });
    anchors.forEach((k, q) => { if (snapped[q] !== null) t[k] = snapped[q]; });
    for (let q = 1; q < anchors.length; q++) if (t[anchors[q]] <= t[anchors[q - 1]]) t[anchors[q]] = t[anchors[q - 1]] + 0.05;
    // 2) beats inside unchanged harmony: evenly between anchors, then nudged to the nearest attack
    for (let q = 0; q + 1 < anchors.length; q++) { const k0 = anchors[q], k1 = anchors[q + 1]; for (let k = k0 + 1; k < k1; k++) t[k] = t[k0] + (t[k1] - t[k0]) * (k - k0) / (k1 - k0); }
    const onsets = notes.map(n => n.t0), isAnchor = new Set(anchors);
    for (let k = 0; k <= last; k++) {
      if (t[k] === null) continue;
      const q = anchors.indexOf(k); if (q >= 0 && snapped[q] !== null) continue;
      const span = k < last && t[k + 1] !== null ? (t[k + 1] - t[k]) : 0.5;
      let best = t[k], bd = 0.2 * span; for (const o of onsets) { const d = Math.abs(o - t[k]); if (d < bd) { bd = d; best = o; } }
      t[k] = best;
    }
    for (let k = 1; k <= last; k++) if (t[k] !== null && t[k - 1] !== null && t[k] <= t[k - 1]) t[k] = t[k - 1] + 0.02;
    return t;
  }


  // ---- bars, per-bar chords and song-form detection ----------------------
  // returns {nBars, chords: [[name, name?]], vecs: [12-d pc weight], fifths, tonic}
  function barInfo(notes, opt) {
    const q = 60 / opt.bpm / 4, fifths = keyFifths(notes);
    const ev = notes.map(n => { const s = Math.round((n.t0 - opt.t0) / q); return { s, e: Math.max(s + 1, Math.round((n.t1 - opt.t0) / q)), p: n.p }; }).filter(e => e.e > 0).map(e => ({ s: Math.max(0, e.s), e: e.e, p: e.p }));
    const total = Math.ceil((Math.max(0, ...ev.map(e => e.e)) + 1) / 16) * 16, nBars = total / 16;
    const chords = Array.from({ length: nBars }, () => []), vecs = Array.from({ length: nBars }, () => new Float32Array(12));
    // half-bar chords without de-duplication across bars
    for (let b = 0; b < nBars; b++) {
      const names = [];
      for (const h of [0, 8]) {
        const S = b * 16 + h, sub = ev.filter(e => e.e > S && e.s < S + 8);
        const c = detectChords(sub, S + 8, 8).find(x => x.pos === S);
        names.push(c ? chordName(c, fifths) : '');
      }
      chords[b] = names[0] === names[1] || !names[1] ? [names[0]].filter(Boolean) : names[0] ? names : [names[1]];
      for (const e of ev) { const ov = Math.min(e.e, b * 16 + 16) - Math.max(e.s, b * 16); if (ov > 0) vecs[b][e.p % 12] += ov * (e.p < 55 ? 1.5 : 1); }
    }
    const tonic = ((fifths * 7) % 12 + 12) % 12;
    return { nBars, chords, vecs, fifths, tonic };
  }
  // form: {P: bars per chorus, L: bars per section, form: 'AABA', start: first chorus bar (0-based), choruses}
  function detectForm(info, force) {
    const { nBars, vecs, tonic } = info, V = vecs;
    const tonicVec = new Float32Array(12); for (const i of [0, 4, 7, 9]) tonicVec[(tonic + i) % 12] = 1;
    const selfSim = P => { let s = 0, n = 0; for (let i = 0; i + P < nBars; i++) { const c = cos(V[i], V[i + P]); if (c) { s += c; n++; } } return n >= 8 ? s / n : 0; };
    let P = force && force.P;
    if (!P) {
      const sc = { 32: selfSim(32), 16: selfSim(16), 12: selfSim(12) };
      P = sc[12] > Math.max(sc[32], sc[16]) + 0.04 ? 12 : sc[32] >= sc[16] - 0.03 ? 32 : 16;
      if (nBars < P * 1.5) P = nBars >= 48 ? 32 : 16;
    }
    const L = P === 12 ? 12 : 8;
    // first-chorus start: section starts should look like the tonic, the bar before like a cadence,
    // and bars before the start (intro) should not repeat one chorus later
    let start = force && Number.isFinite(force.start) ? force.start : null;
    if (start === null) {
      let best = -1e9;
      for (let o = 0; o <= Math.min(16, Math.max(0, nBars - P)); o++) {
        let s = 0, k = 0;
        for (let b = o; b < nBars; b += L) { s += cos(V[b], tonicVec) * (b % P === o % P ? 1.5 : 1); k++; }
        s = k ? s / k : 0;
        let rep = 0, rn = 0; for (let i = o; i + P < nBars; i++) { rep += cos(V[i], V[i + P]); rn++; }
        s += rn ? 0.5 * rep / rn : 0;
        const tail = (nBars - o) % P; s -= 0.15 * Math.min(tail, P - tail) / P; // song should end near a chorus end
        s -= 0.01 * o;
        if (s > best) { best = s; start = o; }
      }
    }
    let form = force && force.form;
    if (!form) {
      if (P === 12) form = 'A';
      else if (P === 16) form = 'AB';
      else {
        const ch = Math.max(1, Math.floor((nBars - start) / P)), sec = [0, 1, 2, 3].map(j => { const v = new Float32Array(12); for (let c = 0; c < ch; c++) for (let i = 0; i < 8; i++) { const b = start + c * P + j * 8 + i; if (b < nBars) for (let k = 0; k < 12; k++) v[k] += V[b][k]; } return v; });
        const s = (a, b) => cos(sec[a], sec[b]);
        form = s(0, 1) > s(0, 2) && s(0, 3) > s(0, 2) ? 'AABA' : s(1, 3) > s(0, 3) - 0.02 ? 'ABAB' : 'ABAC';
      }
    }
    const choruses = Math.max(1, Math.round((nBars - start) / P));
    return { P, L, form, start, choruses };
  }
  // AABA / ABAB / ABAC ... from the lead sheet's own chord names (8-bar sections)
  function formFromSheet(sheet) {
    const P = sheet.length; if (P === 12) return { P, form: 'A' }; if (P !== 16 && P !== 32) return null;
    const sec = []; for (let k = 0; k < P / 8; k++) sec.push(sheet.slice(k * 8, k * 8 + 8).map(b => b.join(' ')));
    const sim = (x, y) => x.filter((v, i) => v && v === y[i]).length >= 5;
    const letters = []; let next = 65;
    sec.forEach((x, k) => { const j = sec.slice(0, k).findIndex(y => sim(x, y)); letters.push(j >= 0 ? letters[j] : String.fromCharCode(next++)); });
    return { P, form: letters.join('') };
  }
  function sectionNames(form) {
    const cnt = {}, tot = {}; for (const c of form) tot[c] = (tot[c] || 0) + 1;
    return [...form].map(c => (tot[c] > 1 ? c + (cnt[c] = (cnt[c] || 0) + 1) : c));
  }

  function chordList(notes, opt) {
    const q = 60 / opt.bpm / 4, fifths = keyFifths(notes);
    const ev = notes.map(n => { const s = Math.max(0, Math.round((n.t0 - opt.t0) / q)); return { s, e: Math.max(s + 1, Math.round((n.t1 - opt.t0) / q)), p: n.p }; });
    const total = Math.ceil((Math.max(0, ...ev.map(e => e.e)) + 1) / 16) * 16;
    return detectChords(ev, total, opt.chordUnit || 8).map(c => ({ bar: Math.floor(c.pos / 16) + 1, beat: (c.pos % 16) / 4 + 1, name: chordName(c, fifths) }));
  }

  const api = { SR, FPS, WIN, infer, notesFrom, chordList, barInfo, formFromSheet, changeFeatures, changePoints, setChangeWeights, segmentChords, barsFromChanges, barInfoFromTimes, CF_NAMES, CF_W_RULE, alignBeats, refineBeats, chordVec, spanChords, beatTrack, downbeatPhase, warper, chordAt, keyFifths, detectForm, sectionNames, estimateTempo, toMusicXML, toMidi, zip, parseMidi, pdfFromJpegs };
  if (typeof module !== 'undefined') module.exports = api; else root.Engine = api;
})(typeof window !== 'undefined' ? window : globalThis);
