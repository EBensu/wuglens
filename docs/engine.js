/* Transformer inference in plain JavaScript, with a key/value cache. No libraries. */
(function (root) {
  "use strict";

  function decode(b64) {
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }

  /* Mirrors wuglens/bloom.py. */
  function fnv(s, seed = 0) {
    let h = (2166136261 ^ seed) >>> 0;
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619) >>> 0;
    return h;
  }
  class Bloom {
    constructor(p) { this.m = p.m; this.k = p.k; this.bits = new Uint8Array(decode(p.data)); }
    has(s) {
      const a = fnv(s), b = (fnv(s, 0x9747b28c) | 1) >>> 0;
      for (let j = 0; j < this.k; j++) {
        const i = (a + j * b) % this.m;
        if (!((this.bits[i >> 3] >> (i & 7)) & 1)) return false;
      }
      return true;
    }
  }

  class Model {
    constructor(file) {
      this.c = file.config;
      this.vocab = file.vocab;
      this.stoi = new Map([...file.vocab].map((ch, i) => [ch, i]));
      const buf = decode(file.data), w = {};
      for (const t of file.tensors) {
        const n = t.shape.reduce((a, b) => a * b, 1);
        if (t.kind === "f32") { w[t.name] = new Float32Array(buf, t.at, n); continue; }
        const rows = t.shape[0], cols = n / rows;
        const scale = new Float32Array(buf, t.at, rows), q = new Int8Array(buf, t.at + 4 * rows, n);
        const out = new Float32Array(n);
        for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) out[r * cols + k] = q[r * cols + k] * scale[r];
        w[t.name] = out;
      }
      this.w = w;
      this.clear();
    }

    clear() {
      const { layers, ctx, dim } = this.c;
      this.K = Array.from({ length: layers }, () => new Float32Array(ctx * dim));
      this.V = Array.from({ length: layers }, () => new Float32Array(ctx * dim));
    }

    /* A second reader over the same weights, with its own cache. */
    fork() { const m = Object.assign(Object.create(Model.prototype), this); m.clear(); return m; }

    encode(s) { return [...s].map((ch) => this.stoi.get(ch)).filter((i) => i !== undefined); }

    linear(name, x) {
      const W = this.w[name + ".weight"], b = this.w[name + ".bias"], n = b.length, m = x.length;
      const y = new Float32Array(n);
      for (let i = 0, k = 0; i < n; i++) {
        let s = b[i];
        for (let j = 0; j < m; j++, k++) s += W[k] * x[j];
        y[i] = s;
      }
      return y;
    }

    norm(name, x) {
      const g = this.w[name + ".weight"], b = this.w[name + ".bias"], n = x.length;
      let mu = 0, v = 0;
      for (let i = 0; i < n; i++) mu += x[i];
      mu /= n;
      for (let i = 0; i < n; i++) v += (x[i] - mu) ** 2;
      const inv = 1 / Math.sqrt(v / n + 1e-5), y = new Float32Array(n);
      for (let i = 0; i < n; i++) y[i] = (x[i] - mu) * inv * g[i] + b[i];
      return y;
    }

    /* Feed one token at position t; returns log-probabilities for the next one.
       hide: a position that later positions may not attend to (-1 for none).
       trace: optional array, receives [layer][head] attention rows.
       push: optional {layer, vector, amount, from}, or a list of them; from position
       "from" onwards, amount * vector is added to the hidden state after that layer. */
    step(id, t, hide = -1, trace = null, push = null) {
      const { dim: d, heads, layers, vocab } = this.c, hd = d / heads, sq = 1 / Math.sqrt(hd);
      const tok = this.w["tok.weight"], pos = this.w["pos.weight"];
      let x = new Float32Array(d);
      for (let i = 0; i < d; i++) x[i] = tok[id * d + i] + pos[t * d + i];
      for (let l = 0; l < layers; l++) {
        const p = `blocks.${l}.`, K = this.K[l], V = this.V[l];
        const qkv = this.linear(p + "att.qkv", this.norm(p + "n1", x));
        K.set(qkv.subarray(d, 2 * d), t * d);
        V.set(qkv.subarray(2 * d), t * d);
        const y = new Float32Array(d), rows = [];
        for (let h = 0; h < heads; h++) {
          const o = h * hd, a = new Float32Array(t + 1);
          let top = -Infinity, sum = 0;
          for (let j = 0; j <= t; j++) {
            if (j === hide && t > hide) { a[j] = -Infinity; continue; }
            let s = 0;
            for (let i = 0; i < hd; i++) s += qkv[o + i] * K[j * d + o + i];
            a[j] = s * sq;
            if (a[j] > top) top = a[j];
          }
          for (let j = 0; j <= t; j++) sum += a[j] = Math.exp(a[j] - top);
          for (let j = 0; j <= t; j++) {
            const wt = (a[j] /= sum);
            if (wt) for (let i = 0; i < hd; i++) y[o + i] += wt * V[j * d + o + i];
          }
          rows.push(a);
        }
        if (trace) trace.push(rows);
        const z = this.linear(p + "att.out", y);
        for (let i = 0; i < d; i++) x[i] += z[i];
        const u = this.linear(p + "up", this.norm(p + "n2", x));
        for (let i = 0; i < u.length; i++) {
          const v = u[i];
          u[i] = 0.5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        }
        const f = this.linear(p + "down", u);
        for (let i = 0; i < d; i++) x[i] += f[i];
        for (const p of push ? [].concat(push) : []) {
          if (!p.amount || l !== p.layer || t < p.from) continue;
          for (let i = 0; i < d; i++) x[i] += p.amount * p.vector[i];
        }
      }
      x = this.norm("norm", x);
      const out = new Float32Array(vocab);
      let top = -Infinity, sum = 0;
      for (let v = 0; v < vocab; v++) {
        let s = 0;
        for (let i = 0; i < d; i++) s += tok[v * d + i] * x[i];
        out[v] = s;
        if (s > top) top = s;
      }
      for (let v = 0; v < vocab; v++) sum += Math.exp(out[v] - top);
      const z = top + Math.log(sum);
      for (let v = 0; v < vocab; v++) out[v] -= z;
      return out;
    }

    /* Probability of each continuation relative to the others listed. */
    compare(prefix, options, hide = -1, push = null) {
      const ids = this.encode(prefix);
      let start;
      ids.forEach((id, t) => { start = this.step(id, t, hide, null, push); });
      const lp = options.map((o) => {
        let s = 0, now = start;
        const c = this.encode(o);
        c.forEach((id, k) => {
          s += now[id];
          if (k < c.length - 1) now = this.step(id, ids.length + k, hide, null, push);
        });
        return s;
      });
      const top = Math.max(...lp), e = lp.map((v) => Math.exp(v - top)), z = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / z);
    }
  }

  root.WugLensEngine = Model;
  Model.Bloom = Bloom;
  Model.fnv = fnv;
  if (typeof module !== "undefined") module.exports = Model;
})(typeof window !== "undefined" ? window : globalThis);
