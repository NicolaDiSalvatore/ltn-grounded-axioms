// Logic of the static KG-LTN demo: the browser port of demo/demo_core.py.
// No DOM; runs in the browser (app.js) and in Node (tests/static_demo_check.mjs).
// Weights are written by scripts/export_static_demo.py (float16, first layer
// folded per class / relation; see that script for the algebra).

const DOMAIN = "PositiveDomain";
const RANGE = "PositiveRange";
const EPS = 1e-6;
const COSINE_LABEL = "Embedding cosine (no training)";

// float16 → float32 through a 64k lookup table.
const F16 = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const e = (h >> 10) & 31, f = h & 1023;
    let v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15);
    t[h] = h & 0x8000 ? -v : v;
  }
  return t;
})();

function decodeF16(buffer) {
  const u = new Uint16Array(buffer);
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) out[i] = F16[u[i]];
  return out;
}

// out = M x (+ b); M is rows × cols, row-major.
function matvec(M, x, rows, cols, b, xOff = 0) {
  const out = new Float32Array(rows);
  for (let r = 0, o = 0; r < rows; r++, o += cols) {
    let s = b ? b[r] : 0;
    for (let c = 0; c < cols; c++) s += M[o + c] * x[xOff + c];
    out[r] = s;
  }
  return out;
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
export const norm = (name) => (name || "").toLowerCase().replaceAll(" ", "_");

// Python's max/sort on (value, name) tuples: by value, ties by name.
const cmpTuple = (a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0);

class Model {
  constructor(spec, flat, classIx, relIx) {
    Object.assign(this, { key: spec.key, label: spec.label, hasClass: spec.hasClass, hasRel: spec.hasRel });
    this.classIx = classIx;
    this.relIx = relIx;
    this.t = {};
    for (const [name, { offset, shape }] of Object.entries(spec.index)) {
      const n = shape.reduce((a, b) => a * b, 1);
      this.t[name] = flat.subarray(offset, offset + n);
    }
    this.hidden = spec.index["u.A"].shape[0];
    this.hidden2 = spec.index["u.W2"].shape[0];
    this.pdim = spec.index["u.U"].shape[0];
    this.dim = spec.index["u.A"].shape[1];
    this.cache = new Map();
  }

  // Per-entity first-layer terms, cached.
  terms(entity, x) {
    let v = this.cache.get(entity);
    if (!v) {
      const t = this.t, d = this.dim, h = this.hidden, p = this.pdim;
      v = {
        uA: matvec(t["u.A"], x, h, d), uU: matvec(t["u.U"], x, p, d, t["u.Ub"]),
        rA: matvec(t["r.A"], x, h, d), rB: matvec(t["r.B"], x, h, d),
        rU: matvec(t["r.U"], x, p, d, t["r.Ub"]), rV: matvec(t["r.V"], x, p, d, t["r.Vb"]),
      };
      this.cache.set(entity, v);
    }
    return v;
  }

  _head(h1, pre) {
    const t = this.t;
    for (let i = 0; i < h1.length; i++) if (h1[i] < 0) h1[i] = 0;
    const h2 = matvec(t[pre + ".W2"], h1, this.hidden2, this.hidden, t[pre + ".b2"]);
    let z = t[pre + ".b3"][0];
    for (let i = 0; i < h2.length; i++) if (h2[i] > 0) z += t[pre + ".w3"][i] * h2[i];
    return sigmoid(z);
  }

  // Wx (pdim-wise product with q row k) added into h1.
  _addGated(h1, W, proj, q, k) {
    const p = this.pdim, h = this.hidden;
    const g = new Float32Array(p);
    for (let j = 0; j < p; j++) g[j] = proj[j] * q[k * p + j];
    for (let r = 0, o = 0; r < h; r++, o += p) {
      let s = 0;
      for (let j = 0; j < p; j++) s += W[o + j] * g[j];
      h1[r] += s;
    }
  }

  classTruth(className, entity, x) {
    const k = this.classIx.get(className);
    if (k === undefined || !this.hasClass[k]) return null;
    const t = this.t, h = this.hidden, v = this.terms(entity, x);
    const h1 = new Float32Array(h);
    for (let i = 0; i < h; i++) h1[i] = v.uA[i] + t["u.c"][k * h + i];
    this._addGated(h1, t["u.Wu"], v.uU, t["u.q"], k);
    return this._head(h1, "u");
  }

  relationTruth(rel, s, xs, o, xo) {
    const i = this.relIx.get(rel);
    if (i === undefined || !this.hasRel[i]) return null;
    const t = this.t, h = this.hidden, vs = this.terms(s, xs), vo = this.terms(o, xo);
    const h1 = new Float32Array(h);
    for (let j = 0; j < h; j++) h1[j] = vs.rA[j] + vo.rB[j] + t["r.c"][i * h + j];
    this._addGated(h1, t["r.Wu"], vs.rU, t["r.q"], i);
    this._addGated(h1, t["r.Wv"], vo.rV, t["r.q"], i);
    return this._head(h1, "r");
  }
}

export class Demo {
  // read(path, "json" | "bytes") → Promise<object | ArrayBuffer>
  static async load(read, onProgress = () => {}) {
    const data = await read("data/data.json", "json");
    onProgress(0.2);
    const parts = [read("data/entities.bin", "bytes"), ...data.models.map((m) => read(m.file, "bytes"))];
    let done = 0;
    const buffers = await Promise.all(parts.map((p) => p.then((b) => (onProgress(0.2 + (0.8 * ++done) / parts.length), b))));
    return new Demo(data, buffers);
  }

  constructor(data, [entBuf, ...modelBufs]) {
    this.data = data;
    this.dim = data.dim;
    this.emb = decodeF16(entBuf);
    this.entIx = new Map(data.entities.map((n, i) => [n, i]));
    this.concepts = data.entities.slice(0, data.nConcepts);
    this.classes = data.classes;
    this.relations = data.relations;
    this.relLabel = new Map(data.relations.map((r) => [r.rel, r.label]));
    const classIx = new Map(data.classes.map((c, i) => [c, i]));
    const relIx = new Map(data.relations.map((r, i) => [r.rel, i]));
    this.models = data.models.map((spec, j) => new Model(spec, decodeF16(modelBufs[j]), classIx, relIx));
    this.byKey = new Map(this.models.map((m) => [m.key, m]));
    this.mean = Float32Array.from(data.mean);
    this.units = new Map();
    this.presets = data.presets;

    // Training triples: counts and the relations seen per pair.
    const tn = data.tripleNames;
    this.triples = new Map();
    this.pairRels = new Map();
    for (const [r, s, o, n] of data.triples) {
      const rel = data.relations[r].rel, key = `${rel}|${tn[s]}|${tn[o]}`;
      this.triples.set(key, (this.triples.get(key) || 0) + n);
      const pk = `${tn[s]}|${tn[o]}`;
      if (!this.pairRels.has(pk)) this.pairRels.set(pk, new Set());
      this.pairRels.get(pk).add(rel);
    }
    this._prior = null;
  }

  // ── helpers ──────────────────────────────────────────────────────────
  eid(name) {
    const i = this.entIx.get(name);
    return i === undefined ? null : i;
  }

  vec(name) {
    const i = this.eid(norm(name));
    if (i === null) throw new Error(`'${name}' has no knowledge-graph vector`);
    return [i, this.emb.subarray(i * this.dim, (i + 1) * this.dim)];
  }

  unit(i) {
    let u = this.units.get(i);
    if (!u) {
      const d = this.dim, x = this.emb.subarray(i * d, (i + 1) * d);
      u = new Float32Array(d);
      let s = 0;
      for (let j = 0; j < d; j++) { u[j] = x[j] - this.mean[j]; s += u[j] * u[j]; }
      s = Math.max(Math.sqrt(s), 1e-9);
      for (let j = 0; j < d; j++) u[j] /= s;
      this.units.set(i, u);
    }
    return u;
  }

  cosine(i, j) {
    const a = this.unit(i), b = this.unit(j);
    let s = 0;
    for (let k = 0; k < this.dim; k++) s += a[k] * b[k];
    return (s + 1) / 2;
  }

  label(key) {
    return key === "cosine" ? COSINE_LABEL : this.byKey.get(key).label;
  }

  classTruth(key, name, x) {
    name = norm(name);
    const [i, v] = this.vec(x);
    if (key === "cosine") {
      const c = this.eid(name);
      return c === null ? null : this.cosine(i, c);
    }
    return this.byKey.get(key).classTruth(name, i, v);
  }

  relationTruth(key, rel, s, o) {
    const [i, xs] = this.vec(s), [j, xo] = this.vec(o);
    return this.byKey.get(key).relationTruth(norm(rel), i, xs, j, xo);
  }

  axiomClasses(rel, type) {
    return (this.data.dr[rel] && this.data.dr[rel][type]) || [];
  }

  // Every class of the domain/range rule, including those without a knowledge-graph
  // vector, which the models never see (axiomClasses has only the scored ones).
  roleRule(rel, type) {
    return this.data.rules?.[rel]?.[type] || null;
  }

  bestClass(key, rel, type, x) {
    let best = null;
    for (const c of this.axiomClasses(rel, type)) {
      const v = this.classTruth(key, c, x);
      if (v !== null && (best === null || cmpTuple([v, c], best) > 0)) best = [v, c];
    }
    return best || [null, null];
  }

  keys() {
    return [...this.models.map((m) => m.key), "cosine"];
  }

  // ── 1. Roles ─────────────────────────────────────────────────────────
  roleCheck(s, rel, o) {
    [s, rel, o] = [norm(s), norm(rel), norm(o)];
    for (const n of [s, o]) if (this.eid(n) === null) throw new Error(`'${n}' has no knowledge-graph vector`);
    const rows = this.keys().map((key) => {
      const [dv, dc] = this.bestClass(key, rel, DOMAIN, s);
      const [rv, rc] = this.bestClass(key, rel, RANGE, o);
      return { model: key, label: this.label(key),
               relation: key === "cosine" ? null : this.relationTruth(key, rel, s, o),
               domain: dv, domain_class: dc, range: rv, range_class: rc };
    });
    const llm = this.data.llm.filter((r) => r.rel === rel);
    return {
      rows,
      domain_classes: this.axiomClasses(rel, DOMAIN),
      range_classes: this.axiomClasses(rel, RANGE),
      domain_rule: this.roleRule(rel, DOMAIN),
      range_rule: this.roleRule(rel, RANGE),
      seen_in_training: this.triples.get(`${rel}|${s}|${o}`) || 0,
      pair_relations: [...(this.pairRels.get(`${s}|${o}`) || [])].sort(),
      llm_subject: llm.filter((r) => r.side === "subject").map((r) => r.name),
      llm_object: llm.filter((r) => r.side === "object").map((r) => r.name),
    };
  }

  // ── 2. Membership ────────────────────────────────────────────────────
  membership(x, c, topK = 5) {
    [x, c] = [norm(x), norm(c)];
    if (this.eid(x) === null) throw new Error(`'${x}' has no knowledge-graph vector`);
    return { rows: this.keys().map((key) => ({ model: key, label: this.label(key),
      truth: this.classTruth(key, c, x), top: this.topClasses(key, x, topK) })) };
  }

  topClasses(key, x, k = 5) {
    const vals = [];
    for (const c of this.classes) {
      if (c === x) continue;
      const v = this.classTruth(key, c, x);
      if (v !== null) vals.push([v, c]);
    }
    return vals.sort((a, b) => cmpTuple(b, a)).slice(0, k);
  }

  // ── 3. LLM axioms ────────────────────────────────────────────────────
  llmAxioms(rel) {
    rel = norm(rel);
    return { rows: this.data.llm.filter((r) => r.rel === rel),
             domain_classes: this.axiomClasses(rel, DOMAIN), range_classes: this.axiomClasses(rel, RANGE) };
  }

  llmRelations() {
    return [...new Set(this.data.llm.map((r) => r.rel))].sort();
  }

  // ── 4. Predicate prediction ──────────────────────────────────────────
  // Count prior of scripts/predicate_ranking.py (class Prior), one count per
  // distinct training triple.
  rankingSetup() {
    if (!this._prior) {
      const m = this.byKey.get(this.data.ranking.model);
      const rels = this.relations.map((r, i) => [r.rel, i]).filter(([, i]) => m.hasRel[i]).map(([r]) => r);
      const idx = new Map(rels.map((r, j) => [r, j]));
      const n = rels.length, rc = new Float64Array(n), sc = new Map(), oc = new Map();
      const tn = this.data.tripleNames;
      const row = (table, key) => (table.get(key) || table.set(key, new Float64Array(n)).get(key));
      for (const [r, s, o] of this.data.triples) {
        const j = idx.get(this.relations[r].rel);
        if (j === undefined) continue;
        rc[j] += 1;
        row(sc, tn[s])[j] += 1;
        row(oc, tn[o])[j] += 1;
      }
      const total = rc.reduce((a, b) => a + b, 0);
      const p = rc.map((c) => (c + 1) / (total + n));
      this._prior = { rels, p, sc, oc };
    }
    return this._prior;
  }

  priorScores(s, o, k) {
    const { rels, p, sc, oc } = this.rankingSetup(), n = rels.length;
    const cond = (table, key) => {
      const c = table.get(key) || new Float64Array(n), sum = c.reduce((a, b) => a + b, 0);
      return c.map((v, j) => (v + k * p[j]) / (sum + k));
    };
    const cs = cond(sc, s), co = cond(oc, o);
    return Array.from({ length: n }, (_, j) => Math.log(cs[j]) + Math.log(co[j]) - Math.log(p[j]));
  }

  predict(s, o, k = 5) {
    [s, o] = [norm(s), norm(o)];
    const cfg = this.data.ranking, { rels } = this.rankingSetup();
    const prior = this.priorScores(s, o, cfg.smoothing);
    const logR = rels.map((rel) => Math.log(Math.min(Math.max(this.relationTruth(cfg.model, rel, s, o), EPS), 1)));
    const both = prior.map((v, j) => v + cfg.beta * logR[j]);
    const top = (sc) => sc.map((v, j) => [j, v]).sort((a, b) => b[1] - a[1]).slice(0, k).map(([j, v]) => [rels[j], v]);
    return { prior: top(prior), ltn: top(logR).map(([r, v]) => [r, Math.exp(v)]), combined: top(both),
             observed: [...(this.pairRels.get(`${s}|${o}`) || [])].sort(), beta: cfg.beta };
  }
}
