// UI of the static KG-LTN demo; the logic is in core.js.
import { Demo, norm } from "./core.js";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const human = (name) => esc(String(name).replaceAll("_", " "));

const MODELS = {
  dr: ["Domain/range model", "axioms", "ax"],
  dr_facts: ["Domain/range model", "facts only", "facts"],
  isa: ["Membership model", "axioms + 19k IsA", "ax"],
  isa_facts: ["Membership model", "facts only", "facts"],
  cosine: ["Embedding cosine", "no training", "base"],
};
const PAIR_START = new Set(["dr", "isa", "cosine"]);

let demo;
let relLabel = (r) => r;

function modelCell(key, label) {
  const [name, tag, cls] = MODELS[key] || [label, "", "base"];
  return `<th class="model" scope="row">${esc(name)}<span class="tag ${cls}">${esc(tag)}</span></th>`;
}

function truth(v, mark = true) {
  if (v === null || v === undefined) return '<span class="muted">–</span>';
  const pct = Math.max(0, Math.min(100, v * 100)).toFixed(1);
  const sign = mark ? (v >= 0.5 ? ' <span class="yes" aria-label="true">✓</span>' : ' <span class="no" aria-label="false">✗</span>') : "";
  return `<span class="truth"><span class="meter${mark ? "" : " neutral"}"><i style="width:${pct}%"></i></span>${v.toFixed(2)}${sign}</span>`;
}

const fmt = (v, d = 2) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const yn = (b) => (b === null || b === undefined ? '<span class="muted">–</span>' : b ? '<span class="yes">✓</span>' : '<span class="no">✗</span>');
const list = (xs) => (xs.length ? xs.map(human).join(", ") : "— (no axiom)");
const rowClass = (key) => (PAIR_START.has(key) ? ' class="pair-start"' : "");

function guard(target, fn) {
  try {
    target.innerHTML = fn();
  } catch (e) {
    target.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
}

// ── 1. Roles ───────────────────────────────────────────────────────────
function renderRoles(s, rel, o) {
  guard($("#r-roles"), () => {
    const r = demo.roleCheck(s, rel, o);
    const seen = r.seen_in_training;
    const rows = r.rows.map((x) => {
      const mk = x.model !== "cosine";
      const d = truth(x.domain, mk) + (x.domain_class ? ` <span class="cls">(${human(x.domain_class)})</span>` : "");
      const g = truth(x.range, mk) + (x.range_class ? ` <span class="cls">(${human(x.range_class)})</span>` : "");
      return `<tr${rowClass(x.model)}>${modelCell(x.model, x.label)}<td>${truth(x.relation)}</td><td>${d}</td><td>${g}</td></tr>`;
    }).join("");
    const llm = r.llm_subject.length || r.llm_object.length
      ? `<p class="note">LLM proposals for this relation: subject <em>${list(r.llm_subject)}</em>; object <em>${list(r.llm_object)}</em> (see the LLM axioms tab).</p>` : "";
    return `
      <h3>${human(norm(s))} — ${esc(relLabel(norm(rel)))} — ${human(norm(o))}</h3>
      <p>${seen ? `This triple appears <strong>${seen}</strong> time(s) in the Visual Genome training data.`
                : "This triple <strong>never</strong> appears in the Visual Genome training data (it may be in the held-out split)."}
         ${r.pair_relations.length ? `Relations seen for this pair: ${r.pair_relations.map(human).join(", ")}.` : ""}</p>
      <p><strong>Thesis axioms:</strong> the subject is one of <em>${list(r.domain_classes)}</em>;
         the object is one of <em>${list(r.range_classes)}</em>.</p>
      <div class="scroll"><table>
        <thead><tr><th>Model</th><th>R(subject, object)</th><th>Subject in domain</th><th>Object in range</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      ${llm}
      <p class="note">Compare each model with its facts-only twin below it. Try a hard negative of the same kind
        (man rides <strong>cat</strong>): the domain/range model separates it from the real role best.</p>`;
  });
}

// ── 2. Membership ──────────────────────────────────────────────────────
function renderMember(x, c) {
  guard($("#r-member"), () => {
    if (!demo.classes.includes(norm(c))) throw new Error(`'${c}' is not one of the demo's ${demo.classes.length} classes; pick one from the list`);
    const r = demo.membership(x, c);
    const rows = r.rows.map((row) => {
      const tops = row.top.map(([v, cl]) => `<span>${human(cl)} ${v.toFixed(2)}</span>`).join("");
      return `<tr${rowClass(row.model)}>${modelCell(row.model, row.label)}<td>${truth(row.truth, row.model !== "cosine")}</td><td><div class="tops">${tops}</div></td></tr>`;
    }).join("");
    return `
      <h3>Is a ${human(norm(x))} a ${human(norm(c))}?</h3>
      <div class="scroll"><table>
        <thead><tr><th>Model</th><th>Truth</th><th>Top classes for this concept</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="note">The membership model (many IsA axioms) is the best here; the domain/range model trades this
        for role knowledge.</p>`;
  });
}

// ── 3. LLM axioms ──────────────────────────────────────────────────────
function renderLLM(rel) {
  guard($("#r-llm"), () => {
    const r = demo.llmAxioms(rel);
    const rows = r.rows.map((x) => `<tr><td>${esc(x.side)}</td><td>${human(x.name)}</td><td>${x.term ? human(x.term) : "—"}</td>
      <td>${esc(x.symbolic)}</td><td class="num">${fmt(x.coverage)}</td><td class="num">${fmt(x.lift)}</td><td class="num">${fmt(x.ltn_auc)}</td>
      <td><strong>${yn(x.keep_all)}</strong></td><td>${yn(x.holds)}</td><td>${yn(x.label)}</td></tr>`).join("");
    return `
      <h3>${esc(relLabel(norm(rel)))}</h3>
      <p><strong>Thesis (rule-based) classes:</strong> subject <em>${list(r.domain_classes)}</em>; object <em>${list(r.range_classes)}</em>.</p>
      <div class="scroll"><table>
        <thead><tr><th>Side</th><th>LLM class</th><th>Concept</th><th>Symbolic</th><th>VG coverage</th><th>Lift</th><th>LTN AUC</th><th>Kept</th><th>Holds on test</th><th>Human</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="note"><em>Kept</em> = passes all checks on training data: a noun not contradicting the thesis axioms
        (symbolic), covers ≥ 10% of the relation's arguments with lift ≥ 1.5 (Visual Genome evidence), and the LTN
        scores it AUC ≥ 0.6. <em>Holds on test</em> uses held-out triples; <em>Human</em> is a hand label on a random
        sample (– = not labelled).</p>
      <p class="note">Over all 1,214 proposals: 63% of the kept ones hold on test vs 16% of the rejected; humans find
        81% plausible, kept or not. The checks select what is <em>typical in images</em>.</p>`;
  });
}

// ── 4. Predict ─────────────────────────────────────────────────────────
function renderPredict(s, o) {
  guard($("#r-predict"), () => {
    const r = demo.predict(s, o);
    const seen = new Set(r.observed);
    const col = (title, items, show) => `<div><h4>${title}</h4><ol>${items.map(([rel, v]) =>
      `<li${seen.has(rel) ? ' class="seen"' : ""}>${esc(relLabel(rel))}${show ? ` <span class="muted">${show(v)}</span>` : ""}</li>`).join("")}</ol></div>`;
    return `
      <h3>${human(norm(s))} — ? — ${human(norm(o))}</h3>
      <p>${r.observed.length ? `Seen in training with: <strong>${r.observed.map((x) => esc(relLabel(x))).join(", ")}</strong> (in bold below).`
                             : "This pair never appears in the training data (it may be in the held-out split)."}</p>
      <div class="grid3">
        ${col("Count prior", r.prior)}
        ${col("LTN relation network", r.ltn, (v) => v.toFixed(3))}
        ${col("Prior + LTN", r.combined)}
      </div>
      <p class="note">Prior: log p(r|s) + log p(r|o) − log p(r) from training counts; combined: prior + ${r.beta} ·
        log R(s, o). On held-out pairs the prior is stronger (MRR 0.636 vs 0.422); adding the LTN helps most for
        unseen concepts. LTN scores saturate near 1, so its own ranking is coarse.</p>`;
  });
}

// ── wiring ─────────────────────────────────────────────────────────────
const RENDER = {
  roles: () => { const f = $("#f-roles"); renderRoles(f.s.value, f.rel.value, f.o.value); },
  member: () => { const f = $("#f-member"); renderMember(f.x.value, f.c.value); },
  llm: () => renderLLM($("#sel-llm").value),
  predict: () => { const f = $("#f-predict"); renderPredict(f.s.value, f.o.value); },
  about: () => {},
};
const rendered = new Set();

function showTab(name, push = true) {
  if (!RENDER[name]) name = "roles";
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
  if (push) history.replaceState(null, "", `#${name}`);
  if (demo && !rendered.has(name)) { rendered.add(name); RENDER[name](); }
}

function chips(container, presets, label, apply) {
  container.innerHTML = presets.map((p, i) => `<button type="button" class="chip" data-i="${i}">${esc(label(p))}</button>`).join("");
  container.addEventListener("click", (e) => {
    const b = e.target.closest(".chip");
    if (b) apply(presets[+b.dataset.i]);
  });
}

function options(select, items, selected) {
  select.innerHTML = items.map(([value, text]) => `<option value="${esc(value)}"${value === selected ? " selected" : ""}>${esc(text)}</option>`).join("");
}

function setup() {
  relLabel = (r) => demo.relLabel.get(r) || r;
  $("#dl-concepts").innerHTML = demo.concepts.map((c) => `<option value="${esc(c)}">`).join("");
  $("#dl-classes").innerHTML = demo.classes.map((c) => `<option value="${esc(c)}">`).join("");
  options($("#sel-rel"), demo.relations.map((r) => [r.rel, r.label]), "ride");
  const p = demo.presets;
  options($("#sel-llm"), demo.llmRelations().map((r) => [r, relLabel(r)]), p.llm[0]);

  const fr = $("#f-roles"), fm = $("#f-member"), fp = $("#f-predict");
  fr.addEventListener("submit", (e) => { e.preventDefault(); RENDER.roles(); });
  fm.addEventListener("submit", (e) => { e.preventDefault(); RENDER.member(); });
  fp.addEventListener("submit", (e) => { e.preventDefault(); RENDER.predict(); });
  $("#sel-llm").addEventListener("change", RENDER.llm);

  chips($("#p-roles"), p.roles, ([s, r, o]) => `${s.replaceAll("_", " ")} ${r} ${o.replaceAll("_", " ")}`,
        ([s, r, o]) => { fr.s.value = s; fr.rel.value = r; fr.o.value = o; RENDER.roles(); });
  chips($("#p-member"), p.membership, ([x, c]) => `${x.replaceAll("_", " ")} → ${c}`,
        ([x, c]) => { fm.x.value = x; fm.c.value = c; RENDER.member(); });
  chips($("#p-llm"), p.llm, (r) => r, (r) => { $("#sel-llm").value = r; RENDER.llm(); });
  chips($("#p-predict"), p.predict, ([s, o]) => `${s.replaceAll("_", " ")} ? ${o.replaceAll("_", " ")}`,
        ([s, o]) => { fp.s.value = s; fp.o.value = o; RENDER.predict(); });
}

document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
showTab(location.hash.slice(1) || "roles", false);

const read = async (path, kind) => {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return kind === "json" ? res.json() : res.arrayBuffer();
};

try {
  demo = await Demo.load(read, (f) => { $("#bar").style.width = `${Math.round(f * 100)}%`; });
  setup();
  $("#loading").remove();
  showTab(location.hash.slice(1) || "roles", false);
} catch (e) {
  $("#loading").innerHTML = `<p class="error">Could not load the models: ${esc(e.message)}</p>`;
  console.error(e);
}
