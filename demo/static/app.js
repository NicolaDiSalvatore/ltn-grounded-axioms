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
    return `
      <h3>${human(norm(s))} — ${esc(relLabel(norm(rel)))} — ${human(norm(o))}</h3>
      <p>${seen ? `Seen <strong>${seen}</strong>× in training.`
                : "Not seen in training."}</p>
      <p><strong>Axioms:</strong> subject <em>${list(r.domain_classes)}</em>; object <em>${list(r.range_classes)}</em>.</p>
      <div class="scroll"><table>
        <thead><tr><th>Model</th><th>R(subject, object)</th><th>Subject in domain</th><th>Object in range</th></tr></thead>
        <tbody>${rows}</tbody></table></div>`;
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
        <tbody>${rows}</tbody></table></div>`;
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
      <p><strong>Axioms:</strong> subject <em>${list(r.domain_classes)}</em>; object <em>${list(r.range_classes)}</em>.</p>
      <div class="scroll"><table>
        <thead><tr><th>Side</th><th>LLM class</th><th>Concept</th><th>Symbolic</th><th>VG coverage</th><th>Lift</th><th>LTN AUC</th><th>Kept</th><th>Holds on test</th><th>Human</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="note"><em>Kept</em>: passed every check on training data. <em>Holds on test</em>: true in held-out images. <em>Human</em>: judged plausible (– = not labelled).</p>`;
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
      <p>${r.observed.length ? `Seen in training: <strong>${r.observed.map((x) => esc(relLabel(x))).join(", ")}</strong>.`
                             : "Not seen in training."}</p>
      <div class="grid3">
        ${col("Training counts", r.prior)}
        ${col("LTN", r.ltn, (v) => v.toFixed(3))}
        ${col("Combined", r.combined)}
      </div>
      <p class="note">On held-out pairs, counts beat the LTN (MRR 0.636 vs 0.422); combined: 0.643.</p>`;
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
