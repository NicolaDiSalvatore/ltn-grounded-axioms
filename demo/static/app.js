// UI of the static KG-LTN demo; the logic is in core.js.
import { Demo, norm } from "./core.js";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const human = (name) => esc(String(name).replaceAll("_", " "));

const MODELS = {
  dr: ["Domain/range model", "axioms"],
  dr_facts: ["Domain/range model", "facts only"],
  isa: ["Membership model", "axioms + 19k IsA"],
  isa_facts: ["Membership model", "facts only"],
  cosine: ["Embedding cosine", "no training"],
};
const ABOUT = {
  dr: "A neural network trained on facts from image descriptions plus logical rules about who can do what to what, such as “the subject of <em>wear</em> is a person”. It is the best of these models at roles.",
  dr_facts: "The same network and the same facts as the domain/range model, but with the rules switched off during training. Any difference between the two is what the rules taught.",
  isa: "The same kind of network, trained with 19,000 extra “is a” rules, such as “a dog is an animal”. It is much better than the domain/range model at saying what things are, but weaker at roles.",
  isa_facts: "The same network and the same facts as the membership model, including the 19,000 “is a” examples, but with the rules switched off during training. It is just as good at saying what things are, and weaker at roles.",
  cosine: "Not trained for this task. It only measures how similar two words are in the knowledge graph. The number is a similarity, not true or false, so it has no ✓ or ✗ and cannot judge a whole triple.",
};
// The columns of the LLM axioms table (thresholds: scripts/llm_axioms.py).
const COLUMNS = {
  "Side": "The end of the relation the class describes: subject (who does it) or object (what it is done to)",
  "LLM class": "The class proposed by the LLM, in its own words",
  "Concept": "The dictionary concept matched to the LLM’s word (– indicates no match)",
  "Symbolic": "Check 1: does the class agree with the project’s existing rule for this relation?",
  "VG coverage": "Check 2: share of the training examples that the class covers (at least 0.10 to pass)",
  "Lift": "Check 2: how many times more common the class is with this relation than overall (at least 1.5 to pass)",
  "LTN AUC": "Check 3: how often the network scores a real example above a random one (at least 0.60 to pass, 0.5 indicates guessing, – indicates that it cannot be scored)",
  "Kept": "Final decision: ✓ if the class passed every check that could be made",
  "Holds on test": "✓ if the class is also typical in test examples the checks never used (– indicates too few examples)",
  "Human": "✓ if a person judged the class plausible (– indicates not judged)",
};
// The three rankings of "Predict the relation"; the test score is the mean reciprocal rank.
const RANKINGS = {
  "Training counts": "Ranks relations by how often they appear with this subject and with this object in training, without a neural network. Score on new pairs: 0.636 (1 = the correct relation is always first)",
  "LTN": "Ranks relations by how plausible the domain/range model (axioms) finds them. The number next to each relation is its truth value, from 0 (false) to 1 (true); the other two lists only give an order. Score on new pairs: 0.422 (1 = the correct relation is always first)",
  "Combined": "Puts the training counts and the LTN together. Score on new pairs: 0.643, slightly better than counts alone (1 = the correct relation is always first)",
};
const SYMBOLIC = { ok: "ok", contradicts_thesis: "contradicts the rule", not_noun: "not a noun", unmapped: "no match" };
// What the symbols mean: the same mark says different things in different tables.
const RUN = "The demo shows one of three training runs, and a single answer can be wrong";
const SYMBOLS = {
  "truth-yes": `✓ means a truth value of at least 0.5. ${RUN}`,
  "truth-no": `✗ means a truth value below 0.5. ${RUN}`,
  "closest": "The closest class is the best match among the rule’s classes",
  "kept-yes": "Kept: the class passed every check that could be made",
  "kept-no": "Not kept: the class failed at least one check",
  "holds-yes": "The class is also typical in the test examples",
  "holds-no": "The class is not typical in the test examples",
  "holds-none": "Too few test examples to say",
  "human-yes": "A person judged the class plausible",
  "human-no": "A person judged the class not plausible",
  "human-none": "Not judged by a person",
};
const symbol = (key, mark, cls) => `<span class="${cls} has-tip symbol" data-symbol="${key}" tabindex="-1" aria-describedby="tip">${mark}</span>`;
const PAIR_START = new Set(["dr", "isa", "cosine"]);

let demo;
let relLabel = (r) => r;

function modelCell(key, label) {
  const [name, tag] = MODELS[key] || [label, ""];
  return `<th class="model" scope="row"><span class="has-tip" data-model="${esc(key)}" tabindex="0" aria-describedby="tip">${esc(name)} (${esc(tag)})</span></th>`;
}

function truth(v, mark = true) {
  if (v === null || v === undefined) return '<span class="muted">–</span>';
  const pct = Math.max(0, Math.min(100, v * 100)).toFixed(1);
  const sign = mark ? " " + (v >= 0.5 ? symbol("truth-yes", "✓", "yes") : symbol("truth-no", "✗", "no")) : "";
  return `<span class="truth"><span class="meter${mark ? "" : " neutral"}"><i style="width:${pct}%"></i></span>${v.toFixed(2)}${sign}</span>`;
}

const fmt = (v, d = 2) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const yn = (b, col) => (b === null || b === undefined ? symbol(`${col}-none`, "–", "muted") : b ? symbol(`${col}-yes`, "✓", "yes") : symbol(`${col}-no`, "✗", "no"));
const list = (xs) => (xs.length ? xs.map(human).join(", ") : "— (no axiom)");
const rowClass = (key) => (PAIR_START.has(key) ? ' class="pair-start"' : "");

// The explanation of a model, a column, a ranking or a part of the triple, shown while the mouse (or keyboard focus, or a tap) is on its name.
const tip = document.createElement("div");
tip.id = "tip";
tip.setAttribute("role", "tooltip");
tip.hidden = true;
document.body.append(tip);

function showTip(el) {
  const { model, column, ranking, symbol: mark, part: key } = el.dataset;
  tip.innerHTML = (ABOUT[model] ?? COLUMNS[column] ?? RANKINGS[ranking] ?? SYMBOLS[mark] ?? PARTS[key]).replace(/\.$/, "");
  tip.hidden = false;
  const r = el.getBoundingClientRect(), gap = 8;
  tip.style.left = `${Math.max(gap, Math.min(r.left, document.documentElement.clientWidth - tip.offsetWidth - gap))}px`;
  const below = r.bottom + gap;
  tip.style.top = `${below + tip.offsetHeight > innerHeight ? Math.max(gap, r.top - tip.offsetHeight - gap) : below}px`;
}
const hideTip = () => { tip.hidden = true; };

const GLOSS = { placental: "placental (mammal)" };
const className = (name) => GLOSS[name] || human(name);
const orList = (xs) => xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} or ${xs.at(-1)}`;
const ruleTip = (rule, rel, side) => rule
  ? `<strong>Rule:</strong> the ${side} of “${human(rel)}” is ${orList(rule.map(className))}.`
  : `There is no rule for the ${side} of “${human(rel)}”.`;

// The parts of the triple in the Roles heading; their explanations are set at each query.
const PARTS = {};
const part = (key, name) => `<span class="has-tip" data-part="${key}" tabindex="0" aria-describedby="tip">${human(name)}</span>`;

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
      const closest = (c) => (c ? `<span class="cls"><span class="has-tip symbol" data-symbol="closest" tabindex="-1" aria-describedby="tip">closest class</span>: ${className(c)}</span>` : "");
      const d = truth(x.domain, mk) + closest(x.domain_class);
      const g = truth(x.range, mk) + closest(x.range_class);
      return `<tr${rowClass(x.model)}>${modelCell(x.model, x.label)}<td>${truth(x.relation)}</td><td>${d}</td><td>${g}</td></tr>`;
    }).join("");
    const [S, R, O] = [s, rel, o].map(norm);
    const wordings = demo.relations.find((x) => x.rel === R)?.vg || [];
    PARTS.subject = ruleTip(r.domain_rule, R, "subject");
    PARTS.object = ruleTip(r.range_rule, R, "object");
    PARTS.relation = wordings.length
      ? `“${human(R)}” groups these wordings from the image descriptions: ${wordings.map(esc).join(", ")}.`
      : `“${human(R)}” is the relation between the subject and the object.`;
    return `
      <h3 class="triple">${part("subject", S)} ${part("relation", R)} ${part("object", O)}
        <span class="seen-note">(${seen ? `This triple has been seen ${seen.toLocaleString("en")} ${seen === 1 ? "time" : "times"} in training`
                                        : "This triple has not been seen in training"})</span></h3>
      <div class="scroll"><table class="roles">
        <thead><tr><th>Model</th><th>Is the whole triple plausible?</th><th>Does “${human(S)}” fit as the subject?</th><th>Does “${human(O)}” fit as the object?</th></tr></thead>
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
      <td>${esc(SYMBOLIC[x.symbolic] ?? x.symbolic)}</td><td class="num">${fmt(x.coverage)}</td><td class="num">${fmt(x.lift)}</td><td class="num">${fmt(x.ltn_auc)}</td>
      <td><strong>${yn(x.keep_all, "kept")}</strong></td><td>${yn(x.holds, "holds")}</td><td>${yn(x.label, "human")}</td></tr>`).join("");
    return `
      <h3>${esc(relLabel(norm(rel)))}</h3>
      <p><strong>Axioms:</strong> subject <em>${list(r.domain_classes)}</em>; object <em>${list(r.range_classes)}</em>.</p>
      <div class="scroll"><table>
        <thead><tr>${Object.keys(COLUMNS).map((c) => `<th><span class="has-tip" data-column="${c}" tabindex="0" aria-describedby="tip">${c}</span></th>`).join("")}</tr></thead>
        <tbody>${rows}</tbody></table></div>`;
  });
}

// ── 4. Predict ─────────────────────────────────────────────────────────
function renderPredict(s, o) {
  guard($("#r-predict"), () => {
    const r = demo.predict(s, o);
    const seen = new Set(r.observed);
    const col = (title, items, show) => `<div><h4><span class="has-tip" data-ranking="${title}" tabindex="0" aria-describedby="tip">${title}</span></h4><ol>${items.map(([rel, v]) =>
      `<li${seen.has(rel) ? ' class="seen"' : ""}>${esc(relLabel(rel))}${show ? ` <span class="muted">${show(v)}</span>` : ""}</li>`).join("")}</ol></div>`;
    return `
      <h3>${human(norm(s))} ? ${human(norm(o))}</h3>
      <p>${r.observed.length ? `Seen in training: <strong>${r.observed.map((x) => esc(relLabel(x))).join(", ")}</strong>.`
                             : "This pair has not been seen in training."}</p>
      <div class="grid3">
        ${col("Training counts", r.prior)}
        ${col("LTN", r.ltn, (v) => v.toFixed(3))}
        ${col("Combined", r.combined)}
      </div>`;
  });
}

// ── wiring ─────────────────────────────────────────────────────────────
// Nothing is computed until the visitor submits a query or picks an example.
const RENDER = {
  roles: () => { const f = $("#f-roles"); renderRoles(f.s.value, f.rel.value, f.o.value); },
  member: () => { const f = $("#f-member"); renderMember(f.x.value, f.c.value); },
  llm: () => renderLLM($("#sel-llm").value),
  predict: () => { const f = $("#f-predict"); renderPredict(f.s.value, f.o.value); },
  about: () => {},
};

function showTab(name, push = true) {
  if (!RENDER[name]) name = "roles";
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
  if (push) history.replaceState(null, "", `#${name}`);
}

function chips(container, presets, label, apply) {
  container.innerHTML = presets.map((p, i) => `<button type="button" class="chip" data-i="${i}">${esc(label(p))}</button>`).join("");
  container.addEventListener("click", (e) => {
    const b = e.target.closest(".chip");
    if (b) apply(presets[+b.dataset.i]);
  });
}

function options(select, items) {
  select.innerHTML = '<option value="" disabled selected>Choose a relation</option>' + items.map(([value, text]) => `<option value="${esc(value)}">${esc(text)}</option>`).join("");
}

function setup() {
  relLabel = (r) => demo.relLabel.get(r) || r;
  $("#dl-concepts").innerHTML = demo.concepts.map((c) => `<option value="${esc(c)}">`).join("");
  $("#dl-classes").innerHTML = demo.classes.map((c) => `<option value="${esc(c)}">`).join("");
  options($("#sel-rel"), demo.relations.map((r) => [r.rel, r.label]));
  const p = demo.presets;
  options($("#sel-llm"), demo.llmRelations().map((r) => [r, relLabel(r)]));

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

for (const [type, shows] of [["mouseover", true], ["focusin", true], ["mouseout", false], ["focusout", false]]) {
  document.querySelector("main").addEventListener(type, (e) => {
    const el = e.target.closest(".has-tip");
    if (el) (shows ? showTip : hideTip)(el);
  });
}
addEventListener("scroll", hideTip, { capture: true, passive: true });
addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });
$("#about-models").innerHTML = Object.entries(MODELS).map(([key, [name, tag]]) =>
  `<dt>${esc(name)} (${esc(tag)})</dt><dd>${ABOUT[key]}</dd>`).join("");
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
