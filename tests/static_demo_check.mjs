// Runs the static demo's core.js in Node on a list of queries and prints the
// answers as JSON (used by tests/test_static_demo.py).
//   node tests/static_demo_check.mjs <static_build_dir> <queries.json>
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [dir, queriesPath] = process.argv.slice(2);
const { Demo } = await import(pathToFileURL(resolve(dir, "core.js")).href);
const read = async (path, kind) => {
  const buf = await readFile(join(dir, path));
  return kind === "json" ? JSON.parse(buf.toString("utf-8")) : buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length);
};
const demo = await Demo.load(read);
const queries = JSON.parse(await readFile(queriesPath, "utf-8"));
const out = queries.map(([kind, ...args]) => {
  try {
    if (kind === "role") return demo.roleCheck(...args);
    if (kind === "member") return demo.membership(...args);
    if (kind === "predict") return demo.predict(...args);
    if (kind === "llm") return demo.llmAxioms(...args);
  } catch (e) {
    return { error: e.message };
  }
});
process.stdout.write(JSON.stringify(out));
