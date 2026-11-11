import assert from "node:assert/strict";
import { readdirSync, readFileSync, realpathSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
function walk(dir) { return readdirSync(dir, { withFileTypes: true }).flatMap(e => e.isDirectory() ? walk(`${dir}/${e.name}`) : [`${dir}/${e.name}`]); }
for (const file of walk("packages" ).filter(f => /\.[tj]sx?$/.test(f) && f.includes("/src/"))) {
  const source = readFileSync(file, "utf8");
  assert(!source.includes("__TAURI_INTERNALS__"), `Native API in shared source: ${file}`);
  assert(!/from ["'][^"']*(frontend|Sites|next\/|src-tauri)/.test(source), `Host import in ${file}`);
}
const copies = ["frontend", "Sites/hosted-site", "packages/app"].map(p => realpathSync(createRequire(resolve(p, "package.json")).resolve("react")));
assert.equal(new Set(copies).size, 1, `Multiple React copies: ${copies}`);
console.log("Shared boundaries and React resolution passed");
