import { cpSync, mkdirSync, readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { resolve, join } from "node:path";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
const root = process.cwd();
const npm = process.platform === "win32" ? "npm.cmd" : "npm";
function run(args, cwd) { return execFileSync(npm, args, { cwd, encoding: "utf8", env: { ...process.env, npm_config_cache: resolve(".npm-cache"), npm_config_registry: "https://registry.npmjs.org", npm_config_prefer_offline: "true" }, shell: process.platform === "win32" }); }
const output = resolve(".release", `sites-${Date.now()}`);
mkdirSync(join(output, "vendor"), { recursive: true });
const packed = {};
for (const name of ["api-client", "app"]) {
  const source = resolve("packages", name);
  if (!existsSync(join(source, "dist"))) throw new Error("Run npm run build:packages first");
  const staging = join(output, "packages", name);
  mkdirSync(staging, { recursive: true });
  cpSync(join(source, "dist"), join(staging, "dist"), { recursive: true });
  const pkg = JSON.parse(readFileSync(join(source, "package.json")));
  pkg.exports = Object.fromEntries(Object.entries(pkg.exports).map(([key, value]) => {
    if (key === "./styles.css") return [key, "./dist/styles.css"];
    const entry = name === "app" && key === "." ? "index" : value.split("/").pop().replace(/\.tsx?$/, "");
    return [key, { types: `./dist/types/${entry}.d.ts`, default: `./dist/${entry}.js` }];
  }));
  pkg.files = ["dist"];
  writeFileSync(join(staging, "package.json"), JSON.stringify(pkg, null, 2));
  packed[name] = JSON.parse(run(["pack", "--json", "--ignore-scripts", "--pack-destination", join(output, "vendor")], staging))[0].filename;
}
const site = resolve("Sites/hosted-site");
// Copy build inputs explicitly; never copy Git metadata, env files or runtime data.
for (const name of ["app", "lib", "public", "vite.config.ts", "tsconfig.json", "next-env.d.ts", "next.config.ts", "next.config.mjs", "postcss.config.mjs"]) {
  if (existsSync(join(site, name))) cpSync(join(site, name), join(output, name), { recursive: true });
}
mkdirSync(join(output, ".openai"));
cpSync(join(site, ".openai/hosting.json"), join(output, ".openai/hosting.json"));
const pkg = JSON.parse(readFileSync(join(site, "package.json")));
for (const name of ["app", "api-client"]) pkg.dependencies[`@emo/${name}`] = `file:vendor/${packed[name]}`;
writeFileSync(join(output, "package.json"), JSON.stringify(pkg, null, 2));
run(["install", "--package-lock-only", "--ignore-scripts", "--no-audit", "--no-fund"], output);
const rootLock = JSON.parse(readFileSync(resolve("package-lock.json")));
const versions = new Set(Object.values(rootLock.packages).filter(p => p.version).map(p => `${p.version}:${p.integrity || ""}`));
const releaseLock = JSON.parse(readFileSync(join(output, "package-lock.json")));
// Bundled dependencies are already covered by their parent tarball integrity.
for (const [path, info] of Object.entries(releaseLock.packages)) {
  if (!path || path.startsWith("node_modules/@emo/") || !info.version || info.inBundle) continue;
  if (!versions.has(`${info.version}:${info.integrity || ""}`)) throw new Error(`Release dependency differs from workspace lock: ${path}`);
}
function sha(file) { return createHash("sha256").update(readFileSync(file)).digest("hex"); }
function git(args, cwd = root) { return execFileSync("git", args, { cwd, encoding: "utf8" }).trim(); }
const manifest = { version: pkg.version, protocol: "1.0", source: git(["rev-parse", "HEAD"]), siteInput: git(["rev-parse", "HEAD"], site), dirty: Boolean(git(["status", "--porcelain"])), workspaceLock: sha(resolve("package-lock.json")), releaseLock: sha(join(output, "package-lock.json")), packages: Object.fromEntries(readdirSync(join(output, "vendor")).map(name => [name, sha(join(output, "vendor", name))])) };
writeFileSync(join(output, "release-manifest.json"), JSON.stringify(manifest, null, 2));
console.log(output);
