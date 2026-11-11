import { build } from "vite";
import tailwind from "@tailwindcss/vite";
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
for (const name of ["api-client", "app"]) {
  const root = resolve(`packages/${name}`);
  const entries = name === "app" ? { index: `${root}/src/index.ts`, speech: `${root}/src/speech.ts`, emotions: `${root}/src/emotions.ts`, whiteNoise: `${root}/src/whiteNoise.ts` } : { api: `${root}/src/api.ts`, recording: `${root}/src/recording.ts` };
  await build({ configFile: false, root, plugins: name === "app" ? [tailwind()] : [],
    esbuild: { jsx: "automatic" },
    build: { lib: { entry: entries, formats: ["es"], fileName: (_format, entry) => `${entry}.js`, cssFileName: "styles" },
      rollupOptions: { external: id => /^react($|[-/])/.test(id) || id.startsWith("@emo/") }, minify: false },
  });
  execFileSync(process.execPath, [resolve("node_modules/typescript/bin/tsc"), "-p", `${root}/tsconfig.build.json`], { stdio: "inherit" });
}
