/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { cpSync, createReadStream, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { type Plugin, defineConfig } from "vite";

const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));

/** The models are only needed by the website, so the app served by Python goes without. */
function webModels(): Plugin {
  const folder = path("./web-models");
  return {
    name: "web-models",
    configureServer(server) {
      server.middlewares.use("/models", (request, response, next) => {
        const file = `${folder}/${request.url?.split("?")[0]?.slice(1)}`;
        if (!existsSync(file)) return next();
        createReadStream(file).pipe(response);
      });
    },
    closeBundle() {
      cpSync(folder, path("./dist-web/models"), { recursive: true });
    },
  };
}

// `vite build` makes the interface for the Python server; `--mode web` makes a website
// that needs no server at all.
export default defineConfig(({ mode }) => ({
  // Relative, so that the site works in any folder, such as GitHub Pages' /<repository>/.
  base: mode === "web" ? "./" : "/",
  plugins: [react(), tailwindcss(), ...(mode === "web" ? [webModels()] : [])],
  resolve: {
    alias: {
      ...(mode === "web" && { "@/api/backend": path("./src/web/api.ts") }),
      "@": path("./src"),
    },
  },
  build: { outDir: mode === "web" ? "dist-web" : "dist" },
  worker: { format: "es" as const },
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
  test: {
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
    restoreMocks: true,
  },
}));
