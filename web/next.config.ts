import type { NextConfig } from "next";

// `npm run build:demo` makes the version for GitHub Pages: plain files in out/, served under /dump
const demo = process.env.NEXT_PUBLIC_DEMO === "1";
const basePath = "/dump";

const nextConfig: NextConfig = {
  // static exports don't support these two yet
  cacheComponents: !demo,
  partialPrefetching: !demo,
  ...(demo && { output: "export", basePath, trailingSlash: true, env: { NEXT_PUBLIC_BASE_PATH: basePath } }),
  turbopack: {
    // the build of the runtime that doesn't pack a second copy of its 15 MB file; public/models has it zipped
    resolveAlias: { "onnxruntime-web/wasm": "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs" },
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
