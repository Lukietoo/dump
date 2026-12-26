// Puts the model runtime next to the models, zipped, always the version package.json installed.
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";

const from = "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded", to = "public/models";
mkdirSync(to, { recursive: true });
copyFileSync(`${from}.mjs`, `${to}/ort.mjs`);
writeFileSync(`${to}/ort.wasm.gz`, gzipSync(readFileSync(`${from}.wasm`), { level: 9 }));
