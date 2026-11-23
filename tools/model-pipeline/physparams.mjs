import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const m = PmxLoader.loadFromBuffer(AB(readFileSync(process.argv[2])))
const bones = m.getSkeleton().bones
const pat = new RegExp(process.argv[3] ?? "yb_|zb_|e_|cefa")
console.log("--- rigidbodies ---")
for (const r of m.getRigidbodies()) {
  const bn = bones[r.boneIndex]?.name ?? "?"
  if (!pat.test(bn)) continue
  console.log(JSON.stringify({ name: r.name, bone: bn, ...r }, (k, v) =>
    typeof v === "number" ? +v.toFixed(3) : (ArrayBuffer.isView(v) ? Array.from(v).map(x=>+x.toFixed(3)) : v)))
}
console.log("--- joints ---")
for (const j of m.getJoints()) {
  if (!pat.test(j.name)) continue
  console.log(JSON.stringify(j, (k, v) => typeof v === "number" ? +v.toFixed(3) : (ArrayBuffer.isView(v) ? Array.from(v).map(x=>+x.toFixed(3)) : v)))
}
