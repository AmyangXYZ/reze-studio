// Let a model's physics settle at rest in the studio's own engine, and write where
// every named bone ended up: its skin matrix (world x inverse bind), 16 floats.
//
//   node --import ./lib/__tests__/register.mjs tools/zzz2pmx/settle.mjs <model.pmx> <out.json> [prefix] [frames]
//
// dressgen bakes the skirt's settled drape back in as its rest shape, so the cloth
// starts where gravity would leave it instead of sagging there on load.
import { readFileSync, writeFileSync } from "node:fs"
import { resolve } from "node:path"
import { pathToFileURL } from "node:url"

// REZE_ENGINE_DIST picks the engine build (makimadress points it at reze-engine's own,
// which reze.design runs); the studio's installed copy otherwise
const dist = process.env.REZE_ENGINE_DIST || "node_modules/reze-engine/dist"
const lib = (p) => pathToFileURL(resolve(dist, p)).href
const { PmxLoader } = await import(lib("pmx-loader.js"))
const { RezePhysics } = await import(lib("physics/physics.js"))

const [path, out, prefix = "dress_", frames = "240"] = process.argv.slice(2)
const buf = readFileSync(path)
const model = PmxLoader.loadFromBuffer(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
const physics = new RezePhysics(model.getRigidbodies(), model.getJoints())
const DT = 1 / 60
for (let f = 0; f < Number(frames); f++) {
  model.update(DT)
  physics.step(DT, model.getWorldMatrices(), model.getBoneInverseBindMatrices())
}
const skin = model.getSkinMatrices()
const result = {}
const bones = model.getSkeleton().bones
bones.forEach((b, i) => {
  if (b.name.startsWith(prefix)) result[b.name] = Array.from(skin.slice(i * 16, i * 16 + 16))
})
writeFileSync(out, JSON.stringify(result))
console.log(`settled ${frames} frames in ${dist}; ${Object.keys(result).length} bones written to ${out}`)
