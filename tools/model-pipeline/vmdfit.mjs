import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const { VMDLoader } = await import("file:///D:/reze-engine/engine/dist/vmd-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const model = PmxLoader.loadFromBuffer(AB(readFileSync(process.argv[2])))
const bones = new Set(model.getSkeleton().bones.map(b => b.name))
const morphs = new Set(model.getMorphing().morphs.filter(m => m.vertexOffsets.length).map(m => m.name))
for (const vmd of process.argv.slice(3)) {
  const frames = VMDLoader.loadFromBuffer(AB(readFileSync(vmd)))
  const bt = new Set(), mt = new Set()
  for (const f of frames) {
    for (const b of f.boneFrames) bt.add(b.boneName)
    for (const m of f.morphFrames) mt.add(m.morphName)
  }
  const missB = [...bt].filter(b => !bones.has(b))
  const missM = [...mt].filter(m => !morphs.has(m))
  console.log(`${vmd.split(/[\/]/).pop()}`)
  console.log(`   bone tracks ${bt.size}, unmatched ${missB.length}: ${missB.join(" ")}`)
  console.log(`   morph tracks ${mt.size}, unmatched(or dead) ${missM.length}: ${missM.join(" ")}`)
}
