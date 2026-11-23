import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const HAIRMAT = /头发|髪|hair/i
for (const f of process.argv.slice(2)) {
  const m = PmxLoader.loadFromBuffer(AB(readFileSync(f)))
  const bones = m.getSkeleton().bones, sk = m.getSkinning(), g = m.getGeometry(), mats = m.getMaterials()
  const rb = new Set(m.getRigidbodies().map(r => r.boneIndex))
  // a bone is "dynamic" if it or an ancestor carries a rigidbody chain under 頭
  const head = bones.findIndex(b => b.name === "頭")
  const dyn = new Set()
  bones.forEach((b, i) => { if (rb.has(i) && i !== head) dyn.add(i) })
  console.log("=".repeat(64)); console.log(f.split(/[\/]/).pop())
  let base = 0
  for (const mt of mats) {
    const n = mt.vertexCount
    if (HAIRMAT.test(mt.name)) {
      const seen = new Set()
      let dynW = 0, headW = 0, tot = 0
      for (let k = base; k < base + n; k++) {
        const v = g.indices[k]; if (seen.has(v)) continue; seen.add(v)
        tot++
        for (let j = 0; j < 4; j++) {
          const b = sk.joints[v*4+j], w = sk.weights[v*4+j]
          if (dyn.has(b)) dynW += w; else if (b === head) headW += w
        }
      }
      console.log(`  ${mt.name.padEnd(12)} ${tot} verts, ${n/3} tris`)
      console.log(`      weight on physics bones: ${(dynW/(tot*255)*100).toFixed(1)}%`)
      console.log(`      weight rigid on 頭      : ${(headW/(tot*255)*100).toFixed(1)}%`)
    }
    base += n
  }
}
