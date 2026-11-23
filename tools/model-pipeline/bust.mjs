import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const m = PmxLoader.loadFromBuffer(AB(readFileSync(process.argv[2])))
const bones = m.getSkeleton().bones
// bindTranslation is parent-relative; walk to the root for model space.
const world = bones.map((b, i) => {
  let p = [0, 0, 0], cur = i
  while (cur >= 0) { const t = bones[cur].bindTranslation; p = [p[0]+t[0], p[1]+t[1], p[2]+t[2]]; cur = bones[cur].parentIndex }
  return p
})
const bustIdx = bones.map((b,i)=>[b,i]).filter(([b])=>/胸/.test(b.name))
console.log("--- 胸 bones (model space) ---")
for (const [b,i] of bustIdx) console.log(`  [${i}] ${b.name.padEnd(10)} world=${world[i].map(x=>x.toFixed(2)).join(",")}  parent=${bones[b.parentIndex]?.name}`)

// skin weights: which vertices are actually driven by the bust bones
const sk = m.getSkinning(), g = m.getGeometry(), mats = m.getMaterials()
const bustSet = new Set(bustIdx.map(([,i])=>i))
const drivenBy = new Map()
const nv = g.positions.length/3
const vertBust = new Uint8Array(nv)
for (let v = 0; v < nv; v++) {
  let w = 0
  for (let k = 0; k < 4; k++) if (bustSet.has(sk.joints[v*4+k])) w += sk.weights[v*4+k]
  if (w > 20) vertBust[v] = 1
}
console.log(`--- vertices weighted to 胸 bones: ${vertBust.reduce((a,b)=>a+b,0)} / ${nv}`)
let base = 0
for (const mt of mats) {
  const n = mt.vertexCount
  let hits = 0, tot = 0
  const seen = new Set()
  for (let f = base; f < base + n; f++) { const vi = g.indices[f]; if (!seen.has(vi)) { seen.add(vi); tot++; if (vertBust[vi]) hits++ } }
  if (hits) console.log(`  ${mt.name.padEnd(24)} ${hits}/${tot} verts driven by 胸 bones  (${(mt.vertexCount/3)} tris total)`)
  base += n
}
