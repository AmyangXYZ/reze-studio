import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const m = PmxLoader.loadFromBuffer(AB(readFileSync(process.argv[2])))
const bones = m.getSkeleton().bones
const rb = new Set(m.getRigidbodies().map(r => r.boneIndex))
// print as a tree
const kids = new Map()
bones.forEach((b,i)=>{ const p=b.parentIndex; if(!kids.has(p)) kids.set(p,[]); kids.get(p).push(i) })
const STD = /センター|グルーブ|上半身|下半身|首|頭|肩|腕|ひじ|手首|指|足|ひざ|足首|つま先|目|両目|ＩＫ|IK|全ての親|腰|捩/
function walk(i, d) {
  const b = bones[i]
  const mark = rb.has(i) ? "*" : " "
  console.log(`${mark} ${"  ".repeat(d)}[${i}] ${b.name}`)
  for (const c of (kids.get(i) ?? [])) walk(c, d + 1)
}
// only print subtrees that are NOT standard humanoid, i.e. accessory/hair chains
const head = bones.findIndex(b => b.name === "頭")
console.log(`head bone index ${head}; children of 頭 (accessories/hair usually parent here):`)
for (const c of (kids.get(head) ?? [])) walk(c, 1)
console.log("--- bones with rigidbodies, not under 頭 ---")
bones.forEach((b,i)=>{ if(rb.has(i) && !STD.test(b.name)) console.log(`  [${i}] ${b.name} parent=${bones[b.parentIndex]?.name}`) })
