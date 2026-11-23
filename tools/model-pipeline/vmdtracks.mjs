import { readFileSync } from "node:fs"
const { VMDLoader } = await import("file:///D:/reze-engine/engine/dist/vmd-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
for (const f of process.argv.slice(2)) {
  const frames = VMDLoader.loadFromBuffer(AB(readFileSync(f)))
  const m = new Map()
  for (const fr of frames) for (const k of fr.morphFrames) {
    const e = m.get(k.morphName) ?? { n: 0, max: 0 }
    e.n++; e.max = Math.max(e.max, k.weight); m.set(k.morphName, e)
  }
  console.log(f.split(/[\/]/).pop())
  for (const [k, v] of [...m].sort((a,b)=>b[1].n-a[1].n)) console.log(`   ${k.padEnd(14)} ${v.n} keys, peak ${v.max.toFixed(2)}`)
}
