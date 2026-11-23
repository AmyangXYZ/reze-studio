import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const [a, b] = process.argv.slice(2).map(f => PmxLoader.loadFromBuffer(AB(readFileSync(f))))
const A = new Map(a.getMorphing().morphs.map(m => [m.name, m.vertexOffsets.length]))
const B = new Map(b.getMorphing().morphs.map(m => [m.name, m.vertexOffsets.length]))
const rows = [...A.keys()].map(k => [k, A.get(k), B.get(k) ?? -1]).filter(r => r[1] !== r[2])
console.log(`changed: ${rows.length}/${A.size}`)
for (const [k, x, y] of rows) console.log(`   ${k.padEnd(22)} ${String(x).padStart(6)} -> ${String(y).padStart(6)}  ${x===0?"(was dead)":""}`)
