import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const m = PmxLoader.loadFromBuffer(AB(readFileSync(process.argv[2])))
const live = [], dead = []
for (const x of m.getMorphing().morphs) (x.vertexOffsets.length ? live : dead).push([x.name, x.vertexOffsets.length])
console.log("LIVE (" + live.length + "):")
for (const [n, c] of live) console.log(`   ${n.padEnd(22)} ${c}`)
console.log("DEAD (" + dead.length + "): " + dead.map(d => d[0]).join(" "))
