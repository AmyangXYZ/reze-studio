import { readFileSync } from "node:fs"
const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
for (const f of process.argv.slice(2)) {
  const m = PmxLoader.loadFromBuffer(AB(readFileSync(f)))
  const bones = m.getSkeleton().bones
  const rbs = m.getRigidbodies(), joints = m.getJoints()
  const HAIR = /髪|hair|前髪|後髪|横髪|毛/i
  const hairBones = bones.map((b,i)=>[b,i]).filter(([b])=>HAIR.test(b.name))
  const rbByBone = new Map()
  rbs.forEach((r,ri)=>{ if(!rbByBone.has(r.boneIndex)) rbByBone.set(r.boneIndex,[]); rbByBone.get(r.boneIndex).push(ri) })
  console.log("=".repeat(70))
  console.log(f.split(/[\/]/).pop())
  console.log(`  total bones ${bones.length}, rigidbodies ${rbs.length}, joints ${joints.length}`)
  console.log(`  hair-named bones: ${hairBones.length}`)
  // chains: group by root ancestor whose name is hair-like
  const chains = new Map()
  for (const [b,i] of hairBones) {
    let cur = i, root = i
    while (cur >= 0 && HAIR.test(bones[cur].name)) { root = cur; cur = bones[cur].parentIndex }
    if (!chains.has(root)) chains.set(root, [])
    chains.get(root).push(i)
  }
  console.log(`  hair chains: ${chains.size}`)
  let withPhys = 0, chainLens = []
  for (const [root, members] of chains) {
    const phys = members.filter(i=>rbByBone.has(i)).length
    chainLens.push(members.length)
    if (phys) withPhys++
  }
  chainLens.sort((a,b)=>b-a)
  console.log(`  chain lengths (bones per chain): ${chainLens.join(",")}`)
  console.log(`  chains with any rigidbody: ${withPhys}/${chains.size}`)
  const hairRb = rbs.filter(r=>HAIR.test(bones[r.boneIndex]?.name ?? ""))
  console.log(`  rigidbodies on hair bones: ${hairRb.length}`)
  // sample names
  console.log(`  sample hair bone names: ${hairBones.slice(0,24).map(([b])=>b.name).join(" ")}`)
}
