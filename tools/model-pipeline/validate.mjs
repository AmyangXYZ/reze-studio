/**
 * Gate a rebuilt PMX before it ever reaches the studio.
 *
 * Written after a hair re-rig shipped that exploded the model into flat sheets
 * on load. Every check here corresponds to a failure this pipeline actually
 * produced: unweighted vertices, degenerate bones, morph-offset inflation from
 * subdivision, and texture bloat from per-pixel noise. Eyeballing a render does
 * not catch any of them.
 *
 *   node --import <register.mjs> validate.mjs <candidate.pmx> [baseline.pmx]
 *
 * Exits non-zero if any FAIL fires, so it can gate a build.
 */
import { readFileSync, existsSync, statSync } from "node:fs"
import { dirname, join, basename } from "node:path"

const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const AB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const BS = String.fromCharCode(92)
const norm = (s) => s.split(BS).join("/")

const [candPath, basePath] = process.argv.slice(2)
if (!candPath) {
  console.error("usage: validate.mjs <candidate.pmx> [baseline.pmx]")
  process.exit(2)
}

const fails = []
const warns = []
const notes = []
const fail = (m) => fails.push(m)
const warn = (m) => warns.push(m)
const note = (m) => notes.push(m)

const model = PmxLoader.loadFromBuffer(AB(readFileSync(candPath)))
const dir = dirname(candPath)
const bones = model.getSkeleton().bones
const skin = model.getSkinning()
const geo = model.getGeometry()
const morphs = model.getMorphing().morphs
const mats = model.getMaterials()
const texs = model.getTextures()
const rbs = model.getRigidbodies()
const joints = model.getJoints()
const nv = geo.positions.length / 3

note(`${basename(candPath)}: ${nv} verts, ${geo.indices.length / 3} tris, ${bones.length} bones, ` +
  `${morphs.length} morphs, ${rbs.length} rigidbodies, ${joints.length} joints`)

// ---------------------------------------------------------------- skinning
// A vertex whose weights do not sum to 1 gets dragged toward the model origin by
// whatever is left over. That is what turns hair into flat sheets radiating off
// the head -- the single most destructive failure this pipeline has produced.
let badSum = 0, badJoint = 0, worstSum = 255
for (let v = 0; v < nv; v++) {
  let s = 0
  for (let k = 0; k < 4; k++) {
    const j = skin.joints[v * 4 + k], w = skin.weights[v * 4 + k]
    if (w > 0 && (j < 0 || j >= bones.length)) badJoint++
    s += w
  }
  if (Math.abs(s - 255) > 2) { badSum++; worstSum = Math.min(worstSum, s) }
}
if (badJoint) fail(`${badJoint} weight entries reference a bone index outside 0..${bones.length - 1}`)
if (badSum) fail(`${badSum} vertices have weights summing outside 255+-2 (worst ${worstSum}) ` +
  `-- these collapse toward the origin and render as stretched sheets`)
else note(`skinning: all ${nv} vertices normalised`)

// ---------------------------------------------------------------- skeleton
let cyc = 0, badParent = 0
for (let i = 0; i < bones.length; i++) {
  const p = bones[i].parentIndex
  if (p < -1 || p >= bones.length) { badParent++; continue }
  let hops = 0
  for (let c = p; c >= 0; c = bones[c].parentIndex) if (++hops > bones.length) { cyc++; break }
}
if (badParent) fail(`${badParent} bones have an out-of-range parent index`)
if (cyc) fail(`${cyc} bones sit in a parent cycle`)

// Degenerate bones: a chain link with no length has no stable orientation, and
// the physics solver will happily spin it to infinity.
const world = bones.map((b, i) => {
  let p = [0, 0, 0], cur = i
  while (cur >= 0) { const t = bones[cur].bindTranslation; p = [p[0] + t[0], p[1] + t[1], p[2] + t[2]]; cur = bones[cur].parentIndex }
  return p
})
// Only physics-driven links matter here. MMD rigs are full of legitimate
// co-located helper bones -- 肩P/肩C, 腰キャンセル, and the D-bone duplicates all
// sit exactly on their parent by design, and flagging those is noise.
const rbBone = new Set(rbs.filter((r) => r.type !== 0).map((r) => r.boneIndex))
let degen = []
for (let i = 0; i < bones.length; i++) {
  const p = bones[i].parentIndex
  if (p < 0) continue
  if (!rbBone.has(i)) continue
  const d = Math.hypot(world[i][0] - world[p][0], world[i][1] - world[p][1], world[i][2] - world[p][2])
  if (d < 1e-4) degen.push(`${bones[p].name}->${bones[i].name}`)
}
if (degen.length) fail(`${degen.length} zero-length links on PHYSICS bones ` +
  `(no stable orientation, the solver will spin them): ${degen.slice(0, 8).join(", ")}`)

let nan = bones.filter((b) => b.bindTranslation.some((x) => !Number.isFinite(x)))
if (nan.length) fail(`${nan.length} bones have non-finite positions: ${nan.slice(0, 5).map((b) => b.name).join(", ")}`)

// ---------------------------------------------------------------- physics
let badRbBone = 0
for (const r of rbs) if (r.boneIndex < -1 || r.boneIndex >= bones.length) badRbBone++
if (badRbBone) fail(`${badRbBone} rigidbodies reference an invalid bone`)
let badJ = 0
for (const j of joints) {
  if (j.rigidbodyIndexA < 0 || j.rigidbodyIndexA >= rbs.length) badJ++
  else if (j.rigidbodyIndexB < 0 || j.rigidbodyIndexB >= rbs.length) badJ++
  else if (j.rigidbodyIndexA === j.rigidbodyIndexB) badJ++
}
if (badJ) fail(`${badJ} joints reference an invalid or self-paired rigidbody`)

// A dynamic body with no joint anchoring it to anything is a free particle: it
// falls away from the model and drags its bone's vertices with it.
const jointed = new Set()
for (const j of joints) { jointed.add(j.rigidbodyIndexA); jointed.add(j.rigidbodyIndexB) }
const floating = rbs.map((r, i) => [r, i]).filter(([r, i]) => r.type !== 0 && !jointed.has(i))
if (floating.length) fail(`${floating.length} dynamic rigidbodies have no joint: ` +
  `${floating.slice(0, 6).map(([r]) => r.name).join(", ")} -- these fly off on the first physics step`)

// Every dynamic chain must reach a kinematic (type 0) body, or the whole chain
// is unanchored no matter how well jointed it is internally.
const adj = new Map()
for (const j of joints) {
  if (!adj.has(j.rigidbodyIndexA)) adj.set(j.rigidbodyIndexA, [])
  if (!adj.has(j.rigidbodyIndexB)) adj.set(j.rigidbodyIndexB, [])
  adj.get(j.rigidbodyIndexA).push(j.rigidbodyIndexB)
  adj.get(j.rigidbodyIndexB).push(j.rigidbodyIndexA)
}
let unanchored = []
for (let i = 0; i < rbs.length; i++) {
  if (rbs[i].type === 0) continue
  const seen = new Set([i]); const q = [i]; let ok = false
  while (q.length) {
    const c = q.pop()
    if (rbs[c].type === 0) { ok = true; break }
    for (const n of (adj.get(c) ?? [])) if (!seen.has(n)) { seen.add(n); q.push(n) }
  }
  if (!ok) unanchored.push(rbs[i].name)
}
if (unanchored.length) fail(`${unanchored.length} dynamic rigidbodies are not connected to any ` +
  `kinematic anchor: ${unanchored.slice(0, 6).join(", ")}`)

// Absurd capsule/box extents wreck the solver.
for (const r of rbs) {
  const s = r.size ?? {}
  const mx = Math.max(s.x ?? 0, s.y ?? 0, s.z ?? 0)
  if (!Number.isFinite(mx)) fail(`rigidbody ${r.name} has non-finite size`)
  else if (mx > 8) warn(`rigidbody ${r.name} is very large (${mx.toFixed(2)} units) -- check unit scale`)
}

// ---------------------------------------------------------------- textures
let missing = [], bytes = 0
for (const t of texs) {
  const p = join(dir, norm(t.path))
  if (!existsSync(p)) missing.push(t.path)
  else bytes += statSync(p).size
}
if (missing.length) fail(`${missing.length} texture(s) missing: ${missing.join(", ")}`)
note(`textures: ${texs.length} referenced, ${(bytes / 1048576).toFixed(1)} MB on disk`)
if (bytes > 20 * 1048576) warn(`texture payload ${(bytes / 1048576).toFixed(1)} MB is large for a web load`)

for (const m of mats) {
  if (m.sphereMode > 0 && m.sphereTextureIndex < 0)
    warn(`material "${m.name}" asks for sphere mode ${m.sphereMode} but has no sphere texture (renders as off)`)
  if (!m.sharedToon && m.toonTextureIndex >= 0 && !texs[m.toonTextureIndex])
    fail(`material "${m.name}" references a toon texture slot that does not exist`)
}

// ---------------------------------------------------------------- morphs
const dead = morphs.filter((m) => m.type === 1 && m.vertexOffsets.length === 0)
if (dead.length) note(`${dead.length} morphs are empty: ${dead.slice(0, 10).map((m) => m.name).join(" ")}` +
  (dead.length > 10 ? " ..." : ""))

// ---------------------------------------------------------------- baseline
if (basePath && existsSync(basePath)) {
  const b = PmxLoader.loadFromBuffer(AB(readFileSync(basePath)))
  const bm = new Map(b.getMorphing().morphs.map((m) => [m.name, m.vertexOffsets.length]))
  const bVerts = b.getGeometry().positions.length / 3
  const dv = nv - bVerts
  note(`vs baseline: ${bVerts} -> ${nv} verts (${dv >= 0 ? "+" : ""}${dv})`)

  // Subdivision silently gave every morph ~1720 extra offsets once, because new
  // vertices land off-basis in each shape key. A uniform gain across unrelated
  // morphs is the signature.
  const gains = []
  for (const m of morphs) {
    const before = bm.get(m.name)
    if (before === undefined || before === 0) continue
    gains.push(m.vertexOffsets.length - before)
  }
  if (gains.length > 8) {
    const sorted = [...gains].sort((a, b2) => a - b2)
    const med = sorted[sorted.length >> 1]
    const spread = sorted[sorted.length - 1] - sorted[0]
    if (med > 200 && spread < med * 0.5)
      fail(`every morph gained ~${med} offsets uniformly -- new vertices are off-basis in ` +
        `each shape key (topology edit made with a morph active, or without re-pinning)`)
  }
  const lost = [...bm].filter(([n, c]) => c > 0 && !morphs.some((m) => m.name === n && m.vertexOffsets.length > 0))
  if (lost.length) fail(`${lost.length} morphs that had data are now empty: ${lost.slice(0, 8).map(([n]) => n).join(" ")}`)

  const bb = new Set(b.getSkeleton().bones.map((x) => x.name))
  const droppedBones = [...bb].filter((n) => !bones.some((x) => x.name === n))
  if (droppedBones.length) fail(`${droppedBones.length} bones disappeared: ${droppedBones.slice(0, 8).join(" ")}`)
}

// ---------------------------------------------------------------- report
const pad = (s) => String(s)
for (const n of notes) console.log(`  ok    ${pad(n)}`)
for (const w of warns) console.log(`  WARN  ${pad(w)}`)
for (const f of fails) console.log(`  FAIL  ${pad(f)}`)
console.log(fails.length ? `\n${fails.length} FAILURE(S) -- do not ship` : `\nall checks passed`)
process.exit(fails.length ? 1 : 0)
