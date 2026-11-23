import { readFileSync, existsSync, readdirSync } from "node:fs"
import { join, dirname, basename } from "node:path"

const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const BS = String.fromCharCode(92)
const norm = (s) => s.split(BS).join("/")
const leaf = (s) => norm(s).split("/").pop()

// The 30-odd expression morphs MMD motions actually key.
const STD_MORPHS = ["まばたき", "笑い", "ウィンク", "ウィンク2", "ウィンク右", "ウィンク２右", "はぅ", "なごみ", "びっくり", "じと目", "なぬ",
  "あ", "い", "う", "え", "お", "にやり", "にやり2", "ω", "▲", "∧", "怒り", "困る", "眉頭上", "眉頭下",
  "真面目", "上", "下", "眼球上", "眼球下", "瞳小", "ハイライト消し", "涙"]

function load(p) { return PmxLoader.loadFromBuffer(toAB(readFileSync(p))) }

for (const path of process.argv.slice(2)) {
  const m = load(path)
  const dir = dirname(path)
  const texs = m.getTextures()
  const mats = m.getMaterials()
  const bones = m.getSkeleton().bones
  const morphs = m.getMorphing().morphs

  console.log("#".repeat(90))
  console.log("# " + basename(path))
  console.log("#".repeat(90))

  // --- texture referencing ---
  const usedIdx = new Set()
  for (const mt of mats) {
    for (const k of ["diffuseTextureIndex", "sphereTextureIndex", "normalTextureIndex"]) if (mt[k] >= 0) usedIdx.add(mt[k])
    if (!mt.sharedToon && mt.toonTextureIndex >= 0) usedIdx.add(mt.toonTextureIndex)
  }
  const referenced = new Set()
  texs.forEach((t, i) => { if (usedIdx.has(i)) referenced.add(leaf(t.path).toLowerCase()) })

  const onDisk = []
  const walk = (d, rel = "") => {
    for (const e of readdirSync(d, { withFileTypes: true })) {
      if (e.isDirectory()) walk(join(d, e.name), rel + e.name + "/")
      else if (/\.(png|jpe?g|tga|bmp|dds|spa|sph)$/i.test(e.name)) onDisk.push([rel + e.name, join(d, e.name)])
    }
  }
  walk(dir)
  const unused = onDisk.filter(([r]) => !referenced.has(basename(r).toLowerCase()))
  const missing = texs.filter((t) => !existsSync(join(dir, norm(t.path))))
  const declaredUnused = texs.filter((t, i) => !usedIdx.has(i))

  let wasted = 0
  console.log(`\n  UNUSED FILES ON DISK (${unused.length}):`)
  for (const [r, full] of unused) { const s = readFileSync(full).length; wasted += s; console.log(`      ${r.padEnd(46)} ${(s / 1024).toFixed(0)}KB`) }
  console.log(`      -> ${(wasted / 1048576).toFixed(1)} MB shipped and never sampled`)
  console.log(`\n  MISSING TEXTURES (${missing.length}):`)
  for (const t of missing) {
    const users = mats.filter((mt) => mt.diffuseTextureIndex === texs.indexOf(t) || mt.sphereTextureIndex === texs.indexOf(t) || (!mt.sharedToon && mt.toonTextureIndex === texs.indexOf(t))).map((x) => x.name)
    console.log(`      ${t.path.padEnd(46)} used by: ${users.join(", ") || "(nothing)"}`)
  }
  if (declaredUnused.length) console.log(`  declared-but-unreferenced slots: ${declaredUnused.map((t) => leaf(t.path)).join(", ")}`)

  // --- sphere maps ---
  console.log(`\n  SPHERE MAPS:`)
  const sph = {}
  for (const mt of mats) {
    const key = `${mt.sphereMode}:${mt.sphereTextureIndex >= 0 && texs[mt.sphereTextureIndex] ? leaf(texs[mt.sphereTextureIndex].path) : "NONE"}`
      ; (sph[key] ||= []).push(mt.name)
  }
  for (const [k, v] of Object.entries(sph)) console.log(`      mode:${k.padEnd(34)} ${v.length} mats  (${v.slice(0, 4).join(", ")}${v.length > 4 ? "..." : ""})`)

  // --- rig ---
  const phys = new Set(m.getRigidbodies().map((r) => r.boneIndex))
  const ik = bones.filter((b) => b.ikLinks?.length).length
  const twist = bones.filter((b) => b.fixedAxis).length
  const append = bones.filter((b) => b.appendParentIndex >= 0).length
  console.log(`\n  RIG: ${bones.length} bones | ${ik} IK | ${twist} fixed-axis(twist) | ${append} append/inherit | ${phys.size} bones driven by rigidbodies`)
  console.log(`       rigidbodies ${m.getRigidbodies().length}, joints ${m.getJoints().length}`)
  const groups = {}
  for (const b of bones) {
    const g = /髪|hair/i.test(b.name) ? "hair" : /スカート|skirt|裙/i.test(b.name) ? "skirt" : /胸|bust|breast/i.test(b.name) ? "bust"
      : /袖|sleeve|マフラー|リボン|ribbon|飾|帯|布|房/i.test(b.name) ? "cloth/accessory" : "core"
      ; (groups[g] ||= []).push(b.name)
  }
  for (const [g, v] of Object.entries(groups)) console.log(`       ${g.padEnd(16)} ${v.length}`)

  // --- morphs ---
  const names = new Set(morphs.map((x) => x.name))
  const have = STD_MORPHS.filter((s) => names.has(s))
  const miss = STD_MORPHS.filter((s) => !names.has(s))
  console.log(`\n  MORPHS: ${morphs.length} total`)
  console.log(`       standard MMD expression coverage: ${have.length}/${STD_MORPHS.length}`)
  console.log(`       MISSING: ${miss.join(" ") || "(none)"}`)
  const empty = morphs.filter((x) => x.type === 1 && (x.vertexOffsets?.length || 0) === 0)
  if (empty.length) console.log(`       EMPTY vertex morphs (${empty.length}): ${empty.map((x) => x.name).slice(0, 20).join(" ")}`)
  console.log(`       all morph names: ${morphs.map((x) => x.name).join(" ")}`)
  console.log()
}
