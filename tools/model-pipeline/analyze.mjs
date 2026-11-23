import { readFileSync, existsSync } from "node:fs"
import { join, dirname, basename } from "node:path"

const { PmxLoader } = await import("file:///D:/reze-engine/engine/dist/pmx-loader.js")
const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)

const BS = String.fromCharCode(92)
const norm = (s) => s.split(BS).join("/")
const leaf = (s) => norm(s).split("/").pop()

// PNG / JPG dimensions without a decoder
function imgSize(p) {
  try {
    const b = readFileSync(p)
    if (b[0] === 0x89 && b[1] === 0x50) return [b.readUInt32BE(16), b.readUInt32BE(20), b.length]
    if (b[0] === 0xff && b[1] === 0xd8) {
      let o = 2
      while (o < b.length) {
        if (b[o] !== 0xff) { o++; continue }
        const m = b[o + 1]
        if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc)
          return [b.readUInt16BE(o + 7), b.readUInt16BE(o + 5), b.length]
        o += 2 + b.readUInt16BE(o + 2)
      }
    }
    return [0, 0, b.length]
  } catch { return [null, null, 0] }
}

const MORPH_T = { 0: "group", 1: "vertex", 2: "bone", 3: "uv", 4: "uv1", 5: "uv2", 6: "uv3", 7: "uv4", 8: "material", 9: "flip", 10: "impulse" }

function analyze(path) {
  const m = PmxLoader.loadFromBuffer(toAB(readFileSync(path)))
  const dir = dirname(path)
  const mats = m.getMaterials()
  const texs = m.getTextures()
  const bones = m.getSkeleton().bones
  const morphs = m.getMorphing().morphs
  const verts = m.getVertices()
  const idx = m.getIndices()
  const geo = m.getGeometry()

  const p = geo.positions, uv = geo.uvs
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]
  for (let i = 0; i < p.length; i += 3)
    for (let k = 0; k < 3; k++) { if (p[i + k] < lo[k]) lo[k] = p[i + k]; if (p[i + k] > hi[k]) hi[k] = p[i + k] }
  const uvlo = [1e9, 1e9], uvhi = [-1e9, -1e9]
  for (let i = 0; i < uv.length; i += 2)
    for (let k = 0; k < 2; k++) { if (uv[i + k] < uvlo[k]) uvlo[k] = uv[i + k]; if (uv[i + k] > uvhi[k]) uvhi[k] = uv[i + k] }

  let base = 0
  const matStats = mats.map((mt) => {
    const n = mt.vertexCount
    let worldA = 0, uvA = 0
    for (let f = base; f < base + n; f += 3) {
      const a = idx[f] * 3, b = idx[f + 1] * 3, c = idx[f + 2] * 3
      const ux = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]]
      const vx = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]]
      const cr = [ux[1] * vx[2] - ux[2] * vx[1], ux[2] * vx[0] - ux[0] * vx[2], ux[0] * vx[1] - ux[1] * vx[0]]
      worldA += 0.5 * Math.hypot(cr[0], cr[1], cr[2])
      const A = idx[f] * 2, B = idx[f + 1] * 2, C = idx[f + 2] * 2
      uvA += 0.5 * Math.abs((uv[B] - uv[A]) * (uv[C + 1] - uv[A + 1]) - (uv[C] - uv[A]) * (uv[B + 1] - uv[A + 1]))
    }
    base += n
    const ti = mt.diffuseTextureIndex
    let res = null
    if (ti >= 0 && texs[ti]) {
      const f = join(dir, norm(texs[ti].path))
      if (existsSync(f)) res = imgSize(f)
    }
    const density = res && res[0] && worldA > 0 ? Math.sqrt((uvA * res[0] * res[1]) / worldA) : null
    return { ...mt, tris: n / 3, texPath: ti >= 0 && texs[ti] ? texs[ti].path : "-", res, worldA, uvA, density }
  })

  const mtc = {}
  for (const mo of morphs) mtc[MORPH_T[mo.type]] = (mtc[MORPH_T[mo.type]] || 0) + 1

  return {
    file: path, name: m.name,
    verts: verts.length / 8, tris: idx.length / 3,
    bones: bones.length, morphs: morphs.length, morphTypes: mtc,
    mats: matStats, texs, bbox: [lo.map((x) => +x.toFixed(2)), hi.map((x) => +x.toFixed(2))],
    uv: [uvlo.map((x) => +x.toFixed(2)), uvhi.map((x) => +x.toFixed(2))],
    rb: m.getRigidbodies().length, joints: m.getJoints().length,
    warnings: m.getLoadWarnings(),
    boneNames: bones.map((b) => b.name),
    morphNames: morphs.map((mo) => [mo.name, MORPH_T[mo.type], mo.vertexOffsets?.length || 0]),
    height: +(hi[1] - lo[1]).toFixed(2),
  }
}

const pad = (s, n) => String(s).padEnd(n)
const results = []
for (const f of process.argv.slice(2)) {
  const a = analyze(f)
  results.push(a)
  console.log("=".repeat(104))
  console.log(`${basename(f)}   "${a.name}"`)
  console.log("=".repeat(104))
  console.log(`  verts ${a.verts}   tris ${a.tris}   bones ${a.bones}   morphs ${a.morphs} ${JSON.stringify(a.morphTypes)}`)
  console.log(`  rigidbodies ${a.rb}  joints ${a.joints}   height ${a.height}  bbox ${JSON.stringify(a.bbox)}  uv ${JSON.stringify(a.uv)}`)
  if (a.warnings.length) console.log(`  WARNINGS: ${a.warnings.join(" | ")}`)
  console.log(`  --- materials (${a.mats.length}) ---`)
  console.log(`      ${pad("tris", 8)}${pad("material", 26)}${pad("texture", 26)}${pad("res", 12)}${pad("tx/unit", 9)}${pad("sph", 5)}${pad("toon", 6)}${pad("spec", 20)}edge`)
  for (const m of a.mats) {
    const res = m.res ? `${m.res[0]}x${m.res[1]}` : "-"
    console.log(`      ${pad(m.tris, 8)}${pad(m.name.slice(0, 24), 26)}${pad(leaf(m.texPath).slice(0, 24), 26)}${pad(res, 12)}` +
      `${pad(m.density ? m.density.toFixed(0) : "-", 9)}${pad(m.sphereMode ?? "-", 5)}${pad((m.sharedToon ? "S" : "t") + m.toonTextureIndex, 6)}` +
      `${pad(m.specular.map((x) => x.toFixed(2)).join(",") + "^" + m.shininess.toFixed(0), 20)}${m.edgeFlag ? m.edgeSize.toFixed(2) : "off"}`)
  }
  console.log(`  --- textures (${a.texs.length}) ---`)
  for (const t of a.texs) {
    const fp = join(dirname(f), norm(t.path))
    const s = existsSync(fp) ? imgSize(fp) : null
    console.log(`      ${pad(t.path.slice(0, 44), 46)} ${s ? `${s[0]}x${s[1]}  ${(s[2] / 1024).toFixed(0)}KB` : "** MISSING **"}`)
  }
}

if (process.env.DUMP) {
  const { writeFileSync } = await import("node:fs")
  writeFileSync(process.env.DUMP, JSON.stringify(results, null, 1))
}
