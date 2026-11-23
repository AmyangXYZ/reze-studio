// Six moments of a motion, from four sides, in reze.design itself: the test every
// model change here was judged by, since no renderer in this repo shades like the
// site. Headless Chrome with WebGPU; the model folder is loaded through the site's
// own picker and never leaves the browser.
//
//   npm i playwright-core@1.48   (once, in the folder this is run from)
//   MODEL=<folder with one .pmx> MNAME=<the .pmx name> node tools/model-pipeline/studio-sheet.mjs <label> [motion.vmd]
//
// Writes sheet_<label>.png in the current directory: rows are moments spread over
// the motion, columns front / left / back / right. Without a motion, the scene's own.
// Chrome's path and the site's layout (the cast row's "Replace motion" button, the
// "Hide" toggle, the drag-to-orbit canvas) are what they were in Nov 2026.
// node shots2.mjs <name> [vmd]   -> sheet_<name>.png : rows = moments, cols = front/left/back/right
import { chromium } from "playwright-core"
import { execFileSync } from "node:child_process"
const [name, vmd] = process.argv.slice(2)
const browser = await chromium.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true,
  args: ["--headless=new", "--enable-unsafe-webgpu", "--enable-gpu", "--use-angle=d3d11", "--ignore-gpu-blocklist"] })
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
await page.goto("https://reze.design/", { waitUntil: "domcontentloaded", timeout: 60000 })
await page.waitForTimeout(3000)
for (let i = 0; i < 120; i++) { const t = await page.locator("body").innerText(); if (!t.includes("Loading models") && !t.includes("Compiling")) break; await page.waitForTimeout(1000) }
await page.waitForTimeout(2000)
const [ch] = await Promise.all([page.waitForEvent("filechooser"), page.locator('button[aria-label="Upload model folder to replace reze"]').click()])
await ch.setFiles(process.env.MODEL || "D:/reze-studio/public/models/makima-dress")
for (let i = 0; i < 120; i++) { const t = await page.locator("body").innerText(); if (t.includes(process.env.MNAME || "makima-dress") && !t.includes("Loading models") && !t.includes("Compiling")) break; await page.waitForTimeout(1000) }
await page.waitForTimeout(3000)
if (vmd) {
  await page.mouse.click(70, 216); await page.waitForTimeout(1500)
  const [c2] = await Promise.all([page.waitForEvent("filechooser", { timeout: 15000 }),
    page.locator(`button[aria-label="Replace motion for ${process.env.MNAME || "makima-dress"}"]`).locator("visible=true").first().click()])
  await c2.setFiles(vmd)
  await page.waitForTimeout(4000)
  await page.screenshot({ path: `chk_${name}.png` })
}
const times = [...(await page.locator("body").innerText()).matchAll(/(\d+):(\d\d)/g)].map(m => +m[1] * 60 + +m[2])
const dur = Math.min(Math.max(...times, 10), 100)
console.log("duration", dur)
await page.getByText("Hide", { exact: true }).click().catch(() => {})
await page.waitForTimeout(3000)
const c = { x: 640, y: 450 }
const drag = async (dx) => { await page.mouse.move(c.x, c.y); await page.mouse.down(); await page.mouse.move(c.x + dx, c.y, { steps: 15 }); await page.mouse.up(); await page.waitForTimeout(700) }
await page.keyboard.press("Space")
const files = []
let k = 0
const N = 6, gap = Math.max(1500, (dur * 1000 - 1500) / N)
for (const wait of Array(N).fill(gap)) {
  await page.waitForTimeout(wait)
  await page.keyboard.press("Space")          // pause
  await page.waitForTimeout(600)
  for (let a = 0; a < 4; a++) {
    const f = `t_${name}_${k}_${a}.png`; await page.screenshot({ path: f, clip: { x: 290, y: 60, width: 700, height: 840 } }); files.push(f)
    if (a < 3) await drag(250)
  }
  await drag(-750)
  await page.keyboard.press("Space")          // resume
  k++
}
await browser.close()
execFileSync("python", ["-c", `
from PIL import Image
import sys
fs=sys.argv[1:]; ims=[Image.open(f).resize((350,420)) for f in fs]
o=Image.new('RGB',(350*4,420*(len(ims)//4)),'white')
for i,im in enumerate(ims): o.paste(im,((i%4)*350,(i//4)*420))
o.save('sheet_${name}.png')`, ...files])
console.log("sheet_" + name + ".png")
