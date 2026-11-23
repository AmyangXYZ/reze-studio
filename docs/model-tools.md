# Model tools: handoff notes

The Python under `tools/` builds and repairs the PMX models the studio loads. The models
themselves stay local (`public/models/` is ignored); these scripts are the record of how
each was made, and most rebuild one with a single command.

Everything runs from the repo root with `python3` and numpy, scipy and Pillow. Each
script's docstring says what it does and why; this page is the map.

## Reading and writing PMX

- `pmx.py` reads a PMX into plain lists and dicts; `pmxw.py` writes one back. The pair
  round-trips `reze.pmx` byte-identical, so a script that writes only what it changed
  leaves the rest exactly as it was.
- A rigid body's `nocollide` field holds the collides-with mask as stored: the engine
  pairs two bodies only when each one's mask holds the other's group bit
  (`node_modules/reze-engine/dist/physics/body.js`).
- `holefill.slices(m)` gives each material's triangles; `roundring.shells(V, T)` splits
  triangles into connected shells, welded by position.
- `preview.py <pmx> out.png [ymin ymax]` renders front, side and back. It colours per
  vertex, with no transparency and no shading groups. It shows shape and placement, and
  it cannot judge colour, eyes or skin layers.

## Head swaps: reze, or any head, on another body

`headswap.py` puts a head on a 深空之眼 body; `swaps.py` holds every swap's recipe, so
they all rebuild together:

    python3 tools/zzz2pmx/swaps.py reze-tropic makima

The series shares one body frame, so the host stays as shipped apart from its head.
`headgraft.py` places the head by fitting the two faces at the head's own size,
`chaingraft.py` carries its hair chains (bones, rigid bodies, joints), and `prune`,
`fixrig` and `publish` run last. Recipe options worth knowing:

| option | for |
| --- | --- |
| `rename` | material names the studio's classifier understands (`皮肤 -> skin`, `袜子 -> 袜子_stockings`) |
| `scale=neck_scale` / `ratio_scale` | a smaller host brought to 塞勒涅's neck, or to reze-maid's ankle, hip and neck (`pmxscale.knots`) |
| `seated=True` | a host whose face is another size: seat the head on the neck opening instead of the face |
| `hat` | a hat inside a body material, split out by the bones it rides |
| `head`, `take` | another model's head instead of reze's (Makima) |
| `pre`, `post` | steps before and after: build a head, fit headwear to the new head (`headwear_on_reze`) |

## Repairs on a built model, in place

| tool | does |
| --- | --- |
| `paintsplit.py` | clothing painted onto a skin material into its own material: by bone, height and shell size, triangles mostly not skin-coloured; `--refine` splits triangles along the painted edge, `--whole` takes a selection the paint cannot tell from skin, `--merge` undoes it |
| `collide.py` | moves bodies into a collision group and says what they collide with |
| `feet.py` | stands a model on the floor and puts its toe IK targets at the toe tip |
| `headwear.py` | moves (and scales) headwear with its bones and bodies |
| `headsize.py`, `morphfix.py` | bring a head to reze's size; check or repair expression morphs against `reze.pmx` |
| `fixrig.py` | moves weight off bones that have a granted `D` twin; always last |

## A garment drafted on the body: `dressgen.py`

    python3 tools/zzz2pmx/makimadress.py            # -> public/models/makima-dress/
    python3 tools/zzz2pmx/makimadress.py --dress    # the dress again on the swap already there

> **Superseded.** The published `makima-dress` is now the qipao build,
> `tools/zzz2pmx/qipaosimple.py` (Makima's head on 陵光's body and qipao, 陵光's own
> bust). `qipaobust.py` reshaped that bust after 庚辰 and after reze; every version was
> rejected in the site, and only its `seal_window` is still used. `makimadress.py` still writes to
> `public/models/makima-dress/` and would overwrite it, so point its output elsewhere
> before running it. Its last output is kept in
> `backups/makima-dress/2026-11-06_selene-dress_original/`.

Makima's published head on the whole bare 塞勒涅 body `bare.py` builds (its `_work`
stage, before reze's head, copied to `public/models/selene-bare`; `bare.py` wants the
base at `public/models/塞勒涅/塞勒涅.pmx`, a copy of 塞勒涅2.0). The dress top is her
skin painted black from the neckline to the wrists; from under the bust a cloth tube
drafted from the body (slices, each slice's convex hull as a radius per angle) hangs
as an A-line to mid-calf on 不良夜灰's skirt rig. Built twice, the second time on the
drape the first settled into (`settle.mjs`, in reze-engine's own build beside this
repo: the studio's `node_modules` held 0.50.7 while reze.design runs 0.68).

What it took to get there, in the order it was learned:

- **Start from a whole body.** Stitching a bodice out of 海滩漫步's skin, 沉醉旖旎's
  cups and reze-selene's breasts left seams, flaps that split in motion and a step at
  every join, and each patch over them was another seam. `bare.py` already closes
  every costume hole in 塞勒涅 and checks the rims; paint that.
- **Paint the sleeves, draft the rest.** A bodice and sleeves drafted as separate
  tubes met in a visible seam at the shoulder and cracked when the arm moved. But
  painting the whole torso black was a bodysuit, not a dress, with a step where paint
  met cloth at the waist. One cloth tube from hem to neckline at an even ease, and the
  arm's own skin painted for the sleeves, running in under the tube's shoulder edge.
- **Never draft a convex hull over the bust.** A horizontal slice's hull runs flat
  from breast to breast and out to the ribs: the bust came out as a plane, too high and
  too large. Above the waist read the body's own radius per angle and add the ease;
  keep the hull only across the cleavage and down the spine.
- **Cut the neckline along a curve, on refined skin.** Drawn as a height per angle the
  line ran along sloping shoulders in steps; an oval dome round the neck's base meets
  the body in one arc. The skin's triangles are large there: split them finer before
  the cut or the curve is a polygon. The back is a shallower U drawn from behind.
- **Copy 不良夜灰's rig as it is, and look at it in the studio.** Its panels are boxes
  1.4 wide on columns 0.3-0.9 apart (an overlapping wall), its colliders far fatter
  than the legs (thigh 0.085, shin 0.14 of leg length), its lower rows far freer than
  its upper. My capsules 0.32 wide were rods with gaps; a knee went between them. Take
  its rows by relative position so a shorter skirt still ends at its hem's freedom.
  Note it has no leg mesh at all; "no legs poke" there means the wall holds the cloth.
- **Fit the colliders to the skirt, not the skirt to the colliders.** Drafted round
  fat colliders the skirt was a stiff barrel. Draft the A-line from the body, then
  give each collider the largest radius that stays inside it (`fit_inside`).
- **Weight the skirt as 不良夜灰 is weighted: two rows at most.** Its every skirt
  vertex sits on two neighbouring columns of ONE row (BDEF2), and its mesh has a
  vertex row at every bone row. Blended over three rows (a B-spline) ours averaged
  the rows and every swing blurred into a soft bulge; on one row alone it was a
  staircase of bands that tore open between a pinned row and a free one. Linear
  between the two nearest rows hangs like cloth. Put row 0 above the hip joint (its
  is 1.7 above, at its scale) and keep rows about 1.0 apart.
- **A smoothing pass can push the body through the cloth.** Smoothing the drafted
  radius over the hips flattened the seat's crest; the skin stood 0.14 past the
  cloth at the back, a pale hole in every frame that looked like torn physics.
  Clamp any smoothed band to the body's own measured radius, not the hull.
- **Clear the baked drape off the body, and carry the rig with it.** The settled
  drape sags in at the seat under the body's crest. Running the clearance on the
  baked points alone moved the mesh but not the physics rest: the panels still sat
  inside her and pushed the cloth back on the first frame. Lift the skirt's nodes by
  the mean lift of the cloth around each, and rewrite their tails.
- **Judge the legs in reze.design, not only headless** (`tools/model-pipeline/studio-sheet.mjs`). A leak score from legs drawn
  as tubes on the leg bones ranked thicker capsules and softer springs best; in the
  site the legs came out anyway. Six moments by four angles of two dances is the test.
- **Read the body off its triangles, not its vertices.** Rings 0.35 apart over the hip
  let slices between them dip under the skin.
- **Mind the sign of a cloth joint's swing.** With Y up the column and Z out of the
  cloth, outward is positive rotation about X.
- **Bake the drape.** Rigged on the drafted shape the hem sank on load; rigged on the
  shape it settles into, it starts where gravity leaves it.
- **Bend between rows in a curve.** Weighted linearly between two rows the cloth is a
  polyline creased at every row; a quadratic B-spline over three rows is smooth. A
  thigh-follow weight at the skirt's top creased it too; the wall makes it unneeded.
- **Remove what the dress covers by the dress, not by rule.** Signed distance to the
  cloth, never an arm's; where the tube sinks into the paint, let the distance decide
  point by point or the two surfaces overlap in a lighter band.
- **A cloned material brings its sphere map.** The dress material was a copy of the
  shoes' and kept their additive metal sphere map: wherever the cloth's normals tilted
  (under the bust, a sleeve's shadow side) a lighter band appeared that no geometry
  change touched. Clear `sph` on cloth.
- **Test motion headless** for physics stability (`PmxLoader` + `RezePhysics`, then
  skin the mesh), and in the studio for how it looks.

## A new character from parts: `hairmix.py`

    python3 tools/zzz2pmx/hairmix.py makima [out-dir]

A host that keeps its own face and morphs, its hair off (or trimmed), hair pieces from
other models grafted on with their chains, every hair sheet through one colour ramp, and
an iris from `iris.py`. Makima's head is built this way, then `swaps.py makima` puts it
on 塞尔凯特's body.

## Lessons that cost time

**Looks are judged in the studio.** The preview renderer and every metric here miss
toon shading, alpha and the shader groups. Make one change, hand it over, wait for a
screenshot. Reze-design's Aether Gazer style shades the Face and Body graphs differently,
so texture colours that match on paper do not match on screen.

**The studio caches textures by file name.** A recoloured sheet under its old name shows
the old colours. `hairmix` puts a hash of the colours in every sheet name.

**Recolour by brightness ratio.** `hairmix.recolor` gives each pixel the ramp colour
whose brightness stands to the base colour's as the pixel's stands to its sheet's
median, reading the ramp's brightness curve backwards. Two shortcuts failed first:
stretching each sheet between its own percentiles amplified a narrow dark sheet ninefold
(every faint stroke and jagged line edge came out crimson on pink), and placing pixels
along the ramp by stops flattened a light sheet, because the ramp's brightness barely
climbs through its red middle. Patching either one (contrast, a knee, a detail boost)
only moved the symptom.

**Copied materials carry indices into the donor's texture list.** A material's `sph` and
`toon` must be re-pointed by file, or they land on whatever the host has at that index
(Makima's braid once wore the host's skin as a sphere map).

**Grafted chains need their collisions confined.** A donor's "collide with everything"
means its own body there, and on a new host it also catches the host's earrings, neck
ornaments and clothing ribbons. A host head body a strand starts inside pushes it away
from the first frame. `hairmix.confine` handles both.

**Anything that touches the body runs after the swap**, and `fixrig` runs last of all:
every graft can put weight back on the IK effector.

**Hand-tuned models are edited only where asked.** `reze.pmx` carries tuning that exists
nowhere else. Record the md5 before and after, keep an untouched copy somewhere that
outlives the session, and prove the rest unchanged.

**Measure before you cut.** Read the mesh, the bones and the texture before deciding;
render the result and look at it before trusting a number. A per-pixel key can flicker
across a painted texture's grain and mottle it; a material edge can only follow
triangle edges.

**Physics can be tested headless.** reze-engine's `PmxLoader` and `RezePhysics` run in
Node with the studio's resolve hook (`node --import ./lib/__tests__/register.mjs`).
`model.update()` resets local rotations, so drive bones with `setBoneRotationOffset`, and
switch IK off or the foot IK holds the legs in place.
