"use client"

import {
  useState,
  useRef,
  useEffect,
  useLayoutEffect,
  useCallback,
  useMemo,
  type RefObject,
} from "react"
import {
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Flag,
  Pause,
  Play,
  Scissors,
  ZoomIn,
  ZoomOut,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Popover, PopoverAnchor, PopoverContent } from "@/components/ui/popover"
import { MARKER_COLOR, MARKER_TEXT, neighbourMarker, toggleMarker, type Marker } from "@/lib/markers"
import { cn, monoFont, DEFAULT_STUDIO_CLIP_FRAMES } from "@/lib/utils"
import { useT, type Dictionary } from "@/lib/i18n"
import {
  ArrangeView,
  useArrangementEnd,
  useRemoveSelectedPlacements,
  useActiveOffset,
  useCopySelectedPlacements,
  useCutSelectedPlacements,
  usePastePlacements,
  useSplitAtPlayhead,
} from "@/components/arrange-view"
import { useStudioActions, useStudioSelector, type SelectedKeyframe } from "@/context/studio-context"
import { usePlayback, usePlaybackFrameRef } from "@/context/playback-context"
import type { AnimationClip, BoneKeyframe, CameraKeyframe, MorphKeyframe } from "reze-engine"
import { bezierInterpolate, Quat } from "reze-engine"
import {
  type Channel,
  quatToEuler,
  sampleBoneTrackAt,
  sampleMorphTrackAt,
  ROT_CHANNELS,
  TRA_CHANNELS,
  CAMERA_TABS,
  CAMERA_CHANNELS,
  CAMERA_DEFAULT_TAB,
  cameraChannelsForTab,
  cameraIpPair,
  isCameraTab,
  boneDisplayLabel,
} from "@/lib/animation"

// ─── Timeline constants ─────────────────────────────────────────────────
const DOPE_H = 34
/** The music lane, under the dopesheet. Present only when a track is loaded —
 *  an empty strip would cost the curves height for nothing. */
const AUDIO_H = 26
const RULER_H = 17
// Wide enough for the longest lane name in the gutter ("Music" at 10px, right
// aligned with 6px of padding). Every x-position in this canvas is derived from
// it — the scroll origin, the curve clip, the zoom-to-fit maths — so widening
// the gutter is this one number and nothing else.
const LABEL_W = 42
/** The arrangement's header column: a lane number and one toggle. Lanes are
 *  managed automatically, so there is nothing else for it to hold. */
const ARRANGE_LABEL_W = 52
const DOT_R = 3.5
const DIAMOND = 5
const MIN_PX = 0.5
/**
 * How far the ARRANGEMENT can zoom out, in pixels per frame.
 *
 * Two orders of magnitude below the keyframe view's floor, because the two are
 * looking at different things. A dopesheet below half a pixel per frame is a
 * smear of diamonds and there is no reason to go there; an arrangement is
 * clips end to end, and several minutes of them has to fit on screen at once
 * or the view cannot answer the question it exists for. At 0.02 a nine-hundred
 * pixel lane holds about twenty-five minutes.
 */
const ARRANGE_MIN_PX = 0.02
const MAX_PX = 40
const Y_ZOOM_MIN = 0.5
const Y_ZOOM_MAX = 8

function minPxPerFrameForViewport(
  trackWidthPx: number,
  frameCount: number,
  floor: number,
  labelWidth: number,
): number {
  if (frameCount <= 0 || trackWidthPx <= labelWidth + 1) return floor
  const fit = (trackWidthPx - labelWidth) / frameCount
  return Math.max(floor, Math.min(fit, MAX_PX))
}

// 127-space wrapper over the engine's VMD bezier evaluator.
function bezierY(cp0: { x: number; y: number }, cp1: { x: number; y: number }, t: number) {
  return bezierInterpolate(cp0.x / 127, cp1.x / 127, cp0.y / 127, cp1.y / 127, t)
}

const C = {
  bg: "rgba(0,0,0,0)",
  curveBg: "rgba(0,0,0,0)",
  ruler: "rgba(0,0,0,0)",
  rulerText: "#9ca3af",
  // The same lavender-grey the unselected keyframe diamonds use. The waveform
  // and the dopesheet are both reference material in the same gutter, so they
  // read as one layer — and staying neutral keeps the red playhead legible
  // where it crosses, which every saturated hue tried and failed to do.
  audioWave: "rgba(170,170,195,0.55)",
  rulerTick: "#2a2a34",
  rulerMajor: "#3a3a48",
  grid: "#161620",
  axis: "#222233",
  axisZero: "#2c2c44",
  playhead: "#d83838",
  diamondSel: "#5aa0f0",
  keyDotSel: "#9ca3af",
  dopeBg: "rgba(0,0,0,0)",
  dopeBorder: "#222230",
  dopeLabel: "#9ca3af",
  dopeLabelNum: "#6b7280",
  rotX: "#e25555",
  rotY: "#44bb55",
  rotZ: "#4477dd",
  traX: "#e2a055",
  traY: "#55bba0",
  traZ: "#7755dd",
  label: "#9ca3af",
  tabBg: "rgba(0,0,0,0)",
  tabActive: "#2a2a36",
  tabText: "#9ca3af",
  tabTextActive: "#9ca3af",
  toolbarOnAccent: "#0f0f12",
  border: "border",
  frameBadge: "#1a1a22",
  frameBadgeText: "#9ca3af",
  sidebarBg: "rgba(0,0,0,0)",
  sidebarGroup: "#888898",
  sidebarBone: "#666672",
  sidebarActive: "#5aa0f0",
  sidebarGroupBg: "rgba(0,0,0,0)",
  sidebarHover: "#1e1e28",
} as const

/** Resolved from --font-mono, so the canvas letters match the chrome's — see
 *  monoFont(). A call, not a constant: the variable is only readable once the
 *  document exists, and this module is evaluated during import. */
const FONT = () => monoFont()

function padFrame4(n: number) {
  return String(Math.max(0, Math.round(n))).padStart(4, "0")
}

const ALL_CHANNELS: Channel[] = [...ROT_CHANNELS, ...TRA_CHANNELS]

function getChannelsForTab(tab: string): Channel[] {
  if (tab === "morph" || isCameraTab(tab)) return []
  if (tab === "allRot") return ROT_CHANNELS
  if (tab === "allTra") return TRA_CHANNELS
  const ch = ALL_CHANNELS.find((c) => c.key === tab)
  return ch ? [ch] : ROT_CHANNELS
}

/**
 * No tick cap: the value has no natural limit, so ticks follow the view and
 * keep labelling as you zoom out.
 *
 * The bounded cases are the ones where the range IS the value's range —
 * rotation's ±180 and a morph weight's 0..1 — where a tick past the end would
 * label a number the channel cannot hold. A translation, a camera distance and
 * a field of view have no such edge; capping them just stopped the axis
 * labelling halfway up the graph.
 */
const UNBOUNDED = { tickMin: -Infinity, tickMax: Infinity }

function getAxisConfig(tab: string) {
  // Camera channels each live in their own units — a target coordinate, an
  // angle, a (negative) distance, a field of view — so they get their own
  // ranges rather than borrowing a bone's.
  if (tab === "camAllTgt" || tab === "camTx" || tab === "camTy" || tab === "camTz") {
    // A world position has no natural bound — see UNBOUNDED below.
    return { min: -30, max: 30, ...UNBOUNDED, unit: "", side: "left" as const, step: 10, subStep: 5 }
  }
  if (tab === "camAllRot" || tab === "camRx" || tab === "camRy" || tab === "camRz") {
    return { min: -180, max: 180, tickMin: -180, tickMax: 180, unit: "\u00b0", side: "left" as const, step: 90, subStep: 45 }
  }
  if (tab === "camDist") {
    // MMD distance is negative — the camera sits behind its target.
    return { min: -80, max: 5, ...UNBOUNDED, unit: "", side: "left" as const, step: 20, subStep: 10 }
  }
  if (tab === "camFov") {
    return { min: 0, max: 130, ...UNBOUNDED, unit: "\u00b0", side: "left" as const, step: 30, subStep: 15 }
  }
  if (tab === "morph") {
    // Weight is [0, 1], but a keyframe sitting exactly on that boundary is
    // hard to click when the plotted range matches it exactly — a margin on
    // both ends keeps 0 and 1 off the very edge of the graph. tickMin/tickMax
    // hold the tick loop to the real [0, 1] data range regardless — the
    // margin is for click targets, not for drawing ticks past the data.
    return { min: -0.1, max: 1.1, tickMin: 0, tickMax: 1, unit: "", side: "left" as const, step: 0.25, subStep: 0.125 }
  }
  const chans = getChannelsForTab(tab)
  const isRot = chans[0].group === "rot"
  if (isRot) {
    // ±180 is the actual domain of a euler component — the same range the
    // camera rotation tab above already uses, for the same values in the same
    // units. This was ±90, which quietly clipped half of it: a turn past 90°
    // ran off the top of the plot and simply was not there to read, which is
    // its own reason a rotation past 180° was impossible to build against.
    // Y-zoom gets the old, tighter scale back for a bone that only moves a
    // little.
    //
    // Plotted to ±200 for the same reason morph weight is plotted to [-0.1,
    // 1.1]: a keyframe sitting exactly on the boundary is hard to see and
    // harder to grab when the plot ends precisely where the data does. The
    // extra 20° is a click target, not a value — tickMin/tickMax hold the
    // ticks and labels to the real ±180.
    return { min: -200, max: 200, tickMin: -180, tickMax: 180, unit: "°", side: "left" as const, step: 90, subStep: 45 }
  } else {
    return { min: -10, max: 10, ...UNBOUNDED, unit: "", side: "left" as const, step: 5, subStep: 2.5 }
  }
}

/** The group names in the tab strips. X / Y / Z are left alone — they are the
 *  same three letters in every language this ships with, and translating an
 *  axis would make the chip disagree with the curve colour beside it. */
function tabLabel(t: Dictionary, label: string): string {
  switch (label) {
    case "Rotation":
      return t.timeline.rotation
    case "Translation":
      return t.timeline.translation
    case "Target":
      return t.timeline.target
    case "Weight":
      return t.timeline.weight
    case "Distance":
      return t.timeline.distance
    case "FOV":
      return t.timeline.fov
    default:
      return label
  }
}

const MORPH_COLOR = "#c084fc"

type TabDef = { key: string; label: string; color: string | null; sep: boolean }

const BONE_TABS: TabDef[] = [
  { key: "allRot", label: "Rotation", color: null, sep: false },
  { key: "rx", label: "X", color: C.rotX, sep: false },
  { key: "ry", label: "Y", color: C.rotY, sep: false },
  { key: "rz", label: "Z", color: C.rotZ, sep: false },
  { key: "_sep1", label: "", color: null, sep: true },
  { key: "allTra", label: "Translation", color: null, sep: false },
  { key: "tx", label: "X", color: C.traX, sep: false },
  { key: "ty", label: "Y", color: C.traY, sep: false },
  { key: "tz", label: "Z", color: C.traZ, sep: false },
]

// Colour-less, like "Rotation" and "Translation": those three are the only tab in
// their set, so a coloured chip would be keying a hue to nothing — there is no
// sibling channel to tell it apart from. The curve itself still draws in
// MORPH_COLOR; this is only the chip.
const MORPH_TABS: TabDef[] = [{ key: "morph", label: "Weight", color: null, sep: false }]

const CAM_TABS: TabDef[] = CAMERA_TABS.map((t) => ({ key: t.key, label: t.label, color: t.color, sep: t.sep }))

/**
 * The tabs for what is currently selected — the whole set is swapped, not
 * greyed out.
 *
 * A morph has no rotation to plot and a bone has no weight; showing either as
 * a disabled button is a row of dead controls that says nothing except "not
 * this one". Swapping the set means every tab on screen is one you can press,
 * and the count itself tells you what kind of thing you are editing.
 */
function tabsForSelection(kind: "bone" | "morph" | "camera"): TabDef[] {
  if (kind === "camera") return CAM_TABS
  if (kind === "morph") return MORPH_TABS
  return BONE_TABS
}

/** The tab to fall back to when the selection changes out from under the
 *  current one. */
export function defaultTabForSelection(kind: "bone" | "morph" | "camera"): string {
  if (kind === "camera") return CAMERA_DEFAULT_TAB
  if (kind === "morph") return "morph"
  return "allRot"
}

/** Scrub playhead 0…frameCount — track/thumb aligned with toolbar (Tailwind tokens). */
function TransportFrameSlider({
  frameCount,
  value,
  onChange,
  thumbRef,
  label,
  markers,
}: {
  frameCount: number
  value: number
  onChange: (f: number) => void
  label: string
  /** Drawn as ticks along the bar; a press near one lands on it. */
  markers: readonly Marker[]
  /** Handed to the playback loop, which writes `left` straight onto the thumb.
   *  React state stops updating during playback by design — the transport is
   *  driven imperatively — so without this the thumb sits still for the whole
   *  clip while the playhead runs. */
  thumbRef?: RefObject<HTMLDivElement | null>
}) {
  const trackRef = useRef<HTMLDivElement>(null)
  const dragging = useRef(false)

  const setFromClientX = useCallback(
    (clientX: number) => {
      const el = trackRef.current
      if (!el || frameCount <= 0) return
      const rect = el.getBoundingClientRect()
      const x = clientX - rect.left
      const t = Math.max(0, Math.min(1, x / Math.max(rect.width, 1)))
      const near = markers.find((m) => Math.abs((m.frame / frameCount) * rect.width - x) < 3)
      onChange(near ? Math.min(frameCount, near.frame) : Math.round(t * frameCount))
    },
    [frameCount, onChange, markers],
  )

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (!dragging.current) return
      setFromClientX(e.clientX)
    }
    const onUp = () => {
      dragging.current = false
    }
    window.addEventListener("pointermove", onMove)
    window.addEventListener("pointerup", onUp)
    window.addEventListener("pointercancel", onUp)
    return () => {
      window.removeEventListener("pointermove", onMove)
      window.removeEventListener("pointerup", onUp)
      window.removeEventListener("pointercancel", onUp)
    }
  }, [setFromClientX])

  const disabled = frameCount <= 0
  const pct = !disabled && frameCount > 0 ? Math.max(0, Math.min(100, (value / frameCount) * 100)) : 0

  return (
    <div className="mx-1 ml-0.5 flex shrink-0 select-none items-center">
      <div
        ref={trackRef}
        role="slider"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={frameCount}
        aria-valuenow={Math.round(value)}
        aria-disabled={disabled}
        tabIndex={disabled ? -1 : 0}
        onKeyDown={(e) => {
          if (disabled) return
          if (e.key === "ArrowLeft" || e.key === "ArrowDown")
            onChange(Math.max(0, Math.round(value) - 1))
          if (e.key === "ArrowRight" || e.key === "ArrowUp")
            onChange(Math.min(frameCount, Math.round(value) + 1))
        }}
        onPointerDown={(e) => {
          if (disabled || e.button !== 0) return
          dragging.current = true
          setFromClientX(e.clientX)
          e.preventDefault()
        }}
        className={cn(
          "relative h-5 w-14 shrink-0 touch-none",
          disabled ? "pointer-events-none opacity-15" : "cursor-grab",
        )}
      >
        <div className="absolute left-0 right-0 top-1/2 h-0.5 -translate-y-1/2 rounded-[1px] bg-border" />
        {!disabled &&
          markers.map((m) =>
            m.frame <= frameCount ? (
              <div
                key={m.frame}
                className="pointer-events-none absolute top-1/2 h-2.5 w-0.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-marker"
                style={{ left: `${(m.frame / frameCount) * 100}%` }}
              />
            ) : null,
          )}
        <div
          ref={thumbRef}
          className="pointer-events-none absolute top-1/2 size-[9px] -translate-x-1/2 -translate-y-1/2 rounded-full border-[1.5px] border-muted-foreground bg-secondary box-border"
          style={{ left: `${pct}%` }}
        />
      </div>
    </div>
  )
}

export type { SelectedKeyframe } from "@/context/studio-context"

/** Round a zoom to something a readout can show, scaled to its magnitude —
 *  hundredths under one, halves above ten. */
function quantizeZoom(v: number, min: number, max: number): number {
  const step = v < 0.2 ? 0.001 : v < 1 ? 0.01 : v < 10 ? 0.1 : 0.5
  return Math.max(min, Math.min(max, Math.round(v / step) * step))
}

function ZoomRuler({
  min,
  max,
  value,
  onChange,
  labels,
}: {
  min: number
  max: number
  value: number
  onChange: (v: number) => void
  labels: { zoom: string; zoomIn: string; zoomOut: string }
}) {
  const trackRef = useRef<HTMLDivElement>(null)
  const dragging = useRef(false)

  // Geometric rather than linear. Time zoom now spans about two thousand to
  // one, and on a linear track every useful low value would be crushed into
  // the first pixel while three quarters of the travel sat above ten pixels
  // per frame. A constant fraction of the width should be a constant RATIO.
  const setFromClientX = useCallback(
    (clientX: number) => {
      const el = trackRef.current
      if (!el) return
      const rect = el.getBoundingClientRect()
      if (max <= min) {
        onChange(min)
        return
      }
      const t = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
      onChange(quantizeZoom(Math.exp(Math.log(min) + t * (Math.log(max) - Math.log(min))), min, max))
    },
    [min, max, onChange],
  )

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (!dragging.current) return
      setFromClientX(e.clientX)
    }
    const onUp = () => {
      dragging.current = false
    }
    window.addEventListener("pointermove", onMove)
    window.addEventListener("pointerup", onUp)
    window.addEventListener("pointercancel", onUp)
    return () => {
      window.removeEventListener("pointermove", onMove)
      window.removeEventListener("pointerup", onUp)
      window.removeEventListener("pointercancel", onUp)
    }
  }, [setFromClientX])

  const pct =
    max > min ? ((Math.log(Math.max(min, value)) - Math.log(min)) / (Math.log(max) - Math.log(min))) * 100 : 50
  // A step is a ratio too, so the buttons move the same visible distance
  // wherever the slider happens to be.
  const nudge = (dir: -1 | 1) => onChange(quantizeZoom(value * Math.pow(1.35, dir), min, max))

  return (
    <div className="flex shrink-0 select-none items-center gap-1 text-muted-foreground">
      <Button
        type="button"
        variant="ghost"
        size="icon-xs"
        aria-label={labels.zoomOut}
        className={cn(
          "size-5 shrink-0 overflow-hidden p-0 text-muted-foreground",
          "hover:bg-transparent dark:hover:bg-transparent active:bg-muted/50",
          "focus-visible:outline-none focus-visible:ring-0",
        )}
        onClick={() => nudge(-1)}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <ZoomOut size={12} strokeWidth={1.75} />
      </Button>
      <div
        ref={trackRef}
        role="slider"
        aria-label={labels.zoom}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft" || e.key === "ArrowDown") nudge(-1)
          if (e.key === "ArrowRight" || e.key === "ArrowUp") nudge(1)
        }}
        onPointerDown={(e) => {
          if (e.button !== 0) return
          dragging.current = true
          setFromClientX(e.clientX)
          e.preventDefault()
        }}
        className="relative h-4 w-14 shrink-0 cursor-grab touch-none"
      >
        <div className="absolute left-0 right-0 top-1/2 h-0.5 -translate-y-1/2 rounded-[1px] bg-border" />
        <div
          className="pointer-events-none absolute top-1/2 size-[9px] -translate-x-1/2 -translate-y-1/2 rounded-full border-[1.5px] border-muted-foreground bg-transparent box-border"
          style={{ left: `${pct}%` }}
        />
      </div>
      <Button
        type="button"
        variant="ghost"
        size="icon-xs"
        aria-label={labels.zoomIn}
        className={cn(
          "size-5 shrink-0 overflow-hidden p-0 text-muted-foreground",
          "hover:bg-transparent dark:hover:bg-transparent active:bg-muted/50",
          "focus-visible:outline-none focus-visible:ring-0",
        )}
        onClick={() => nudge(1)}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <ZoomIn size={12} strokeWidth={1.75} />
      </Button>
    </div>
  )
}

// ─── Canvas ──────────────────────────────────────────────────────────────
// ─── Batch selection ─────────────────────────────────────────────────────
/** One dope column captured for a batch drag: its original frame, the
 *  selection entries standing on it, and refs to every keyframe in it. */
export interface DopeColumn {
  frame: number
  selEntries: SelectedKeyframe[]
  boneRefs: Array<{ bone: string; kf: BoneKeyframe }>
  morphRefs: Array<{ morph: string; kf: MorphKeyframe }>
  cameraRefs: CameraKeyframe[]
}

/** One selected curve key captured for a batch drag. Frame and value are the
 *  ORIGINALS; every move applies its total delta from these, so repeated calls
 *  during one drag stay idempotent. The setters close over the keyframe and
 *  its channel accessor, so the parent needs no channel tables. */
export interface CurveDragItem {
  selEntry: SelectedKeyframe
  kind: "bone" | "morph" | "camera"
  /** Bone or morph name — what the parent re-sorts after a frame move. */
  name?: string
  origFrame: number
  origValue: number
  setFrame: (f: number) => void
  setValue: (v: number) => void
}

/** The RECTANGLE the user actually dragged to make the current selection —
 *  not a fit recomputed from whatever survives in it, which drifts (or
 *  shrinks to a single point) the moment an edit removes one of the keys it
 *  bounded. Set only by a marquee finishing non-empty; cleared by anything
 *  that changes the selection any other way (a click, a shift-click add,
 *  deselecting) so it can never show a box for a selection nobody dragged
 *  one around. Dope and curve selections are mutually exclusive (see
 *  onSelectKeyframe/onMarqueeSelect/onMarqueeSelectCurve — extending across
 *  a dope/curve switch drops the other kind rather than mixing them), so
 *  there is only ever ONE of these live at a time. Frame/value space, not
 *  canvas px, so it stays correct through pan, scroll and zoom without
 *  re-deriving it. */
type StickyBox =
  | { kind: "dope"; minF: number; maxF: number }
  | { kind: "curve"; minF: number; maxF: number; minV: number; maxV: number }

interface TimelineCanvasProps {
  /** The handful of words the canvas paints. Passed rather than hooked so the
   *  draw path reads one stable object instead of a context on every repaint. */
  labels: Dictionary["timeline"]
  clip: AnimationClip
  pxPerFrame: number
  yZoom: number
  scrollX: number
  currentFrame: number
  selectedBone: string | null
  selectedMorph: string | null
  /** The camera shot. Drawn instead of bone/morph curves while a camera tab is
   *  active; empty means no shot loaded. */
  cameraTrack: readonly CameraKeyframe[]
  /** Timeline span — max of the clip's own length and the camera track's, so a
   *  camera-only load still gets a full ruler. See Timeline's `fc`. */
  frameCount: number
  /**
   * Arrangement frame minus clip-local frame, for the placement being edited.
   *
   * The ruler, the playhead and the transport all speak ARRANGEMENT frames —
   * the viewport is playing the whole composite, not this clip alone — while
   * keyframes are stored in the clip's own. So there are two origins below:
   * `ox` for the axis, `oxKeys` for anything that belongs to the clip. Zero
   * for a placement at the start, which is every one-VMD session.
   */
  offset: number
  /** RMS columns of the imported track, 0..1, or null with none loaded. */
  audioPeaks: readonly number[] | null
  /** Track length in seconds — the waveform is drawn to real time, not to the
   *  clip's length, so a song longer than the dance still reads correctly. */
  audioDuration: number
  visibleBones: string[]
  selectedKeyframes: SelectedKeyframe[]
  tab: string
  onSetCurrentFrame: (f: number) => void
  onSelectKeyframe: (kf: SelectedKeyframe, multi: boolean) => void
  /** Clicking anything that is NOT a keyframe. See the ruler branch of
   *  `onMouseDown` for why this is its own callback. */
  onClearSelection: () => void
  onMoveDopeKeyframe: (
    boneRefs: Array<{ bone: string; kf: BoneKeyframe }>,
    morphRefs: Array<{ morph: string; kf: MorphKeyframe }>,
    cameraRefs: CameraKeyframe[],
    toFrame: number,
  ) => void
  /** Batch time-shift: every selected dope column, moved by the same delta.
   *  `frame` on each column is its ORIGINAL frame — the delta is always applied
   *  from there, so repeated calls during one drag stay idempotent. */
  onMoveDopeColumns: (columns: DopeColumn[], df: number, grabFrame: number) => void
  /** Marquee result: the dope frames inside the box. Replaces the selection,
   *  or merges into it when additive (shift held). */
  onMarqueeSelect: (frames: number[], additive: boolean) => void
  /** Curve-area marquee result: the handles inside the box. */
  onMarqueeSelectCurve: (entries: SelectedKeyframe[], additive: boolean) => void
  /** Batch curve drag: every selected handle, moved by the same time and value
   *  deltas from its captured originals. */
  onMoveCurveSelection: (items: CurveDragItem[], df: number, dv: number, grabFrame: number) => void
  onMoveCurveKeyframe: (bone: string, kfRef: BoneKeyframe, channel: string, toFrame: number, dv: number) => void
  onMoveMorphKeyframe: (morph: string, kfRef: MorphKeyframe, toFrame: number, dw: number) => void
  onMoveCameraKeyframe: (kfRef: CameraKeyframe, channelKey: string, toFrame: number, dv: number) => void
  /** Fired on mouseup/mouseleave at the end of a keyframe drag. Parent uses
   *  this to commit the clip once (for undo/redo + engine upload) instead of
   *  per-mousemove. */
  onEndKeyframeDrag: () => void
  /** The four ops the canvas's own keyboard shortcuts reach for — Delete,
   *  Cmd/Ctrl+C/X/V. Live in <Studio> beside the clipboard they share with
   *  the Operations panel buttons, not in a hook here. */
  onDeleteSelectedKeyframes: () => void
  onCopySelectedKeyframes: () => void
  onCutSelectedKeyframes: () => void
  onPasteAtPlayhead: () => void
  /** Imperative repaint hook — bumps the static-cache drag version and redraws
   *  the canvas without a React state update. Populated by TimelineCanvas. */
  dragRedrawRef?: RefObject<(() => void) | null>
  /** Imperative draw handle: playback rAF loop writes the latest frame directly
   *  via `ref.current(frame)`, bypassing React reconciliation for 60Hz playhead
   *  updates. Populated by TimelineCanvas on mount. */
  playheadDrawRef?: RefObject<((frame: number) => void) | null>
  /** The arrangement's markers, sorted by frame. */
  markers: readonly Marker[]
  /** A press on a marker's flag or its name: the playhead goes there and its
   *  editor opens. */
  onPickMarker: (frame: number) => void
}

function TimelineCanvas({
  labels,
  offset,
  clip,
  pxPerFrame,
  yZoom,
  scrollX,
  currentFrame,
  selectedBone,
  selectedMorph,
  cameraTrack,
  frameCount,
  audioPeaks,
  audioDuration,
  visibleBones,
  selectedKeyframes,
  tab,
  onSetCurrentFrame,
  onSelectKeyframe: onSelectKeyframeProp,
  onClearSelection: onClearSelectionProp,
  onMoveDopeKeyframe,
  onMoveDopeColumns,
  onMarqueeSelect,
  onMarqueeSelectCurve,
  onMoveCurveSelection,
  onMoveCurveKeyframe,
  onMoveMorphKeyframe,
  onMoveCameraKeyframe,
  onEndKeyframeDrag,
  onDeleteSelectedKeyframes,
  onCopySelectedKeyframes,
  onCutSelectedKeyframes,
  onPasteAtPlayhead,
  playheadDrawRef,
  dragRedrawRef,
  markers,
  onPickMarker,
}: TimelineCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  /** Where each named marker's tag was last drawn, so a press on it picks it. */
  const markerTagsRef = useRef<Array<{ frame: number; x0: number; x1: number; y0: number; y1: number }>>([])
  const stickyBoxRef = useRef<StickyBox | null>(null)
  // Any OTHER way the selection changes invalidates the box — a single click,
  // a shift-click add, deselecting. Only a marquee finishing sets a new one.
  const onSelectKeyframe = useCallback(
    (kf: SelectedKeyframe, multi: boolean) => {
      stickyBoxRef.current = null
      onSelectKeyframeProp(kf, multi)
    },
    [onSelectKeyframeProp],
  )
  const onClearSelection = useCallback(() => {
    stickyBoxRef.current = null
    onClearSelectionProp()
  }, [onClearSelectionProp])
  /** Latest frame for the draw closure to read — keeps `currentFrame` out of
   *  the `draw` useCallback deps so playback ticks don't re-run layout effects. */
  const frameRef = useRef(currentFrame)
  frameRef.current = currentFrame
  const sizeRef = useRef({ w: 0, h: 0, dpr: 0 })
  /** Offscreen cache: ruler + grid + curves + dopesheet. Repainted only when
   *  non-currentFrame deps change, so playback ticks just blit + draw the playhead. */
  const staticCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const staticCacheRef = useRef<{
    w: number
    h: number
    clip: AnimationClip | null
    pxPerFrame: number
    yZoom: number
    scrollX: number
    selectedBone: string | null
    selectedMorph: string | null
    cameraTrack: readonly CameraKeyframe[] | null
    frameCount: number
    audioPeaks: readonly number[] | null
    visibleBones: readonly string[] | null
    selectedKeyframes: readonly SelectedKeyframe[] | null
    labels: Dictionary["timeline"] | null
    offset: number
    tab: string
    dragVersion: number
  }>({
    w: 0,
    h: 0,
    clip: null,
    pxPerFrame: 0,
    yZoom: 0,
    scrollX: 0,
    selectedBone: null,
    selectedMorph: null,
    cameraTrack: null,
    frameCount: 0,
    audioPeaks: null,
    visibleBones: null,
    selectedKeyframes: null,
    labels: null,
    offset: 0,
    tab: "",
    dragVersion: 0,
  })
  /** Bumped by parent via `dragRedrawRef` while a keyframe drag is in progress.
   *  Participates in static-cache invalidation so in-place mutations repaint
   *  without needing a new clip reference (which would cascade a commit +
   *  engine clip reupload per mousemove). */
  const dragVersionRef = useRef(0)
  const drag = useRef<{
    type: string
    columns?: DopeColumn[]
    curveItems?: CurveDragItem[]
    grabFrame?: number
    grabEntry?: SelectedKeyframe
    /** Set when a "*-multi" drag started on empty space inside the selection's
     *  box rather than on an actual member — a no-op click there must leave
     *  the selection alone, not collapse it onto a frame with no keyframe. */
    viaBoxGrab?: boolean
    /** Snapshot of the sticky box at drag start, so a "*-multi" move (however
     *  it was grabbed) can shift it by the same delta as the keyframes. */
    origStickyBox?: StickyBox
    lastDf?: number
    lastDv?: number
    additive?: boolean
    marqueeStart?: number
    marqueeStartMx?: number
    marqueeStartMy?: number
    lastSig?: string
    lastCurveBox?: Extract<StickyBox, { kind: "curve" }>
    lastCurveCount?: number
    bone?: string
    channel?: string
    startX?: number
    startY?: number
    boneKfRef?: BoneKeyframe
    morphKfRef?: MorphKeyframe
    dopeBoneRefs?: Array<{ bone: string; kf: BoneKeyframe }>
    dopeMorphRefs?: Array<{ morph: string; kf: MorphKeyframe }>
    cameraKfRef?: CameraKeyframe
    dopeCameraRefs?: CameraKeyframe[]
    dopeFrame?: number
  } | null>(null)

  /** Live marquee while a box-select drag runs: a full-height frame band over
   *  the dope strip, or a free rectangle (canvas px) over the curve area. */
  const marqueeRef = useRef<{ kind: "band"; a: number; b: number } | { kind: "rect"; x0: number; y0: number; x1: number; y1: number } | null>(null)
  /** The component's own draw, reachable from handlers declared before it. */
  const drawRef2 = useRef<(() => void) | null>(null)

  const getDopeFrames = useCallback(() => {
    const frames = new Map<number, number>()
    if (isCameraTab(tab)) {
      // One diamond per camera keyframe. Every channel keys together in a
      // camera VMD — a keyframe carries the whole pose — so the dopesheet is
      // the shot's cut list regardless of which channel tab is showing.
      for (const kf of cameraTrack) frames.set(kf.frame, 1)
    } else if (tab === "morph" && selectedMorph) {
      const track = clip.morphTracks.get(selectedMorph)
      if (track) for (const kf of track) frames.set(kf.frame, 1)
    } else if (selectedBone) {
      const track = clip.boneTracks.get(selectedBone)
      if (track) for (const kf of track) frames.set(kf.frame, 1)
    } else {
      for (const name of visibleBones) {
        const track = clip.boneTracks.get(name)
        if (track) for (const kf of track) frames.set(kf.frame, (frames.get(kf.frame) || 0) + 1)
      }
    }
    return frames
  }, [clip, visibleBones, selectedBone, selectedMorph, cameraTrack, tab])

  const draw = useCallback(() => {
    const el = canvasRef.current
    if (!el) return
    const mainCtx = el.getContext("2d")
    if (!mainCtx) return
    const dpr = Math.min(4, Math.max(1, (window.devicePixelRatio || 1) * 1.5))
    const w = el.clientWidth,
      h = el.clientHeight
    const backingW = Math.max(1, Math.floor(w * dpr))
    const backingH = Math.max(1, Math.floor(h * dpr))
    const size = sizeRef.current
    let mainResized = false
    if (size.w !== backingW || size.h !== backingH || size.dpr !== dpr) {
      el.width = backingW
      el.height = backingH
      sizeRef.current = { w: backingW, h: backingH, dpr }
      mainResized = true
    }

    // ── Static cache: paint heavy layer to offscreen only when non-currentFrame deps change ──
    let off = staticCanvasRef.current
    if (!off) {
      off = document.createElement("canvas")
      staticCanvasRef.current = off
    }
    const cache = staticCacheRef.current
    const needRepaintStatic =
      mainResized ||
      cache.w !== backingW ||
      cache.h !== backingH ||
      cache.clip !== clip ||
      cache.pxPerFrame !== pxPerFrame ||
      cache.yZoom !== yZoom ||
      cache.scrollX !== scrollX ||
      cache.selectedBone !== selectedBone ||
      cache.selectedMorph !== selectedMorph ||
      cache.cameraTrack !== cameraTrack ||
      cache.frameCount !== frameCount ||
      cache.audioPeaks !== audioPeaks ||
      cache.visibleBones !== visibleBones ||
      cache.selectedKeyframes !== selectedKeyframes ||
      cache.labels !== labels ||
      cache.offset !== offset ||
      cache.tab !== tab ||
      cache.dragVersion !== dragVersionRef.current

    const ox = LABEL_W - scrollX
    // Where clip-local frame 0 sits on the axis.
    const oxKeys = ox + offset * pxPerFrame
    const audioH = audioPeaks ? AUDIO_H : 0
    const audioY = h - audioH
    const dopeY = audioY - DOPE_H
    const curveTop = RULER_H
    const curveBot = dopeY - 1
    const curveH = curveBot - curveTop

    const channels = getChannelsForTab(tab)
    const ax = getAxisConfig(tab)
    // Y-zoom: shrink the visible value range around the axis center.
    const axCenter = (ax.min + ax.max) / 2
    const axHalf = (ax.max - ax.min) / 2 / Math.max(0.0001, yZoom)
    const vMin = axCenter - axHalf
    const vMax = axCenter + axHalf
    const toY = (v: number) => curveTop + (1 - (v - vMin) / (vMax - vMin)) * curveH
    /** Clip-local frame → pixels. Every keyframe, curve and dope diamond. */
    const toX = (f: number) => oxKeys + f * pxPerFrame
    /** Arrangement frame → pixels. The ruler, the grid and the playhead. */
    const toAxisX = (f: number) => ox + f * pxPerFrame

    if (needRepaintStatic) {
    if (off.width !== backingW || off.height !== backingH) {
      off.width = backingW
      off.height = backingH
    }
    const ctx = off.getContext("2d")
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)

    // ── Backgrounds ──
    ctx.fillStyle = "rgba(0,0,0,0)"
    ctx.fillRect(0, 0, w, dopeY)
    ctx.fillStyle = C.dopeBg
    ctx.fillRect(0, dopeY, w, DOPE_H)
    ctx.strokeStyle = C.dopeBorder
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(0, dopeY + 0.5)
    ctx.lineTo(w, dopeY + 0.5)
    ctx.stroke()

    // ── Ruler ──
    ctx.fillStyle = C.ruler
    ctx.fillRect(0, 0, w, RULER_H)
    ctx.strokeStyle = C.border
    ctx.beginPath()
    ctx.moveTo(0, RULER_H - 0.5)
    ctx.lineTo(w, RULER_H - 0.5)
    ctx.stroke()

    const fStep = pxPerFrame >= 12 ? 1 : pxPerFrame >= 6 ? 5 : 10
    const fMajor = fStep * 10
    const rulerFontPx = 10
    ctx.font = `${rulerFontPx}px ${FONT()}`
    ctx.textAlign = "center"
    ctx.textBaseline = "bottom"
    const rulerTickTop = (maj: boolean) => (maj ? 2 : RULER_H - 4)
    const minRulerLabelGapPx = 36
    let lastRulerLabelX = -1e9
    for (let f = 0; f <= frameCount; f += fStep) {
      const x = ox + f * pxPerFrame
      if (x < LABEL_W - 10 || x > w + 10) continue
      const isM = f % fMajor === 0
      ctx.strokeStyle = isM ? C.rulerMajor : C.rulerTick
      ctx.beginPath()
      ctx.moveTo(Math.round(x) + 0.5, rulerTickTop(isM))
      ctx.lineTo(Math.round(x) + 0.5, RULER_H)
      ctx.stroke()
      if (isM && x - lastRulerLabelX >= minRulerLabelGapPx) {
        ctx.fillStyle = C.rulerText
        ctx.fillText(String(f), x, RULER_H - 2)
        lastRulerLabelX = x
      }
    }

    // ── Value plot: fixed left strip (doesn’t scroll with ox) + Y ticks/labels ──
    ctx.fillStyle = C.ruler
    ctx.fillRect(0, curveTop, LABEL_W, curveBot - curveTop)

    ctx.font = `11px ${FONT()}`
    const isRotAxis = channels[0]?.group === "rot"
    // Snap tick iteration to multiples of subStep within the current view range,
    // further clamped to tickMin/tickMax — morph's plotted range pads past
    // [0, 1] for click-target room, but there's nothing to tick past the data.
    const tickLo = Math.max(vMin, ax.tickMin)
    const tickHi = Math.min(vMax, ax.tickMax)
    const firstTick = Math.ceil(tickLo / ax.subStep) * ax.subStep
    const lastTick = Math.floor(tickHi / ax.subStep) * ax.subStep
    const vSteps = Math.max(0, Math.round((lastTick - firstTick) / ax.subStep))
    for (let i = 0; i <= vSteps; i++) {
      const v = firstTick + i * ax.subStep
      if (v < vMin - 0.0001 || v > vMax + 0.0001) continue
      const y = toY(v)
      const isZero = Math.abs(v) < 0.001
      const isMajor = Math.abs(v % ax.step) < 0.001
      const stroke = isZero ? C.axisZero : isMajor ? C.axis : C.grid
      ctx.strokeStyle = stroke
      ctx.lineWidth = isZero ? 1 : 0.5
      // Tick into the fixed left gutter (value axis) so scale stays visible when scrolled
      ctx.beginPath()
      ctx.moveTo(LABEL_W - (isMajor || isZero ? 5 : 3), y)
      ctx.lineTo(LABEL_W, y)
      ctx.stroke()
      ctx.beginPath()
      ctx.moveTo(LABEL_W, y)
      ctx.lineTo(w, y)
      ctx.stroke()

      if (isMajor || isZero) {
        ctx.fillStyle = C.rulerText
        ctx.textAlign = "right"
        ctx.textBaseline = "middle"
        const label = isRotAxis
          ? `${Math.round(v)}°`
          : Math.abs(v) < 0.001
            ? "0"
            : Math.abs(v - Math.round(v)) < 0.05
              ? String(Math.round(v))
              : v.toFixed(1)
        ctx.fillText(label, LABEL_W - 6, y)
      }
    }

    // Full-height Y-axis at plot left (screen-fixed at LABEL_W when scrollX moves content)
    ctx.strokeStyle = C.axis
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(LABEL_W + 0.5, curveTop)
    ctx.lineTo(LABEL_W + 0.5, curveBot)
    ctx.stroke()

    ctx.textAlign = "left"
    ctx.textBaseline = "alphabetic"

    // Vertical frame grid (skip x = LABEL_W — Y-axis above)
    ctx.lineWidth = 0.5
    for (let f = 0; f <= frameCount; f += fStep) {
      const x = toAxisX(f)
      if (x <= LABEL_W || x > w) continue
      ctx.strokeStyle = f % fMajor === 0 ? C.axis : C.grid
      ctx.beginPath()
      ctx.moveTo(x, curveTop)
      ctx.lineTo(x, curveBot)
      ctx.stroke()
    }

    // ── Curves ── (clip to plot area so zoomed-out-of-view values don't bleed)
    ctx.save()
    ctx.beginPath()
    ctx.rect(LABEL_W, curveTop, w - LABEL_W, curveBot - curveTop)
    ctx.clip()
    const isCamTab = isCameraTab(tab)
    const isMorphTab = tab === "morph"
    if (isCamTab) {
      // ── Camera curves ──
      // One line per channel under this tab: a single curve for target/
      // distance/fov, three for "Rotation" (MMD eases all three euler
      // components on one bezier, so they are shown, and keyed, together).
      const camChannels = cameraChannelsForTab(tab)
      if (cameraTrack.length > 0) {
        for (const ch of camChannels) {
          ctx.strokeStyle = ch.color
          ctx.lineWidth = camChannels.length === 1 ? 2 : 1.5
          ctx.beginPath()
          for (let i = 0; i < cameraTrack.length; i++) {
            const kf = cameraTrack[i]
            const val = ch.get(kf)
            const x = toX(kf.frame)
            if (i === 0) {
              ctx.moveTo(x, toY(val))
              continue
            }
            // Sample the segment's bezier rather than joining the dots. A
            // straight line here is what made the interpolation editor look
            // broken: the curve on screen ignored the bytes it was writing.
            // The incoming curve lives on the segment's END keyframe, which is
            // the convention camera-animation.ts samples with.
            const prev = cameraTrack[i - 1]
            const prevVal = ch.get(prev)
            const prevX = toX(prev.frame)
            const cp = cameraIpPair(kf.interpolation, ch.ip)
            const segs = Math.max(12, Math.ceil((x - prevX) / 3))
            for (let sIdx = 1; sIdx <= segs; sIdx++) {
              const t = sIdx / segs
              const interp = bezierY(cp[0], cp[1], t)
              ctx.lineTo(prevX + (x - prevX) * t, toY(prevVal + (val - prevVal) * interp))
            }
          }
          ctx.stroke()

          for (const kf of cameraTrack) {
            const x = toX(kf.frame)
            if (x < LABEL_W - 8 || x > w + 8) continue
            const isSel = selectedKeyframes.some(
              (sk) => sk.channel === ch.key && sk.frame === kf.frame,
            )
            ctx.beginPath()
            ctx.arc(x, toY(ch.get(kf)), isSel ? DOT_R + 1 : DOT_R, 0, Math.PI * 2)
            ctx.fillStyle = ch.color
            ctx.fill()
            if (isSel) {
              // Selection is a RING, not a recolour — the channel keeps its
              // identity, and a thin white border at the keyframes' own scale
              // stays in the strip's quiet register.
              ctx.strokeStyle = "rgba(255,255,255,0.75)"
              ctx.lineWidth = 1.25
              ctx.stroke()
            }
          }
        }
      } else {
        ctx.fillStyle = C.label
        ctx.font = `14px ${FONT()}`
        ctx.textAlign = "center"
        ctx.textBaseline = "middle"
        ctx.fillText(labels.noKeyframes(labels.camera), (w + LABEL_W) / 2, (curveTop + curveBot) / 2)
      }
    } else if (isMorphTab) {
      // ── Morph weight curve ──
      if (selectedMorph) {
        const morphKfs = clip.morphTracks.get(selectedMorph)
        if (morphKfs && morphKfs.length > 0) {
          // Draw linear curve
          ctx.strokeStyle = MORPH_COLOR
          ctx.lineWidth = 2
          ctx.beginPath()
          for (let i = 0; i < morphKfs.length; i++) {
            const kf = morphKfs[i]
            const x = toX(kf.frame), y = toY(kf.weight)
            if (i === 0) ctx.moveTo(x, y)
            else ctx.lineTo(x, y)
          }
          ctx.stroke()

          // Dots
          for (const kf of morphKfs) {
            const x = toX(kf.frame)
            if (x < LABEL_W - 8 || x > w + 8) continue
            const isSel = selectedKeyframes.some(
              (s) => s.morph === selectedMorph && s.frame === kf.frame,
            )
            ctx.beginPath()
            ctx.arc(x, toY(kf.weight), isSel ? DOT_R + 1 : DOT_R, 0, Math.PI * 2)
            ctx.fillStyle = MORPH_COLOR
            ctx.fill()
            if (isSel) {
              ctx.strokeStyle = "rgba(255,255,255,0.75)"
              ctx.lineWidth = 1.25
              ctx.stroke()
            }
          }

          // (value readout is drawn in the per-tick overlay below)
        } else {
          ctx.fillStyle = C.label
          ctx.font = `14px ${FONT()}`
          ctx.textAlign = "center"
          ctx.textBaseline = "middle"
          ctx.fillText(labels.noKeyframes(selectedMorph), (w + LABEL_W) / 2, (curveTop + curveBot) / 2)
        }
      } else {
        ctx.fillStyle = C.label
        ctx.font = `14px ${FONT()}`
        ctx.textAlign = "center"
        ctx.textBaseline = "middle"
        ctx.fillText(labels.selectMorph, (w + LABEL_W) / 2, (curveTop + curveBot) / 2)
      }
    } else if (selectedBone) {
      const keyframes = clip.boneTracks.get(selectedBone)
      if (keyframes && keyframes.length > 0) {
        const isSingle = channels.length === 1

        /**
         * Rotation, sampled the way playback evaluates it.
         *
         * Between two keyframes a bone SLERPS: the eased t drives a
         * quaternion interpolation, and the euler the panels show is a
         * decomposition of the result. Easing the three euler numbers
         * independently — which is what this used to draw — is a different
         * curve, and across a ±180 wrap it is the OPPOSITE one: the line falls
         * the long way through zero while the bone turns the short way. A turn
         * built against that graph fights the model, which is exactly what
         * makes going past 180° feel impossible.
         *
         * Sampled once for all three axes, because rx/ry/rz are three
         * components of the same sampled quaternion and the slerp is the
         * expensive part. Built lazily, so a translation-only tab pays nothing.
         */
        let rotSamples: { x: number; e: [number, number, number] }[] | null = null
        const buildRotSamples = () => {
          const out: { x: number; e: [number, number, number] }[] = []
          for (let i = 1; i < keyframes.length; i++) {
            const prev = keyframes[i - 1]
            const kf = keyframes[i]
            const prevX = toX(prev.frame)
            const x = toX(kf.frame)
            // Culled at both ends only, so this never opens a hole in the
            // middle of the path: what it drops is a prefix and a suffix.
            if (x < LABEL_W - 8 || prevX > w + 8) continue
            if (out.length === 0) {
              const e0 = quatToEuler(prev.rotation)
              out.push({ x: prevX, e: [e0.x, e0.y, e0.z] })
            }
            const cp = kf.interpolation.rotation
            // One sample per ~3px — finer than that is below what the canvas
            // can show, and every sample is a slerp plus a decomposition.
            const segs = Math.max(2, Math.min(96, Math.ceil((x - prevX) / 3)))
            for (let sIdx = 1; sIdx <= segs; sIdx++) {
              const u = sIdx / segs
              const e = quatToEuler(Quat.slerp(prev.rotation, kf.rotation, bezierY(cp[0], cp[1], u)))
              out.push({ x: prevX + (x - prevX) * u, e: [e.x, e.y, e.z] })
            }
          }
          return out
        }

        for (const ch of channels) {
          ctx.strokeStyle = ch.color
          ctx.lineWidth = isSingle ? 2 : 1.2
          ctx.beginPath()
          if (ch.group === "rot") {
            if (!rotSamples) rotSamples = buildRotSamples()
            const axis = ch.key === "rx" ? 0 : ch.key === "ry" ? 1 : 2
            let prevV: number | null = null
            let prevX = 0
            for (const smp of rotSamples) {
              const v = smp.e[axis]
              if (prevV === null) {
                ctx.moveTo(smp.x, toY(v))
                prevV = v
                prevX = smp.x
                continue
              }
              // A component crossing ±180 is the same rotation seen from the
              // other side of the wrap, not a leap across the whole plot.
              //
              // Drawn the way any wrapped angle should be: the line runs OFF
              // one edge and re-enters at the other, crossing at the x where
              // it actually passes ±180. Simply breaking the stroke here was
              // worse than the cliff it avoided — a break is a `moveTo`, and a
              // `moveTo` nothing follows draws no pixels at all, so a keyframe
              // whose sample happened to be the one suppressed lost the line
              // to its own dot and sat orphaned in empty space.
              let d = v - prevV
              if (d > 180) d -= 360
              else if (d < -180) d += 360
              if (Math.abs(v - prevV) > 180 && d !== 0) {
                const exit = d > 0 ? 180 : -180
                const xc = prevX + (smp.x - prevX) * ((exit - prevV) / d)
                ctx.lineTo(xc, toY(exit))
                // moveTo opens a new subpath inside the same path object, so
                // this still costs one stroke for the whole channel.
                ctx.moveTo(xc, toY(-exit))
              }
              ctx.lineTo(smp.x, toY(v))
              prevV = v
              prevX = smp.x
            }
          } else {
            // Translation is three independent per-axis curves, so easing
            // between the keyframe values IS what playback does.
            const interpKey =
              ch.key === "tx" ? "translationX" : ch.key === "ty" ? "translationY" : "translationZ"
            let started = false
            for (let i = 0; i < keyframes.length; i++) {
              const kf = keyframes[i]
              const val = ch.get(kf)
              const x = toX(kf.frame)
              if (!started) {
                ctx.moveTo(x, toY(val))
                started = true
                continue
              }
              const prev = keyframes[i - 1]
              const prevVal = ch.get(prev)
              const prevX = toX(prev.frame)
              const cp = kf.interpolation[interpKey] as [{ x: number; y: number }, { x: number; y: number }]
              const segs = Math.max(12, Math.ceil((x - prevX) / 3))
              for (let s = 1; s <= segs; s++) {
                const t = s / segs
                const interp = bezierY(cp[0], cp[1], t)
                ctx.lineTo(prevX + (x - prevX) * t, toY(prevVal + (val - prevVal) * interp))
              }
            }
          }
          ctx.stroke()

          // Dots
          for (const kf of keyframes) {
            const val = ch.get(kf)
            const x = toX(kf.frame)
            if (x < LABEL_W - 8 || x > w + 8) continue
            const isSel = selectedKeyframes.some(
              (s) => s.bone === selectedBone && s.frame === kf.frame && s.channel === ch.key,
            )
            ctx.beginPath()
            ctx.arc(x, toY(val), isSel ? DOT_R + 1 : DOT_R, 0, Math.PI * 2)
            ctx.fillStyle = ch.color
            ctx.fill()
            if (isSel) {
              ctx.strokeStyle = "rgba(255,255,255,0.75)"
              ctx.lineWidth = 1.25
              ctx.stroke()
            }
          }
        }

        // (value readout is drawn in the per-tick overlay below)
      } else {
        ctx.fillStyle = C.label
        ctx.font = `14px ${FONT()}`
        ctx.textAlign = "center"
        ctx.textBaseline = "middle"
        ctx.fillText(labels.noKeyframes(boneDisplayLabel(selectedBone)), (w + LABEL_W) / 2, (curveTop + curveBot) / 2)
      }
    } else {
      ctx.fillStyle = C.label
      ctx.font = `14px ${FONT()}`
      ctx.textAlign = "center"
      ctx.textBaseline = "middle"
      ctx.fillText(labels.selectBone, (w + LABEL_W) / 2, (curveTop + curveBot) / 2)
    }

    // Persistent selection box — the RECTANGLE the user actually dragged to
    // make this selection, not a recomputed fit around the surviving points.
    // A grab anywhere inside it moves the whole batch.
    if (stickyBoxRef.current?.kind === "curve") {
      const sb = stickyBoxRef.current
      const bx0 = toX(sb.minF)
      const bx1 = toX(sb.maxF)
      const by0 = toY(sb.maxV)
      const by1 = toY(sb.minV)
      ctx.strokeStyle = "rgba(90,160,240,0.4)"
      ctx.lineWidth = 1
      ctx.strokeRect(bx0 + 0.5, by0 + 0.5, bx1 - bx0 - 1, by1 - by0 - 1)
    }
    ctx.restore()

    // ── Dopesheet ──
    const frames = getDopeFrames()
    const maxCount = Math.max(1, ...frames.values())
    const dopeMid = dopeY + DOPE_H * 0.4

    // Dope grid
    ctx.lineWidth = 0.3
    for (let f = 0; f <= frameCount; f += fStep) {
      const x = toAxisX(f)
      if (x < LABEL_W || x > w) continue
      ctx.strokeStyle = C.grid
      ctx.beginPath()
      ctx.moveTo(x, dopeY + 1)
      ctx.lineTo(x, h)
      ctx.stroke()
    }

    ctx.font = `11px ${FONT()}`
    ctx.textAlign = "center"
    const sortedDope = Array.from(frames.entries()).sort((a, b) => a[0] - b[0])
    for (const [frame, count] of sortedDope) {
      const x = toX(frame)
      if (x < LABEL_W - DIAMOND || x > w + DIAMOND) continue
      const isSel = selectedKeyframes.some((s) => s.frame === frame && s.type === "dope")
      const intensity = selectedBone ? 0.85 : 0.4 + 0.6 * (count / maxCount)

      ctx.save()
      ctx.translate(x, dopeMid)
      ctx.rotate(Math.PI / 4)
      // Selection grows the diamond a single pixel and draws a thin white
      // border on the SAME square just filled — an expanded outer ring here
      // reads visibly chunkier than the curve dots' matching stroke, which
      // straddles the circle it just filled rather than growing past it.
      const sz = isSel ? DIAMOND + 1 : DIAMOND + (count > 1 && !selectedBone ? 1.5 : 0)
      ctx.fillStyle = isSel ? C.diamondSel : `rgba(170,170,195,${intensity})`
      ctx.fillRect(-sz / 2, -sz / 2, sz, sz)
      if (isSel) {
        ctx.strokeStyle = "rgba(255,255,255,0.75)"
        ctx.lineWidth = 1
        ctx.strokeRect(-sz / 2, -sz / 2, sz, sz)
      }
      ctx.restore()
    }
    if (stickyBoxRef.current?.kind === "dope") {
      const bx0 = toX(stickyBoxRef.current.minF)
      const bx1 = toX(stickyBoxRef.current.maxF)
      // Bounded to the dope row's own height — spanning to h would reach
      // through the music lane below it.
      ctx.strokeStyle = "rgba(90,160,240,0.4)"
      ctx.lineWidth = 1
      ctx.strokeRect(bx0 + 0.5, dopeY + 1.5, bx1 - bx0 - 1, audioY - dopeY - 2)
    }

    // ── Music lane ──
    // A reference, not a track you edit: where the beats are is most of what
    // syncing a dance to a song needs, and it is the one thing a frame number
    // cannot tell you. Drawn to REAL TIME (its own duration at 30fps), not to
    // the clip's length, so a song longer than the dance still reads correctly
    // and its end lands where it actually falls.
    if (audioPeaks && audioPeaks.length > 0) {
      ctx.fillStyle = C.dopeBg
      ctx.fillRect(0, audioY, w, audioH)
      ctx.strokeStyle = C.dopeBorder
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(0, audioY + 0.5)
      ctx.lineTo(w, audioY + 0.5)
      ctx.stroke()

      const mid = audioY + audioH / 2
      const half = (audioH - 6) / 2
      const audioEndFrame = audioDuration * 30
      ctx.fillStyle = C.audioWave
      // One bar per pixel column across the visible span, each reading the
      // precomputed RMS array — sampling a fixed array beats re-walking the
      // decoded buffer on every zoom step.
      for (let px = LABEL_W; px < w; px++) {
        const frame = (px - ox) / pxPerFrame
        if (frame < 0 || frame > audioEndFrame) continue
        const t = audioEndFrame > 0 ? frame / audioEndFrame : 0
        const idx = Math.min(audioPeaks.length - 1, Math.max(0, Math.round(t * (audioPeaks.length - 1))))
        const a = audioPeaks[idx] * half
        if (a <= 0) continue
        ctx.fillRect(px, mid - a, 1, a * 2)
      }

      // Its own label cell, like the dopesheet's.
      ctx.fillStyle = C.dopeBg
      ctx.fillRect(0, audioY, LABEL_W, audioH)
      ctx.strokeStyle = C.border
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(LABEL_W - 0.5, audioY)
      ctx.lineTo(LABEL_W - 0.5, audioY + audioH)
      ctx.stroke()
      // Same treatment as the dopesheet's "Keys" below it — they are two lane
      // names in one gutter, and anything that differs between them reads as a
      // difference in kind rather than in styling.
      ctx.fillStyle = C.dopeLabel
      ctx.font = `11px ${FONT()}`
      ctx.textAlign = "right"
      ctx.textBaseline = "middle"
      ctx.fillText(labels.music, LABEL_W - 6, mid + 1)
    }

    // Dopesheet label
    ctx.fillStyle = C.dopeBg
    ctx.fillRect(0, dopeY, LABEL_W, DOPE_H)
    ctx.strokeStyle = C.border
    ctx.beginPath()
    ctx.moveTo(LABEL_W - 0.5, dopeY)
    ctx.lineTo(LABEL_W - 0.5, h)
    ctx.stroke()
    ctx.fillStyle = C.dopeLabel
    ctx.font = `11px ${FONT()}`
    ctx.textAlign = "right"
    ctx.textBaseline = "middle"
    ctx.fillText(labels.keys, LABEL_W - 6, dopeMid + 2)

      cache.w = backingW
      cache.h = backingH
      cache.clip = clip
      cache.pxPerFrame = pxPerFrame
      cache.yZoom = yZoom
      cache.scrollX = scrollX
      cache.selectedBone = selectedBone
      cache.selectedMorph = selectedMorph
      cache.cameraTrack = cameraTrack
      cache.frameCount = frameCount
      cache.audioPeaks = audioPeaks
      cache.visibleBones = visibleBones
      cache.selectedKeyframes = selectedKeyframes
        cache.labels = labels
      cache.offset = offset
      cache.tab = tab
      cache.dragVersion = dragVersionRef.current
    }

    // ── Composite cached static layer onto the visible canvas ──
    mainCtx.setTransform(1, 0, 0, 1, 0, 0)
    mainCtx.clearRect(0, 0, backingW, backingH)
    mainCtx.drawImage(off, 0, 0)
    mainCtx.setTransform(dpr, 0, 0, dpr, 0, 0)

    // ── Per-tick overlay: value readout (reads frameRef so playback rAF can
    //    call `draw()` without invalidating the useCallback closure) ──
    const frame = frameRef.current
    {
      const ctx = mainCtx
      if (tab === "morph" && selectedMorph) {
        const morphKfs = clip.morphTracks.get(selectedMorph)
        if (morphKfs && morphKfs.length > 0) {
          ctx.font = `11px ${FONT()}`
          ctx.textBaseline = "top"
          ctx.textAlign = "right"
          // Sampled, for the same reason the bone readout below is: the curve
          // beside it is drawn linear between keys, so a held value contradicts
          // the line it sits on.
          const val = sampleMorphTrackAt(morphKfs, frame)
          ctx.fillStyle = MORPH_COLOR
          ctx.fillText(`Weight: ${val.toFixed(2)}`, w - 8, curveTop + 5)
        }
      } else if (selectedBone) {
        const keyframes = clip.boneTracks.get(selectedBone)
        if (keyframes && keyframes.length > 0) {
          ctx.font = `11px ${FONT()}`
          ctx.textBaseline = "top"
          ctx.textAlign = "right"
          // `?.` like the axis label above: the morph tab has no channels, so
          // channels[0] is undefined here whenever a bone is also selected.
          const isRotGroup = channels[0]?.group === "rot"
          const numWidth = isRotGroup ? 7 : 6
          const formatVal = (v: number) => {
            const s = isRotGroup ? `${v.toFixed(1)}°` : v.toFixed(2)
            return s.padStart(numWidth, " ")
          }
          // Sampled, not held. This used to show the last keyframe at or
          // before the playhead, so between keys it reported a pose the model
          // was no longer in and never agreed with the Properties panel — the
          // other half of "the numbers and the curve disagree".
          const pose = sampleBoneTrackAt(keyframes, frame)
          channels.forEach((ch, i) => {
            ctx.fillStyle = ch.color
            ctx.fillText(
              `${ch.label}: ${formatVal(pose ? ch.pick(pose) : 0)}`,
              w - 8,
              curveTop + 5 + i * 13,
            )
          })
        }
      }

      // ── Markers: a flag on the ruler, a line down every row ──
      ctx.fillStyle = MARKER_COLOR
      ctx.strokeStyle = MARKER_COLOR
      ctx.lineWidth = 1
      markerTagsRef.current = []
      for (const { frame: mf, name } of markers) {
        const mx = Math.round(toAxisX(mf)) + 0.5
        if (mx < LABEL_W - 4 || mx > w + 4) continue
        ctx.globalAlpha = 0.85
        ctx.beginPath()
        ctx.moveTo(mx, RULER_H)
        ctx.lineTo(mx, h)
        ctx.stroke()
        ctx.globalAlpha = 1
        ctx.beginPath()
        ctx.moveTo(mx - 3.5, RULER_H - 9)
        ctx.lineTo(mx + 3.5, RULER_H - 9)
        ctx.lineTo(mx + 3.5, RULER_H - 3)
        ctx.lineTo(mx, RULER_H)
        ctx.lineTo(mx - 3.5, RULER_H - 3)
        ctx.closePath()
        ctx.fill()
        // Its name on a tag flown from the line, just under the ruler.
        if (name) {
          ctx.save()
          ctx.font = `500 10px ${FONT()}`
          ctx.textAlign = "left"
          ctx.textBaseline = "middle"
          const tw = Math.ceil(ctx.measureText(name).width)
          const tagX = mx - 0.5
          const tagY = RULER_H + 1
          const tagH = 14
          ctx.beginPath()
          ctx.roundRect(tagX, tagY, tw + 10, tagH, [0, 3, 3, 0])
          ctx.fill()
          ctx.fillStyle = MARKER_TEXT
          ctx.fillText(name, tagX + 5, tagY + tagH / 2 + 0.5)
          markerTagsRef.current.push({ frame: mf, x0: tagX, x1: tagX + tw + 10, y0: tagY, y1: tagY + tagH })
          ctx.restore()
        }
      }

      // ── Playhead ──
      const px = toAxisX(frame)
      if (px >= LABEL_W && px <= w) {
        ctx.strokeStyle = C.playhead
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(px, 0)
        ctx.lineTo(px, h)
        ctx.stroke()
        ctx.fillStyle = C.playhead
        ctx.beginPath()
        ctx.moveTo(px - 5, 0)
        ctx.lineTo(px + 5, 0)
        ctx.lineTo(px, 7)
        ctx.closePath()
        ctx.fill()
      }

      // ── Marquee (live box-select) ──
      const mq = marqueeRef.current
      if (mq) {
        const x0 = Math.max(LABEL_W, mq.kind === "band" ? toX(mq.a) : mq.x0)
        const x1 = Math.min(w, mq.kind === "band" ? toX(mq.b) : mq.x1)
        // A dope-band marquee spans only the dope row's own height — not the
        // curve chart above it or the music lane below it.
        const y0 = mq.kind === "band" ? dopeY : Math.max(RULER_H, mq.y0)
        const y1 = mq.kind === "band" ? audioY : Math.min(h, mq.y1)
        if (x1 > x0 && y1 > y0) {
          ctx.fillStyle = "rgba(90,160,240,0.08)"
          ctx.fillRect(x0, y0, x1 - x0, y1 - y0)
          ctx.strokeStyle = "rgba(90,160,240,0.55)"
          ctx.lineWidth = 1
          ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1)
        }
      }
    }
  }, [labels, offset, clip, pxPerFrame, yZoom, scrollX, selectedBone, selectedMorph, cameraTrack, frameCount, audioPeaks, audioDuration, visibleBones, selectedKeyframes, tab, getDopeFrames, markers])
  drawRef2.current = draw

  // Layout-phase paint: `useEffect`+nested rAF ran after browser paint → playhead lagged 1–2 frames behind transport.
  // `currentFrame` is in deps (not in `draw`'s deps) so scrubbing + throttled
  // playback state updates still repaint; 60Hz playback bypasses this via
  // `playheadDrawRef` below.
  useLayoutEffect(() => {
    draw()
  }, [draw, currentFrame])

  // Publish the imperative draw handle so the playback rAF loop can update the
  // playhead without going through React state.
  useEffect(() => {
    if (!playheadDrawRef) return
    playheadDrawRef.current = (frame: number) => {
      frameRef.current = frame
      draw()
    }
    return () => {
      if (playheadDrawRef.current) playheadDrawRef.current = null
    }
  }, [draw, playheadDrawRef])

  // Publish the drag-redraw handle. Parent drag callbacks mutate keyframes
  // in place then invoke this to invalidate the static cache and repaint —
  // no React state updates, no clip commits, no engine re-uploads.
  useEffect(() => {
    if (!dragRedrawRef) return
    dragRedrawRef.current = () => {
      dragVersionRef.current++
      draw()
    }
    return () => {
      if (dragRedrawRef.current) dragRedrawRef.current = null
    }
  }, [draw, dragRedrawRef])

  useEffect(() => {
    const el = canvasRef.current
    if (!el) return
    const obs = new ResizeObserver(() => draw())
    obs.observe(el)
    return () => obs.disconnect()
  }, [draw])

  // ── Hit testing ──
  const hitTest = useCallback(
    (e: React.MouseEvent) => {
      const el = canvasRef.current
      if (!el) return null
      const rect = el.getBoundingClientRect()
      const mx = e.clientX - rect.left,
        my = e.clientY - rect.top
      const ox = LABEL_W - scrollX
      const oxKeys = ox + offset * pxPerFrame
      const h = el.clientHeight
      const dopeY = h - DOPE_H - (audioPeaks ? AUDIO_H : 0)
      const curveH = dopeY - 1 - RULER_H
      const ax = getAxisConfig(tab)
      const axCenter = (ax.min + ax.max) / 2
      const axHalf = (ax.max - ax.min) / 2 / Math.max(0.0001, yZoom)
      const vMin = axCenter - axHalf
      const vMax = axCenter + axHalf
      const toY = (v: number) => RULER_H + (1 - (v - vMin) / (vMax - vMin)) * curveH
      const toX = (f: number) => oxKeys + f * pxPerFrame
      /** Pixels → clip-local frame, for everything that names a keyframe. */
      const localAt = (x: number) => Math.round((x - oxKeys) / pxPerFrame)

      if (my < RULER_H) {
        // The ruler sets the PLAYHEAD, which is an arrangement frame.
        const f = Math.round((mx - ox) / pxPerFrame)
        return { zone: "ruler" as const, frame: Math.max(0, Math.min(frameCount, f)) }
      }

      if (my >= dopeY) {
        const frames = getDopeFrames()
        const dopeMid = dopeY + DOPE_H * 0.4
        for (const [frame] of frames) {
          const x = toX(frame)
          if (Math.abs(mx - x) < 8 && Math.abs(my - dopeMid) < 12)
            return { zone: "dope" as const, frame }
        }
        return { zone: "dope-empty" as const, frame: localAt(mx) }
      }

      if (isCameraTab(tab)) {
        // Nearest dot wins across every channel drawn under this tab, so the
        // three rotation curves are all grabbable where they overlap.
        for (const ch of cameraChannelsForTab(tab)) {
          for (const kf of cameraTrack) {
            const x = toX(kf.frame)
            const y = toY(ch.get(kf))
            if (Math.hypot(mx - x, my - y) < DOT_R + 5)
              return { zone: "camera-curve" as const, channel: ch.key, frame: kf.frame }
          }
        }
      } else if (tab === "morph" && selectedMorph) {
        const morphKfs = clip.morphTracks.get(selectedMorph)
        if (morphKfs) {
          for (const kf of morphKfs) {
            const x = toX(kf.frame), y = toY(kf.weight)
            if (Math.hypot(mx - x, my - y) < DOT_R + 5)
              return { zone: "morph-curve" as const, morph: selectedMorph, frame: kf.frame }
          }
        }
      } else if (selectedBone) {
        const keyframes = clip.boneTracks.get(selectedBone)
        if (keyframes) {
          const channels = getChannelsForTab(tab)
          for (const ch of channels) {
            for (const kf of keyframes) {
              const x = toX(kf.frame),
                y = toY(ch.get(kf))
              if (Math.hypot(mx - x, my - y) < DOT_R + 5)
                return { zone: "curve" as const, bone: selectedBone, frame: kf.frame, channel: ch.key }
            }
          }
        }
      }

      return { zone: "curve-empty" as const, frame: localAt(mx) }
    },
    [clip, pxPerFrame, yZoom, scrollX, offset, selectedBone, selectedMorph, cameraTrack, frameCount, audioPeaks, tab, getDopeFrames],
  )

  const onMouseDown = useCallback(
    (e: React.MouseEvent) => {
      // Left button only. Every gesture on this canvas — scrub, select, drag a
      // keyframe — starts here, so without this a right-click anywhere in the
      // ruler or the dope strip moved the playhead on its way to opening a
      // context menu, and a middle-click did it silently.
      if (e.button !== 0) return
      const hit = hitTest(e)
      if (!hit) return
      const el0 = canvasRef.current
      if (!el0) return

      // Capture references to all keyframes (across bones/morphs) sharing one
      // dope frame. Hoisted above the zone branches: both grabbing a selected
      // diamond directly and grabbing empty space inside the selection's box
      // need it.
      const captureColumn = (frame: number) => {
        const boneRefs: Array<{ bone: string; kf: BoneKeyframe }> = []
        const morphRefs: Array<{ morph: string; kf: MorphKeyframe }> = []
        const cameraRefs: CameraKeyframe[] = []
        if (isCameraTab(tab)) {
          const kf = cameraTrack.find((k) => k.frame === frame)
          if (kf) cameraRefs.push(kf)
        } else if (tab === "morph" && selectedMorph) {
          const track = clip.morphTracks.get(selectedMorph)
          const kf = track?.find((k) => k.frame === frame)
          if (kf) morphRefs.push({ morph: selectedMorph, kf })
        } else {
          const bones = selectedBone ? [selectedBone] : visibleBones
          for (const name of bones) {
            const track = clip.boneTracks.get(name)
            const kf = track?.find((k) => k.frame === frame)
            if (kf) boneRefs.push({ bone: name, kf })
          }
        }
        return { boneRefs, morphRefs, cameraRefs }
      }

      // Same for a set of curve-handle selection entries: resolve each to its
      // live keyframe and a get/set pair on its own channel.
      const captureCurveItems = (selCurve: SelectedKeyframe[]): CurveDragItem[] => {
        const items: CurveDragItem[] = []
        for (const sEntry of selCurve) {
          if (sEntry.camera && sEntry.channel) {
            const ch = cameraChannelsForTab(tab).find((c) => c.key === sEntry.channel)
            const kf = cameraTrack.find((k) => k.frame === sEntry.frame)
            if (!ch || !kf) continue
            items.push({
              selEntry: sEntry, kind: "camera", origFrame: kf.frame, origValue: ch.get(kf),
              setFrame: (f) => { kf.frame = f }, setValue: (v) => ch.set(kf, v),
            })
          } else if (sEntry.morph) {
            const kf = clip.morphTracks.get(sEntry.morph)?.find((k) => k.frame === sEntry.frame)
            if (!kf) continue
            items.push({
              selEntry: sEntry, kind: "morph", name: sEntry.morph, origFrame: kf.frame, origValue: kf.weight,
              setFrame: (f) => { kf.frame = f }, setValue: (v) => { kf.weight = Math.max(0, Math.min(1, v)) },
            })
          } else if (sEntry.bone && sEntry.channel) {
            const ch = getChannelsForTab(tab).find((c) => c.key === sEntry.channel)
            const kf = clip.boneTracks.get(sEntry.bone)?.find((k) => k.frame === sEntry.frame)
            if (!ch || !kf) continue
            items.push({
              selEntry: sEntry, kind: "bone", name: sEntry.bone, origFrame: kf.frame, origValue: ch.get(kf),
              setFrame: (f) => { kf.frame = f }, setValue: (v) => ch.set(kf, v),
            })
          }
        }
        return items
      }

      // A grab on a curve handle that is already part of a multi-handle
      // selection drags the whole selection — in time AND in value. The usual
      // click-selects is deferred to mouseup, same as the dope strip.
      const curveIdentity: SelectedKeyframe | null =
        hit.zone === "curve"
          ? { bone: hit.bone, frame: hit.frame, channel: hit.channel, type: "curve" }
          : hit.zone === "morph-curve"
            ? { morph: hit.morph, frame: hit.frame, type: "curve" }
            : hit.zone === "camera-curve"
              ? { frame: hit.frame, channel: hit.channel, camera: true, type: "curve" }
              : null
      if (curveIdentity && !e.shiftKey) {
        const selCurve = selectedKeyframes.filter((k) => k.type === "curve")
        const matches = (a: SelectedKeyframe, b: SelectedKeyframe) =>
          a.frame === b.frame && a.channel === b.channel && a.bone === b.bone && a.morph === b.morph && !a.camera === !b.camera
        if (selCurve.length >= 2 && selCurve.some((k) => matches(k, curveIdentity))) {
          const items = captureCurveItems(selCurve)
          if (items.length >= 2) {
            drag.current = {
              type: "curve-multi",
              startX: e.clientX,
              startY: e.clientY,
              curveItems: items,
              grabFrame: hit.frame,
              grabEntry: curveIdentity,
              origStickyBox: stickyBoxRef.current ?? undefined,
            }
            return
          }
        }
      }

      // PowerPoint-style: a drag that starts anywhere inside the box the user
      // actually dragged to make this selection moves the whole thing, the
      // same as grabbing one of its members — the box is a handle for the
      // selection, not just a picture of it. No box (this selection was not
      // made by marqueeing) means no such affordance: clicking empty space
      // just starts a fresh marquee, as it always did. Skipped with shift,
      // which is always the ADD gesture here, never move.
      const sb = stickyBoxRef.current
      if (!e.shiftKey && sb) {
        const pad = 4
        if (hit.zone === "dope-empty" && sb.kind === "dope") {
          const padF = pad / pxPerFrame
          if (hit.frame >= sb.minF - padF && hit.frame <= sb.maxF + padF) {
            const selDope = selectedKeyframes.filter((k) => k.type === "dope")
            drag.current = {
              type: "dope-multi",
              startX: e.clientX,
              grabFrame: hit.frame,
              lastDf: 0,
              viaBoxGrab: true,
              origStickyBox: sb,
              columns: selDope.map((entry) => ({ frame: entry.frame, selEntries: [entry], ...captureColumn(entry.frame) })),
            }
            return
          }
        } else if (hit.zone === "curve-empty" && sb.kind === "curve") {
          const rectB = el0.getBoundingClientRect()
          const mxB = e.clientX - rectB.left
          const myB = e.clientY - rectB.top
          const hB = el0.clientHeight
          const dopeYB = hB - DOPE_H - (audioPeaks ? AUDIO_H : 0)
          const curveHB = dopeYB - 1 - RULER_H
          const axB = getAxisConfig(tab)
          const axCenterB = (axB.min + axB.max) / 2
          const axHalfB = (axB.max - axB.min) / 2 / Math.max(0.0001, yZoom)
          const vMinB = axCenterB - axHalfB
          const vMaxB = axCenterB + axHalfB
          const toYB = (v: number) => RULER_H + (1 - (v - vMinB) / (vMaxB - vMinB)) * curveHB
          const toXB = (f: number) => LABEL_W - scrollX + (f + offset) * pxPerFrame
          const bx0 = toXB(sb.minF) - pad
          const bx1 = toXB(sb.maxF) + pad
          const by0 = toYB(sb.maxV) - pad
          const by1 = toYB(sb.minV) + pad
          if (mxB >= bx0 && mxB <= bx1 && myB >= by0 && myB <= by1) {
            const selCurve = selectedKeyframes.filter((k) => k.type === "curve")
            const items = captureCurveItems(selCurve)
            if (items.length > 0) {
              drag.current = {
                type: "curve-multi",
                startX: e.clientX,
                startY: e.clientY,
                curveItems: items,
                grabFrame: hit.frame,
                origStickyBox: sb,
              }
              return
            }
          }
        }
      }
      // A fresh, non-additive marquee starting outside the sticky box (or
      // with none present) replaces whatever it bounded — clear immediately
      // rather than leaving a stale box on screen through the whole drag.
      if (!e.shiftKey && (hit.zone === "dope-empty" || hit.zone === "curve-empty")) {
        stickyBoxRef.current = null
      }

      if (hit.zone === "ruler") {
        // Clicking empty space DESELECTS. Shift is the additive gesture
        // everywhere else here, so it is spared: shift-clicking to extend a
        // selection must not begin by dropping it.
        if (!e.shiftKey) onClearSelection()
        onSetCurrentFrame(hit.frame)
        drag.current = { type: "scrub" }
      } else if (hit.zone === "dope") {
        const camFlag = isCameraTab(tab) ? { camera: true as const } : {}
        const selDope = selectedKeyframes.filter((k) => k.type === "dope")
        // Grabbing a diamond that is already part of a multi-frame selection
        // drags the WHOLE selection. The usual click-selects is deferred to
        // mouseup — collapsing the selection on mousedown would make it
        // impossible to ever drag more than one column.
        if (!e.shiftKey && selDope.length >= 2 && selDope.some((k) => k.frame === hit.frame)) {
          drag.current = {
            type: "dope-multi",
            startX: e.clientX,
            grabFrame: hit.frame,
            lastDf: 0,
            origStickyBox: stickyBoxRef.current ?? undefined,
            columns: selDope.map((entry) => ({ frame: entry.frame, selEntries: [entry], ...captureColumn(entry.frame) })),
          }
        } else {
          onSelectKeyframe({ frame: hit.frame, type: "dope", ...camFlag }, e.shiftKey)
          const refs = captureColumn(hit.frame)
          drag.current = {
            type: "dope",
            startX: e.clientX,
            dopeBoneRefs: refs.boneRefs,
            dopeMorphRefs: refs.morphRefs,
            dopeCameraRefs: refs.cameraRefs,
            dopeFrame: hit.frame,
          }
        }
      } else if (hit.zone === "dope-empty") {
        // Drag = marquee over the dope strip; a motionless click keeps the old
        // meaning (seek, and drop the selection unless shift holds it).
        drag.current = {
          type: "marquee-pending",
          startX: e.clientX,
          grabFrame: hit.frame,
          marqueeStart: hit.frame,
          additive: e.shiftKey,
        }
      } else if (hit.zone === "curve-empty") {
        // Same gesture over the curve area, but the box is two-dimensional:
        // it catches handles by frame AND value.
        const rect2 = canvasRef.current?.getBoundingClientRect()
        drag.current = {
          type: "marquee-pending-curve",
          startX: e.clientX,
          startY: e.clientY,
          grabFrame: hit.frame,
          marqueeStartMx: rect2 ? e.clientX - rect2.left : 0,
          marqueeStartMy: rect2 ? e.clientY - rect2.top : 0,
          additive: e.shiftKey,
        }
      } else if (hit.zone === "camera-curve") {
        const kfRef = cameraTrack.find((k) => k.frame === hit.frame)
        if (!kfRef) return
        onSelectKeyframe({ frame: hit.frame, channel: hit.channel, camera: true, type: "curve" }, e.shiftKey)
        drag.current = {
          type: "camera-curve",
          channel: hit.channel,
          cameraKfRef: kfRef,
          startX: e.clientX,
          startY: e.clientY,
        }
      } else if (hit.zone === "morph-curve") {
        const track = clip.morphTracks.get(hit.morph)
        const kfRef = track?.find((k) => k.frame === hit.frame)
        if (!kfRef) return
        onSelectKeyframe(
          { morph: hit.morph, frame: hit.frame, type: "curve" },
          e.shiftKey,
        )
        drag.current = {
          type: "morph-curve",
          bone: hit.morph,
          morphKfRef: kfRef,
          startX: e.clientX,
          startY: e.clientY,
        }
      } else if (hit.zone === "curve") {
        const track = clip.boneTracks.get(hit.bone)
        const kfRef = track?.find((k) => k.frame === hit.frame)
        if (!kfRef) return
        onSelectKeyframe(
          { bone: hit.bone, frame: hit.frame, channel: hit.channel, type: "curve" },
          e.shiftKey,
        )
        drag.current = {
          type: "curve",
          bone: hit.bone,
          boneKfRef: kfRef,
          channel: hit.channel,
          startX: e.clientX,
          startY: e.clientY,
        }
      }
    },
    [
      hitTest,
      onSetCurrentFrame,
      onSelectKeyframe,
      onClearSelection,
      clip,
      tab,
      selectedBone,
      selectedMorph,
      cameraTrack,
      visibleBones,
      selectedKeyframes,
      pxPerFrame,
      scrollX,
      yZoom,
    ],
  )

  const onMouseMove = useCallback(
    (e: React.MouseEvent) => {
      const el = canvasRef.current
      if (!el) return
      const rect = el.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top
      const ox = LABEL_W - scrollX
      const oxKeys = ox + offset * pxPerFrame

      if (drag.current?.type === "scrub") {
        const f = Math.round((mx - ox) / pxPerFrame)
        onSetCurrentFrame(Math.max(0, Math.min(frameCount, f)))
        return
      }
      if (drag.current?.type === "dope") {
        const dx = e.clientX - (drag.current.startX ?? 0)
        const df = Math.round(dx / pxPerFrame)
        if (df !== 0 && drag.current.dopeFrame !== undefined) {
          const newFrame = drag.current.dopeFrame + df
          onMoveDopeKeyframe(
            drag.current.dopeBoneRefs ?? [],
            drag.current.dopeMorphRefs ?? [],
            drag.current.dopeCameraRefs ?? [],
            newFrame,
          )
          drag.current.dopeFrame = Math.max(0, newFrame)
          drag.current.startX = e.clientX
        }
        return
      }
      if (drag.current?.type === "dope-multi") {
        const d = drag.current
        const dx = e.clientX - (d.startX ?? 0)
        // Clamped so the LEFTMOST column stops at 0 and the spacing between
        // columns survives — clamping each column on its own would squash them
        // together against the start of the clip.
        const minFrame = Math.min(...(d.columns ?? []).map((c) => c.frame))
        const df = Math.max(Math.round(dx / pxPerFrame), -minFrame)
        if (df !== d.lastDf) {
          d.lastDf = df
          if (d.origStickyBox?.kind === "dope") {
            stickyBoxRef.current = { kind: "dope", minF: d.origStickyBox.minF + df, maxF: d.origStickyBox.maxF + df }
          }
          onMoveDopeColumns(d.columns ?? [], df, d.grabFrame ?? 0)
        }
        return
      }
      if (drag.current?.type === "curve-multi") {
        const d = drag.current
        const items = d.curveItems ?? []
        const dx = e.clientX - (d.startX ?? 0)
        const dy = e.clientY - (d.startY ?? 0)
        const h = el.clientHeight
        const curveH = h - DOPE_H - (audioPeaks ? AUDIO_H : 0) - 1 - RULER_H
        const ax = getAxisConfig(tab)
        const dv = -(dy / curveH) * ((ax.max - ax.min) / Math.max(0.0001, yZoom))
        const minFrame = Math.min(...items.map((i) => i.origFrame))
        const df = Math.max(Math.round(dx / pxPerFrame), -minFrame)
        if (df !== d.lastDf || dv !== d.lastDv) {
          d.lastDf = df
          d.lastDv = dv
          if (d.origStickyBox?.kind === "curve") {
            stickyBoxRef.current = {
              kind: "curve",
              minF: d.origStickyBox.minF + df,
              maxF: d.origStickyBox.maxF + df,
              minV: d.origStickyBox.minV + dv,
              maxV: d.origStickyBox.maxV + dv,
            }
          }
          onMoveCurveSelection(items, df, dv, d.grabFrame ?? 0)
        }
        return
      }
      if (drag.current?.type === "marquee-pending") {
        if (Math.abs(e.clientX - (drag.current.startX ?? 0)) > 3) drag.current.type = "marquee"
        else return
      }
      if (drag.current?.type === "marquee-pending-curve") {
        const dx0 = e.clientX - (drag.current.startX ?? 0)
        const dy0 = e.clientY - (drag.current.startY ?? 0)
        if (Math.hypot(dx0, dy0) > 3) drag.current.type = "marquee-curve"
        else return
      }
      if (drag.current?.type === "marquee-curve") {
        const d = drag.current
        const x0 = Math.min(d.marqueeStartMx ?? mx, mx)
        const x1 = Math.max(d.marqueeStartMx ?? mx, mx)
        const y0 = Math.min(d.marqueeStartMy ?? my, my)
        const y1 = Math.max(d.marqueeStartMy ?? my, my)
        marqueeRef.current = { kind: "rect", x0, y0, x1, y1 }

        // Same projection the dots were drawn with — a box that selects what
        // it visibly contains, nothing else.
        const h = el.clientHeight
        const dopeY = h - DOPE_H - (audioPeaks ? AUDIO_H : 0)
        const curveH = dopeY - 1 - RULER_H
        const ax = getAxisConfig(tab)
        const axCenter = (ax.min + ax.max) / 2
        const axHalf = (ax.max - ax.min) / 2 / Math.max(0.0001, yZoom)
        const vMin = axCenter - axHalf
        const vMax = axCenter + axHalf
        const toY = (v: number) => RULER_H + (1 - (v - vMin) / (vMax - vMin)) * curveH
        const toX = (f: number) => oxKeys + f * pxPerFrame
        const inRect = (x: number, y: number) => x >= x0 && x <= x1 && y >= y0 && y <= y1

        const entries: SelectedKeyframe[] = []
        if (isCameraTab(tab)) {
          for (const ch of cameraChannelsForTab(tab)) {
            for (const kf of cameraTrack) {
              if (inRect(toX(kf.frame), toY(ch.get(kf))))
                entries.push({ frame: kf.frame, channel: ch.key, camera: true, type: "curve" })
            }
          }
        } else if (tab === "morph" && selectedMorph) {
          const track = clip.morphTracks.get(selectedMorph)
          if (track) {
            for (const kf of track) {
              if (inRect(toX(kf.frame), toY(kf.weight))) entries.push({ morph: selectedMorph, frame: kf.frame, type: "curve" })
            }
          }
        } else if (selectedBone) {
          const track = clip.boneTracks.get(selectedBone)
          if (track) {
            for (const ch of getChannelsForTab(tab)) {
              for (const kf of track) {
                if (inRect(toX(kf.frame), toY(ch.get(kf))))
                  entries.push({ bone: selectedBone, frame: kf.frame, channel: ch.key, type: "curve" })
              }
            }
          }
        }
        const sig = entries.map((k) => `${k.bone ?? ""}|${k.morph ?? ""}|${k.camera ? 1 : 0}|${k.channel ?? ""}|${k.frame}`).join(",")
        // Frame/value corners of the DRAWN box, so endDrag can set the sticky
        // box from the gesture itself rather than refitting to what landed in
        // it — a box with nothing near an edge inside it still ends up the
        // size it was dragged.
        const valueFromY = (y: number) => vMin + (1 - (y - RULER_H) / curveH) * (vMax - vMin)
        d.lastCurveBox = {
          kind: "curve",
          minF: (x0 - oxKeys) / pxPerFrame,
          maxF: (x1 - oxKeys) / pxPerFrame,
          minV: valueFromY(y1),
          maxV: valueFromY(y0),
        }
        d.lastCurveCount = entries.length
        if (sig !== d.lastSig) {
          d.lastSig = sig
          onMarqueeSelectCurve(entries, d.additive ?? false)
        }
        drawRef2.current?.()
        return
      }
      if (drag.current?.type === "marquee") {
        const d = drag.current
        const f = Math.round((mx - oxKeys) / pxPerFrame)
        const a = Math.min(d.marqueeStart ?? 0, f)
        const b = Math.max(d.marqueeStart ?? 0, f)
        marqueeRef.current = { kind: "band", a, b }
        if (d.lastDf !== a * 100000 + b) {
          d.lastDf = a * 100000 + b // change detector, nothing more
          const frames: number[] = []
          for (const [frame] of getDopeFrames()) if (frame >= a && frame <= b) frames.push(frame)
          onMarqueeSelect(frames, d.additive ?? false)
        }
        drawRef2.current?.()
        return
      }
      if (drag.current?.type === "camera-curve") {
        const dx = e.clientX - (drag.current.startX ?? 0)
        const dy = e.clientY - (drag.current.startY ?? 0)
        const df = Math.round(dx / pxPerFrame)
        const h = el.clientHeight
        const curveH = h - DOPE_H - (audioPeaks ? AUDIO_H : 0) - 1 - RULER_H
        const ax = getAxisConfig(tab)
        const dv = -(dy / curveH) * ((ax.max - ax.min) / Math.max(0.0001, yZoom))
        const ref = drag.current.cameraKfRef
        if ((df !== 0 || Math.abs(dv) > 0.01) && drag.current.channel && ref) {
          onMoveCameraKeyframe(ref, drag.current.channel, ref.frame + df, dv)
          if (df !== 0) drag.current.startX = e.clientX
          drag.current.startY = e.clientY
        }
        return
      }
      if (drag.current?.type === "morph-curve") {
        const dx = e.clientX - (drag.current.startX ?? 0)
        const dy = e.clientY - (drag.current.startY ?? 0)
        const df = Math.round(dx / pxPerFrame)
        const h = el.clientHeight
        const curveH = h - DOPE_H - (audioPeaks ? AUDIO_H : 0) - 1 - RULER_H
        const ax = getAxisConfig(tab)
        const dw = -(dy / curveH) * ((ax.max - ax.min) / Math.max(0.0001, yZoom))
        const ref = drag.current.morphKfRef
        if ((df !== 0 || Math.abs(dw) > 0.005) && drag.current.bone && ref) {
          const newFrame = ref.frame + df
          onMoveMorphKeyframe(drag.current.bone, ref, newFrame, dw)
          if (df !== 0) drag.current.startX = e.clientX
          drag.current.startY = e.clientY
        }
        return
      }
      if (drag.current?.type === "curve") {
        const dx = e.clientX - (drag.current.startX ?? 0)
        const dy = e.clientY - (drag.current.startY ?? 0)
        const df = Math.round(dx / pxPerFrame)
        const h = el.clientHeight
        const curveH = h - DOPE_H - (audioPeaks ? AUDIO_H : 0) - 1 - RULER_H
        const ax = getAxisConfig(tab)
        const dv = -(dy / curveH) * ((ax.max - ax.min) / Math.max(0.0001, yZoom))
        const ref = drag.current.boneKfRef
        if ((df !== 0 || Math.abs(dv) > 0.01) && drag.current.bone && drag.current.channel && ref) {
          const newFrame = ref.frame + df
          onMoveCurveKeyframe(drag.current.bone, ref, drag.current.channel, newFrame, dv)
          if (df !== 0) drag.current.startX = e.clientX
          drag.current.startY = e.clientY
        }
        return
      }

      const hit = hitTest(e)
      // Hovering empty space that's inside the box the current selection was
      // dragged into is the "move the whole batch" affordance, not the
      // "start a new marquee here" one — the cursor has to tell them apart
      // before the click does.
      const sb2 = stickyBoxRef.current
      let overStickyBox = false
      if (sb2 && hit?.zone === "dope-empty" && sb2.kind === "dope") {
        const padF = 4 / pxPerFrame
        overStickyBox = hit.frame >= sb2.minF - padF && hit.frame <= sb2.maxF + padF
      } else if (sb2 && hit?.zone === "curve-empty" && sb2.kind === "curve") {
        const curveH2 = el.clientHeight - DOPE_H - (audioPeaks ? AUDIO_H : 0) - 1 - RULER_H
        const ax2 = getAxisConfig(tab)
        const axCenter2 = (ax2.min + ax2.max) / 2
        const axHalf2 = (ax2.max - ax2.min) / 2 / Math.max(0.0001, yZoom)
        const vMin2 = axCenter2 - axHalf2
        const vMax2 = axCenter2 + axHalf2
        const toY2 = (v: number) => RULER_H + (1 - (v - vMin2) / (vMax2 - vMin2)) * curveH2
        const toX2 = (f: number) => oxKeys + f * pxPerFrame
        const pad = 4
        overStickyBox =
          mx >= toX2(sb2.minF) - pad &&
          mx <= toX2(sb2.maxF) + pad &&
          my >= toY2(sb2.maxV) - pad &&
          my <= toY2(sb2.minV) + pad
      }
      el.style.cursor = overStickyBox
        ? "move"
        : hit?.zone === "dope"
          ? "ew-resize"
          : hit?.zone === "curve" || hit?.zone === "morph-curve" || hit?.zone === "camera-curve"
            ? "grab"
            : hit?.zone === "ruler"
              ? "col-resize"
              : hit?.zone === "dope-empty" || hit?.zone === "curve-empty"
                ? "crosshair"
                : "default"
    },
    [hitTest, pxPerFrame, yZoom, scrollX, offset, frameCount, audioPeaks, tab, clip, cameraTrack, selectedBone, selectedMorph, onSetCurrentFrame, onMoveDopeKeyframe, onMoveDopeColumns, onMarqueeSelect, onMarqueeSelectCurve, onMoveCurveSelection, getDopeFrames, onMoveCurveKeyframe, onMoveMorphKeyframe, onMoveCameraKeyframe],
  )

  const endDrag = useCallback(() => {
    const d = drag.current
    drag.current = null
    if (!d) return
    if (d.type === "dope" || d.type === "dope-multi" || d.type === "curve-multi" || d.type === "curve" || d.type === "morph-curve" || d.type === "camera-curve") {
      // A multi grab that never moved is a plain click: collapse to the
      // clicked key, the select that mousedown deferred.
      if (d.type === "dope-multi" && !d.lastDf && !d.viaBoxGrab) {
        onSelectKeyframe(
          { frame: d.grabFrame ?? 0, type: "dope", ...(isCameraTab(tab) ? { camera: true as const } : {}) },
          false,
        )
      }
      if (d.type === "curve-multi" && d.lastDf === undefined && d.lastDv === undefined && d.grabEntry) {
        onSelectKeyframe(d.grabEntry, false)
      }
      onEndKeyframeDrag()
      return
    }
    if (d.type === "marquee") {
      // The sticky box is the rectangle just dragged — not a fit around
      // whatever landed in it. Union with the existing box when additive and
      // of the same kind; replace otherwise; drop it if the drag caught
      // nothing (a non-additive drag that selected nothing IS the new,
      // empty selection — nothing left to show a box around).
      const mq = marqueeRef.current
      if (mq && mq.kind === "band") {
        const count = [...getDopeFrames().keys()].filter((f) => f >= mq.a && f <= mq.b).length
        const prev = stickyBoxRef.current
        if (count > 0) {
          stickyBoxRef.current =
            d.additive && prev?.kind === "dope"
              ? { kind: "dope", minF: Math.min(prev.minF, mq.a), maxF: Math.max(prev.maxF, mq.b) }
              : { kind: "dope", minF: mq.a, maxF: mq.b }
        } else if (!d.additive) {
          stickyBoxRef.current = null
        }
      }
      marqueeRef.current = null
      // The sticky box just written lives on a ref the static-cache check
      // never compares against — nothing else here would notice it changed.
      // Force the offscreen layer to repaint so the box shows immediately,
      // not only after the first drag that happens to touch dragVersionRef.
      dragVersionRef.current++
      drawRef2.current?.()
      return
    }
    if (d.type === "marquee-curve") {
      const box = d.lastCurveBox
      const count = d.lastCurveCount ?? 0
      const prev = stickyBoxRef.current
      if (box && count > 0) {
        stickyBoxRef.current =
          d.additive && prev?.kind === "curve"
            ? {
                kind: "curve",
                minF: Math.min(prev.minF, box.minF),
                maxF: Math.max(prev.maxF, box.maxF),
                minV: Math.min(prev.minV, box.minV),
                maxV: Math.max(prev.maxV, box.maxV),
              }
            : box
      } else if (!d.additive) {
        stickyBoxRef.current = null
      }
      marqueeRef.current = null
      dragVersionRef.current++
      drawRef2.current?.()
      return
    }
    if (d.type === "marquee-pending" || d.type === "marquee-pending-curve") {
      if (!d.additive) onClearSelection()
      onSetCurrentFrame(d.grabFrame ?? 0)
    }
  }, [onEndKeyframeDrag, onSelectKeyframe, onClearSelection, onSetCurrentFrame, tab, getDopeFrames])

  const onKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey
      if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault()
        onDeleteSelectedKeyframes()
      } else if (mod && e.key.toLowerCase() === "c") {
        e.preventDefault()
        onCopySelectedKeyframes()
      } else if (mod && e.key.toLowerCase() === "v") {
        e.preventDefault()
        onPasteAtPlayhead()
      } else if (mod && e.key.toLowerCase() === "x") {
        e.preventDefault()
        onCutSelectedKeyframes()
      }
    },
    [onDeleteSelectedKeyframes, onCopySelectedKeyframes, onPasteAtPlayhead, onCutSelectedKeyframes],
  )

  // Keyframe-jump arrows: a WINDOW listener, not the canvas's own onKeyDown —
  // people expect Left/Right to walk keyframes the moment something is picked,
  // without first clicking into the timeline to give the canvas focus. No
  // selection gate — this timeline has no fold/collapse, it's always the
  // thing Left/Right means, and the frames.length===0 branch below already
  // reproduces studio.tsx's old plain-nudge for the nothing-selected case
  // (that handler's own ArrowLeft/Right is removed in favour of this one, so
  // there's exactly one listener deciding what the arrows do, not two racing
  // on the same keydown). The scrub slider keeps its own separate
  // ArrowLeft/Right (plain frame-nudge) on its own focus — reaching it by Tab
  // is deliberate enough that stepping frames there instead of jumping keys
  // is exactly what it should do.
  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
      const t = e.target as HTMLElement | null
      if (t && (["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName) || t.isContentEditable)) return
      if (t?.getAttribute("role") === "slider") return
      e.preventDefault()
      const frames = [...getDopeFrames().keys()].sort((a, b) => a - b)
      const cur = Math.round(frameRef.current)
      if (frames.length === 0) {
        onSetCurrentFrame(e.key === "ArrowLeft" ? Math.max(0, cur - 1) : Math.min(frameCount, cur + 1))
        return
      }
      if (e.key === "ArrowLeft") {
        const prev = [...frames].reverse().find((f) => f < cur)
        onSetCurrentFrame(prev ?? frames[0])
      } else {
        const next = frames.find((f) => f > cur)
        onSetCurrentFrame(next ?? frames[frames.length - 1])
      }
    }
    window.addEventListener("keydown", onGlobalKey)
    return () => window.removeEventListener("keydown", onGlobalKey)
  }, [getDopeFrames, onSetCurrentFrame, frameCount])

  // Cmd/Ctrl+A: every key on the shown track, boxed, so the whole curve can be
  // dragged up, down or along in one go. With no track picked it takes every
  // column of the keys row. A window listener for the reason the arrows are.
  useEffect(() => {
    const onSelectAll = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey || e.shiftKey || e.code !== "KeyA") return
      const target = e.target as HTMLElement | null
      if (target && (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable)) return
      e.preventDefault()
      const entries: SelectedKeyframe[] = []
      const values: number[] = []
      if (isCameraTab(tab)) {
        for (const ch of cameraChannelsForTab(tab)) {
          for (const kf of cameraTrack) {
            entries.push({ frame: kf.frame, channel: ch.key, camera: true, type: "curve" })
            values.push(ch.get(kf))
          }
        }
      } else if (tab === "morph" && selectedMorph) {
        for (const kf of clip.morphTracks.get(selectedMorph) ?? []) {
          entries.push({ morph: selectedMorph, frame: kf.frame, type: "curve" })
          values.push(kf.weight)
        }
      } else if (selectedBone) {
        const track = clip.boneTracks.get(selectedBone) ?? []
        for (const ch of getChannelsForTab(tab)) {
          for (const kf of track) {
            entries.push({ bone: selectedBone, frame: kf.frame, channel: ch.key, type: "curve" })
            values.push(ch.get(kf))
          }
        }
      } else {
        const frames = [...getDopeFrames().keys()]
        if (frames.length === 0) return
        stickyBoxRef.current = { kind: "dope", minF: Math.min(...frames), maxF: Math.max(...frames) }
        onMarqueeSelect(frames, false)
        return
      }
      if (entries.length === 0) return
      const frames = entries.map((k) => k.frame)
      const lo = Math.min(...values)
      const hi = Math.max(...values)
      const ax = getAxisConfig(tab)
      const pad = ((ax.max - ax.min) / Math.max(0.0001, yZoom)) * 0.03
      stickyBoxRef.current = {
        kind: "curve",
        minF: Math.min(...frames) - 0.5,
        maxF: Math.max(...frames) + 0.5,
        minV: lo - pad,
        maxV: hi + pad,
      }
      onMarqueeSelectCurve(entries, false)
    }
    window.addEventListener("keydown", onSelectAll)
    return () => window.removeEventListener("keydown", onSelectAll)
  }, [tab, clip, cameraTrack, selectedBone, selectedMorph, yZoom, getDopeFrames, onMarqueeSelect, onMarqueeSelectCurve])

  /** The marker whose flag (on the ruler) or name tag is under the pointer. */
  const markerAtPoint = (e: React.MouseEvent): number | null => {
    const el = canvasRef.current
    if (!el || markers.length === 0) return null
    const rect = el.getBoundingClientRect()
    const x = e.clientX - rect.left
    const y = e.clientY - rect.top
    const tag = markerTagsRef.current.find((g) => x >= g.x0 && x <= g.x1 && y >= g.y0 && y <= g.y1)
    if (tag) return tag.frame
    if (y >= RULER_H || x < LABEL_W) return null
    const flag = markers.find((m) => Math.abs(LABEL_W - scrollX + m.frame * pxPerFrame - x) <= 5)
    return flag ? flag.frame : null
  }

  return (
    <canvas
      ref={canvasRef}
      // Focusable so a click here can claim keyboard focus for Delete,
      // copy/cut/paste and the keyframe-jump arrows — a canvas draws nothing
      // that is a native tab stop otherwise.
      tabIndex={0}
      style={{ width: "100%", height: "100%", display: "block", outline: "none" }}
      onMouseDown={(e) => {
        e.currentTarget.focus()
        // A marker's flag or its name: pick it instead of scrubbing or boxing.
        const picked = e.button === 0 ? markerAtPoint(e) : null
        if (picked != null) {
          e.preventDefault()
          onPickMarker(picked)
          return
        }
        onMouseDown(e)
      }}
      onMouseMove={onMouseMove}
      onMouseUp={endDrag}
      onMouseLeave={endDrag}
      onKeyDown={onKeyDown}
    />
  )
}

/** A marker's name, and the way to remove it. Opens under its flag. */
function MarkerEditor({
  marker,
  labels,
  onName,
  onDelete,
  onDone,
}: {
  marker: Marker
  labels: Dictionary["timeline"]
  onName: (name: string) => void
  onDelete: () => void
  onDone: () => void
}) {
  const [name, setName] = useState(marker.name ?? "")
  return (
    <>
      <span className="pl-1 font-mono text-[11px] tabular-nums text-muted-foreground">{padFrame4(marker.frame)}</span>
      <Input
        autoFocus
        value={name}
        placeholder={labels.markerName}
        aria-label={labels.markerName}
        onChange={(e) => {
          setName(e.target.value)
          onName(e.target.value)
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === "Escape") {
            e.preventDefault()
            onDone()
          }
        }}
        className="h-6 w-36 rounded-chip px-1.5 text-xs md:text-xs"
      />
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={onDelete}
        className="h-6 shrink-0 rounded-chip px-1.5 text-xs text-muted-foreground hover:text-red-400"
      >
        {labels.markerDelete}
      </Button>
    </>
  )
}

// ─── Timeline (public component) ─────────────────────────────────────────
interface TimelineProps {
  visibleBones: string[]
  /** Bumped on new clip load / reset — triggers local view state reset. */
  clipVersion: number
  /** Lifted channel tab state — synced from keyframe selection and slider interactions. */
  tab: string
  setTab: (tab: string) => void
  /** Imperative playhead draw handle — see TimelineCanvasProps. */
  playheadDrawRef?: RefObject<((frame: number) => void) | null>
  /** A restored draft's view (zoom + scroll), applied once as soon as it
   *  arrives (boot restore resolves asynchronously, after this component has
   *  already mounted with the plain defaults below). */
  audioPeaks: readonly number[] | null
  audioDuration: number
  initialView?: { pxPerFrame: number; yZoom: number; scrollX: number }
  /** Fires after mount on every view change (not on the initial render) —
   *  lets the parent persist it without owning this state itself. */
  onViewChange?: (view: { pxPerFrame: number; yZoom: number; scrollX: number }) => void
  /** The four selection ops — live in <Studio> beside the module-level
   *  clipboard, threaded through so the canvas's own keyboard shortcuts can
   *  reach them without a hook. */
  onDeleteSelectedKeyframes: () => void
  onCopySelectedKeyframes: () => void
  onCutSelectedKeyframes: () => void
  onPasteAtPlayhead: () => void
  /** Which half of the editor the area below the toolbar is showing. */
  mode: "arrange" | "keys"
  setMode: (mode: "arrange" | "keys") => void
}

export function Timeline({
  visibleBones,
  clipVersion,
  tab,
  setTab,
  playheadDrawRef,
  audioPeaks,
  audioDuration,
  initialView,
  onViewChange,
  onDeleteSelectedKeyframes,
  onCopySelectedKeyframes,
  onCutSelectedKeyframes,
  onPasteAtPlayhead,
  mode,
  setMode,
}: TimelineProps) {
  const clip = useStudioSelector((s) => s.clip)
  const selectedBone = useStudioSelector((s) => s.selectedBone)
  const selectedMorph = useStudioSelector((s) => s.selectedMorph)
  const selectedKeyframes = useStudioSelector((s) => s.selectedKeyframes)
  const cameraTrack = useStudioSelector((s) => s.cameraTrack)
  const cameraSelected = useStudioSelector((s) => s.cameraSelected)
  const markers = useStudioSelector((s) => s.markers)
  const { commit, commitCamera, setSelectedKeyframes, setActivePlacement, setMarkers } = useStudioActions()
  const t = useT()
  const arrangementEnd = useArrangementEnd()
  const activeOffset = useActiveOffset()
  const splitAtPlayhead = useSplitAtPlayhead()
  const copyPlacements = useCopySelectedPlacements()
  const cutPlacements = useCutSelectedPlacements()
  const pastePlacements = usePastePlacements()
  const selectedPlacementIds = useStudioSelector((s) => s.selectedPlacementIds)
  const arrangePlayheadRef = useRef<HTMLDivElement | null>(null)
  const arranging = mode === "arrange"
  const selectionKind: "bone" | "morph" | "camera" = cameraSelected
    ? "camera"
    : selectedMorph
      ? "morph"
      : "bone"
  const visibleTabs = tabsForSelection(selectionKind)
  const { currentFrame, setCurrentFrame, playing, setPlaying } = usePlayback()
  /** A fresh selection puts the playhead where it starts — the pose that
   *  frame shows is what you're about to act on, so seeing it shouldn't take
   *  a second step. No-ops on an empty selection (nothing to jump to). */
  const jumpToSelectionStart = useCallback(
    (frames: number[]) => {
      if (frames.length === 0) return
      setPlaying(false)
      setCurrentFrame(Math.min(...frames))
    },
    [setPlaying, setCurrentFrame],
  )
  // The timeline spans whichever is longer. A camera VMD carries no bone or
  // morph frames, so a camera-only load leaves `clip.frameCount` at its default
  // while the shot itself runs for minutes — without this the ruler would end
  // long before the track it is drawing.
  const lastCameraFrame = cameraTrack.length > 0 ? cameraTrack[cameraTrack.length - 1].frame : 0
  // Keys used to measure against the ACTIVE CLIP's length while its ruler and
  // playhead were already in arrangement time — so with a placement past the
  // clip's own end the playhead ran off the end of the transport and its thumb
  // left the track. The span is the arrangement's in both views; Keys adds the
  // active clip's own tail, which is drawn (hatched) past the trim.
  const activeTail = arranging ? 0 : activeOffset + (clip?.frameCount ?? 0)
  // The camera's length counts in KEYS, where its keyframes are editable, and
  // not in ARRANGE, where it has no lane. With the demo's 1:47 shot loaded it
  // was setting the arrangement's span on its own, so adding a clip moved
  // nothing: the ruler already ran three minutes past the last block, and the
  // zoom range was measured against a span the lanes had no part in.
  const fc = Math.max(
    arrangementEnd,
    activeTail,
    arranging ? 0 : lastCameraFrame,
    DEFAULT_STUDIO_CLIP_FRAMES,
  )
  const [endDraft, setEndDraft] = useState<string | null>(null)
  const [frameDraft, setFrameDraft] = useState<string | null>(null)
  // Lazy-initialized from a restored draft's view, read once at first mount —
  // NOT patched in afterward. `currentFrame` above is global playback state,
  // already settled by the time this component exists; if scrollX/pxPerFrame
  // instead arrived a render or two later (the old approach: mount on plain
  // defaults, patch via an effect once the prop showed up), the playhead and
  // scroll would briefly disagree about where "frame N" is on screen — the
  // draw() guard below hides anything that lands off the computed canvas
  // area, so that disagreement showed up as the playhead or the whole
  // timeline going blank until something forced another redraw. StudioPage
  // only mounts <Timeline> once boot has fully resolved (see `studioReady`),
  // so `initialView` is already final here, not a later patch.
  const [pxPerFrame, setPxPerFrame] = useState(() => initialView?.pxPerFrame ?? 4)
  const pxRef = useRef(pxPerFrame)
  pxRef.current = pxPerFrame
  const [yZoom, setYZoom] = useState(() => initialView?.yZoom ?? 1)
  const yZoomRef = useRef(yZoom)
  yZoomRef.current = yZoom
  const [scrollX, setScrollX] = useState(() => initialView?.scrollX ?? 0)
  const scrollXRef = useRef(0)
  scrollXRef.current = scrollX
  const timelineAreaRef = useRef<HTMLDivElement>(null)
  const [trackWidth, setTrackWidth] = useState(0)

  const minPxPerFrame = useMemo(
    () =>
      minPxPerFrameForViewport(
        trackWidth,
        fc,
        arranging ? ARRANGE_MIN_PX : MIN_PX,
        arranging ? ARRANGE_LABEL_W : LABEL_W,
      ),
    [trackWidth, fc, arranging],
  )

  useEffect(() => {
    const el = timelineAreaRef.current
    if (!el) return
    const ro = new ResizeObserver(() => setTrackWidth(el.clientWidth))
    ro.observe(el)
    setTrackWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [])

  // Zoomed all the way out means "show me everything", not "show me exactly
  // this many frames" — so when the span grows, a view that was fitted refits.
  // A view someone had zoomed INTO is left where they put it.
  const previousMinPxRef = useRef(minPxPerFrame)
  useEffect(() => {
    const previousMin = previousMinPxRef.current
    previousMinPxRef.current = minPxPerFrame
    setPxPerFrame((p) =>
      Math.abs(p - previousMin) < 1e-6
        ? Math.min(MAX_PX, minPxPerFrame)
        : Math.min(MAX_PX, Math.max(minPxPerFrame, p)),
    )
  }, [minPxPerFrame])

  // Reset local view state when a new clip is loaded or editor is reset.
  const clipVersionRef = useRef(clipVersion)
  useEffect(() => {
    if (clipVersionRef.current === clipVersion) return
    clipVersionRef.current = clipVersion
    setScrollX(0)
    setPxPerFrame(4)
    setYZoom(1)
    setEndDraft(null)
  }, [clipVersion])

  // Report view changes upward for persistence — skips the initial mount
  // render so restoring a draft's view doesn't immediately re-save it back.
  const viewMountedRef = useRef(false)
  useEffect(() => {
    if (!viewMountedRef.current) {
      viewMountedRef.current = true
      return
    }
    onViewChange?.({ pxPerFrame, yZoom, scrollX })
  }, [pxPerFrame, yZoom, scrollX, onViewChange])

  // `trackWidth` is 0 until the ResizeObserver below reports the real
  // measurement, right after mount — the SAME mount whose scrollX just came
  // from a restored draft (or a fresh default). That first measurement isn't
  // a real resize, just the DOM catching up, but both effects below react to
  // any `trackWidth` change; without this guard they'd "helpfully" clamp or
  // recenter a scrollX that was already exactly right, on every single
  // mount. Read-only in both effects, written by the bookkeeping effect
  // declared after them so it reflects what THIS render saw, not what just
  // changed — see the three effects for how that ordering is load-bearing.
  const trackWidthKnownRef = useRef(false)

  // Clamp scroll when viewport or clip size changes (NOT on pxPerFrame — zoom handles its own scroll)
  useEffect(() => {
    if (trackWidth <= 0 || !trackWidthKnownRef.current) return
    const maxScroll = Math.max(0, LABEL_W + fc * pxRef.current - trackWidth)
    setScrollX((s) => Math.min(maxScroll, Math.max(0, s)))
  }, [trackWidth, fc])

  // ── Auto-scroll: page-turn when playhead leaves the visible window ──
  // During playback the rAF loop drives the playhead imperatively and does NOT
  // update `currentFrame` state — so page-turn is handled in the wrapped
  // `playheadDrawRef` below. This effect only covers scrub / paused navigation.
  useEffect(() => {
    if (trackWidth <= 0 || !trackWidthKnownRef.current) return
    const viewable = trackWidth - LABEL_W
    if (viewable <= 0) return
    const px = pxRef.current
    const playheadX = currentFrame * px
    const maxScroll = Math.max(0, LABEL_W + fc * px - trackWidth)
    const visLeft = scrollXRef.current
    const visRight = scrollXRef.current + viewable

    if (playheadX >= visLeft && playheadX <= visRight) return

    const target = Math.max(0, Math.min(maxScroll, playheadX - viewable * 0.1))
    setScrollX(target)
  }, [currentFrame, trackWidth, fc])

  // Marks trackWidth "known" for the two effects above, on their NEXT run —
  // declared after both so it updates only once this render's checks have
  // already happened, not before. From here on every real trackWidth change
  // (an actual window resize) is treated normally.
  useEffect(() => {
    if (trackWidth > 0) trackWidthKnownRef.current = true
  }, [trackWidth])

  // Wrap the parent's imperative draw handle so each 60Hz tick can page-turn
  // the timeline if the playhead leaves the visible window. `setScrollX` fires
  // only on the page-turn frame (a few times per clip), not per-frame.
  const innerDrawRef = useRef<((frame: number) => void) | null>(null)
  /** The two readouts the playback loop writes to directly. */
  const frameFieldRef = useRef<HTMLInputElement | null>(null)
  const thumbElRef = useRef<HTMLDivElement | null>(null)
  const fcRef = useRef(fc)
  fcRef.current = fc
  const trackWidthRef = useRef(trackWidth)
  trackWidthRef.current = trackWidth
  useEffect(() => {
    if (!playheadDrawRef) return
    playheadDrawRef.current = (frame: number) => {
      const tw = trackWidthRef.current
      const viewable = tw - LABEL_W
      if (viewable > 0) {
        const px = pxRef.current
        const playheadX = frame * px
        const visLeft = scrollXRef.current
        const visRight = visLeft + viewable
        if (playheadX < visLeft || playheadX > visRight) {
          const maxScroll = Math.max(0, LABEL_W + fcRef.current * px - tw)
          const target = Math.max(0, Math.min(maxScroll, playheadX - viewable * 0.1))
          setScrollX(target)
        }
      }
      // The frame number and the scrub thumb, moved without React. Both are
      // reading transport state that deliberately stops updating during
      // playback, so they are written here or they do not move at all.
      const field = frameFieldRef.current
      // Never while it is focused: that is someone typing a frame to jump to,
      // and rewriting the value under the caret makes the field unusable.
      if (field && document.activeElement !== field) field.value = padFrame4(frame)
      const arrangePlayhead = arrangePlayheadRef.current
      if (arrangePlayhead) {
        arrangePlayhead.style.left = `${ARRANGE_LABEL_W + frame * pxRef.current - scrollXRef.current}px`
      }
      const thumb = thumbElRef.current
      if (thumb) {
        const total = fcRef.current
        thumb.style.left = `${total > 0 ? Math.max(0, Math.min(100, (frame / total) * 100)) : 0}%`
      }
      innerDrawRef.current?.(frame)
    }
    return () => {
      if (playheadDrawRef.current) playheadDrawRef.current = null
    }
  }, [playheadDrawRef])

  // Zoom anchored on the playhead: adjust scrollX so the playhead stays at the
  // same screen-relative position before and after the pxPerFrame change.
  const zoomTo = useCallback(
    (newPx: number) => {
      const clamped = Math.max(minPxPerFrame, Math.min(MAX_PX, newPx))
      const oldPx = pxRef.current
      if (clamped === oldPx) return
      const viewable = trackWidth - LABEL_W
      if (viewable > 0) {
        const playheadScreen = currentFrame * oldPx - scrollXRef.current
        const newScroll = currentFrame * clamped - playheadScreen
        const maxScroll = Math.max(0, LABEL_W + fc * clamped - trackWidth)
        setScrollX(Math.max(0, Math.min(maxScroll, newScroll)))
      }
      setPxPerFrame(clamped)
    },
    [minPxPerFrame, trackWidth, currentFrame, fc],
  )

  // Native non-passive wheel listener — React's synthetic onWheel is passive,
  // so `preventDefault()` there is ignored and the page scrolls instead of the
  // timeline handling the gesture. Attach directly to the DOM node.
  //  - ctrl/⌘ + wheel → time zoom
  //  - shift + wheel  → value zoom
  //  - plain wheel    → horizontal scroll
  useEffect(() => {
    const el = timelineAreaRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      if (e.ctrlKey || e.metaKey) {
        // Multiplicative, for the same reason the slider is: a fixed number
        // of pixels per notch is a different amount of zoom at each end.
        zoomTo(pxRef.current * Math.exp(-e.deltaY * 0.002))
      } else if (e.shiftKey) {
        // macOS remaps shift+wheel vertical delta onto deltaX — take whichever is non-zero.
        const delta = e.deltaY !== 0 ? e.deltaY : e.deltaX
        const factor = Math.exp(-delta * 0.002)
        setYZoom((z) => Math.max(Y_ZOOM_MIN, Math.min(Y_ZOOM_MAX, z * factor)))
      } else {
        setScrollX((p) => Math.max(0, p + e.deltaX + e.deltaY))
      }
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [zoomTo])

  const onSelectKeyframe = useCallback(
    (kf: SelectedKeyframe, multi: boolean) => {
      // One selection domain at a time: extending across a dope/curve switch
      // drops the other kind's picks rather than mixing them — a batch op
      // (delete/copy/move) has to mean one unambiguous thing.
      let next: SelectedKeyframe[]
      if (multi) {
        const sameKind = selectedKeyframes.filter((s) => s.type === kf.type)
        const exists = sameKind.some(
          (s) => s.frame === kf.frame && s.channel === kf.channel && s.bone === kf.bone,
        )
        next = exists ? sameKind.filter((s) => s.frame !== kf.frame) : [...sameKind, kf]
      } else {
        next = [kf]
      }
      setSelectedKeyframes(next)
      jumpToSelectionStart(next.map((s) => s.frame))
    },
    [selectedKeyframes, setSelectedKeyframes, jumpToSelectionStart],
  )

  const clearSelection = useCallback(() => {
    setSelectedKeyframes((prev) => (prev.length === 0 ? prev : []))
  }, [setSelectedKeyframes])

  // ─── Imperative drag path ───────────────────────────────────────────
  //     Drag move callbacks mutate keyframes in place and trigger a canvas
  //     repaint via `dragRedrawRef` — no React state updates, no clip
  //     commits, no engine clip reuploads. The single commit happens in
  //     `onEndKeyframeDrag` on mouseup, which cascades once:
  //       studio store → EngineBridge `loadClip` + seek → Timeline repaint.
  //     `selectedKeyframes` entries are mutated in place so the highlighted
  //     diamonds track the drag; on end, we clone the array to notify the
  //     store for downstream subscribers (inspector, etc.).
  const dragRedrawRef = useRef<(() => void) | null>(null)
  const dragTouchedRef = useRef(false)

  // ── Markers ──
  // M marks the frame under the playhead, or unmarks it, in either view; the
  // flag in the toolbar does the same. Shift+M and Alt+M step to the next and
  // the previous one.
  const liveFrameRef = usePlaybackFrameRef()
  const markerAt = Math.round(currentFrame)
  const onMarker = markers.some((m) => m.frame === markerAt)
  const [editingMarker, setEditingMarker] = useState<number | null>(null)
  const editing = editingMarker === null ? null : (markers.find((m) => m.frame === editingMarker) ?? null)
  const markersRef = useRef(markers)
  markersRef.current = markers
  const pickMarker = useCallback(
    (frame: number) => {
      setPlaying(false)
      setCurrentFrame(frame)
      setEditingMarker(frame)
    },
    [setPlaying, setCurrentFrame],
  )
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.repeat) return
      if (e.code !== "KeyM") return
      const target = e.target as HTMLElement | null
      if (target && (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable)) return
      e.preventDefault()
      const at = Math.round(liveFrameRef.current)
      if (e.shiftKey || e.altKey) {
        const to = neighbourMarker(markersRef.current, at, e.altKey ? -1 : 1)
        if (!to) return
        setPlaying(false)
        setCurrentFrame(to.frame)
        return
      }
      setMarkers((list) => toggleMarker(list, at))
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [liveFrameRef, setMarkers, setPlaying, setCurrentFrame])

  const onMoveDopeKeyframe = useCallback(
    (
      boneRefs: Array<{ bone: string; kf: BoneKeyframe }>,
      morphRefs: Array<{ morph: string; kf: MorphKeyframe }>,
      cameraRefs: CameraKeyframe[],
      toFrame: number,
    ) => {
      if (!clip) return
      const clamped = Math.max(0, toFrame)
      const fromFrame = boneRefs[0]?.kf.frame ?? morphRefs[0]?.kf.frame ?? cameraRefs[0]?.frame
      if (fromFrame === undefined || clamped === fromFrame) return
      for (const { bone, kf } of boneRefs) {
        kf.frame = clamped
        clip.boneTracks.get(bone)?.sort((a, b) => a.frame - b.frame)
      }
      for (const { morph, kf } of morphRefs) {
        kf.frame = clamped
        clip.morphTracks.get(morph)?.sort((a, b) => a.frame - b.frame)
      }
      for (const kf of cameraRefs) kf.frame = clamped
      for (const s of selectedKeyframes) {
        if (s.type === "dope" && s.frame === fromFrame) (s as { frame: number }).frame = clamped
      }
      dragTouchedRef.current = true
      dragRedrawRef.current?.()
    },
    [clip, selectedKeyframes],
  )

  const onMoveDopeColumns = useCallback(
    (columns: DopeColumn[], df: number, grabFrame: number) => {
      if (!clip || columns.length === 0) return
      const touchedBones = new Set<string>()
      const touchedMorphs = new Set<string>()
      for (const col of columns) {
        const target = Math.max(0, col.frame + df)
        for (const { bone, kf } of col.boneRefs) {
          kf.frame = target
          touchedBones.add(bone)
        }
        for (const { morph, kf } of col.morphRefs) {
          kf.frame = target
          touchedMorphs.add(morph)
        }
        for (const kf of col.cameraRefs) kf.frame = target
        for (const e of col.selEntries) (e as { frame: number }).frame = target
      }
      // One sort per touched track, not per column — a wide selection touches
      // the same track many times over.
      for (const b of touchedBones) clip.boneTracks.get(b)?.sort((a, z) => a.frame - z.frame)
      for (const m of touchedMorphs) clip.morphTracks.get(m)?.sort((a, z) => a.frame - z.frame)
      dragTouchedRef.current = true
      dragRedrawRef.current?.()
    },
    [clip],
  )

  const onMarqueeSelect = useCallback(
    (frames: number[], additive: boolean) => {
      const camFlag = isCameraTab(tab) ? { camera: true as const } : {}
      const fresh = frames.map((frame) => ({ type: "dope" as const, frame, ...camFlag }))
      let next: SelectedKeyframe[]
      if (!additive) {
        next = fresh
      } else {
        // Union with the existing DOPE selection only — a curve selection
        // left over from before this drag does not get dragged along.
        const sameKind = selectedKeyframes.filter((k) => k.type === "dope")
        const have = new Set(sameKind.map((k) => k.frame))
        next = [...sameKind, ...fresh.filter((f) => !have.has(f.frame))]
      }
      setSelectedKeyframes(next)
      jumpToSelectionStart(next.map((k) => k.frame))
    },
    [tab, selectedKeyframes, setSelectedKeyframes, jumpToSelectionStart],
  )

  const onMoveCurveSelection = useCallback(
    (items: CurveDragItem[], df: number, dv: number, grabFrame: number) => {
      if (items.length === 0) return
      const touchedBones = new Set<string>()
      const touchedMorphs = new Set<string>()
      for (const it of items) {
        const target = Math.max(0, it.origFrame + df)
        it.setFrame(target)
        it.setValue(it.origValue + dv)
        ;(it.selEntry as { frame: number }).frame = target
        if (it.kind === "bone" && it.name) touchedBones.add(it.name)
        else if (it.kind === "morph" && it.name) touchedMorphs.add(it.name)
      }
      for (const b of touchedBones) clip?.boneTracks.get(b)?.sort((a, z) => a.frame - z.frame)
      for (const m of touchedMorphs) clip?.morphTracks.get(m)?.sort((a, z) => a.frame - z.frame)
      dragTouchedRef.current = true
      dragRedrawRef.current?.()
    },
    [clip],
  )

  const onMarqueeSelectCurve = useCallback(
    (entries: SelectedKeyframe[], additive: boolean) => {
      let next: SelectedKeyframe[]
      if (!additive) {
        next = entries
      } else {
        // Union with the existing CURVE selection only — a dope selection
        // left over from before this drag does not get dragged along.
        const sameKind = selectedKeyframes.filter((k) => k.type === "curve")
        const key = (k: SelectedKeyframe) => `${k.bone ?? ""}|${k.morph ?? ""}|${k.camera ? 1 : 0}|${k.channel ?? ""}|${k.frame}`
        const have = new Set(sameKind.map(key))
        next = [...sameKind, ...entries.filter((k) => !have.has(key(k)))]
      }
      setSelectedKeyframes(next)
      jumpToSelectionStart(next.map((k) => k.frame))
    },
    [selectedKeyframes, setSelectedKeyframes, jumpToSelectionStart],
  )

  const onMoveCurveKeyframe = useCallback(
    (bone: string, kfRef: BoneKeyframe, chKey: string, toFrame: number, dv: number) => {
      if (!clip) return
      const track = clip.boneTracks.get(bone)
      if (!track || !track.includes(kfRef)) return
      const clamped = Math.max(0, toFrame)
      const fromFrame = kfRef.frame
      if (clamped !== fromFrame) {
        kfRef.frame = clamped
        track.sort((a: BoneKeyframe, b: BoneKeyframe) => a.frame - b.frame)
      }
      if (dv) {
        const ch = ALL_CHANNELS.find((c) => c.key === chKey)
        if (ch) ch.set(kfRef, ch.get(kfRef) + dv)
      }
      for (const s of selectedKeyframes) {
        if (s.bone === bone && s.channel === chKey && s.frame === fromFrame) {
          ;(s as { frame: number }).frame = clamped
        }
      }
      dragTouchedRef.current = true
      dragRedrawRef.current?.()
    },
    [clip, selectedKeyframes],
  )

  const onMoveMorphKeyframe = useCallback(
    (morph: string, kfRef: MorphKeyframe, toFrame: number, dw: number) => {
      if (!clip) return
      const track = clip.morphTracks.get(morph)
      if (!track) return
      // Identity first, then the frame it describes. A ref captured before an
      // undo points at a keyframe that is still on screen but is no longer the
      // object in the track — cloneAnimationClip rebuilds every one of them —
      // and an identity-only test made that keyframe silently undraggable with
      // nothing on screen to say why.
      const kf = track.includes(kfRef) ? kfRef : track.find((k) => k.frame === kfRef.frame)
      if (!kf) return
      const clamped = Math.max(0, toFrame)
      const fromFrame = kf.frame
      if (clamped !== fromFrame) {
        kf.frame = clamped
        track.sort((a, b) => a.frame - b.frame)
      }
      if (dw) kf.weight = Math.max(0, Math.min(1, kf.weight + dw))
      for (const s of selectedKeyframes) {
        if (s.morph === morph && s.frame === fromFrame) (s as { frame: number }).frame = clamped
      }
      dragTouchedRef.current = true
      dragRedrawRef.current?.()
    },
    [clip, selectedKeyframes],
  )

  /** Live camera edit: mutate the keyframe in place (the engine is handed the
   *  same array, so the viewport follows the drag) and repaint. The undoable
   *  commit lands once, on mouse-up, like every other drag here. */
  const onMoveCameraKeyframe = useCallback(
    (kfRef: CameraKeyframe, channelKey: string, toFrame: number, dv: number) => {
      const ch = CAMERA_CHANNELS.find((c) => c.key === channelKey)
      if (!ch) return
      // Identity first, then the frame it describes — a ref captured before an
      // undo points at a keyframe that is on screen but no longer in the track.
      const kf = cameraTrack.includes(kfRef) ? kfRef : cameraTrack.find((k) => k.frame === kfRef.frame)
      if (!kf) return
      const clamped = Math.max(0, toFrame)
      const fromFrame = kf.frame
      if (clamped !== fromFrame) kf.frame = clamped
      if (dv) ch.set(kf, ch.get(kf) + dv)
      for (const sk of selectedKeyframes) {
        if (sk.channel === channelKey && sk.frame === fromFrame) (sk as { frame: number }).frame = clamped
      }
      dragTouchedRef.current = true
      dragRedrawRef.current?.()
    },
    [cameraTrack, selectedKeyframes],
  )

  const onEndKeyframeDrag = useCallback(() => {
    if (!dragTouchedRef.current) return
    dragTouchedRef.current = false
    // Single commit for the whole drag — this is what lands in undo/redo and
    // triggers the engine reupload via EngineBridge.
    if (isCameraTab(tab)) {
      // Sorting happens inside commitCamera — a drag can carry a keyframe past
      // its neighbour, and the sampler binary-searches.
      commitCamera((t) => [...t])
    } else {
      commit((c) =>
        c ? { ...c, boneTracks: new Map(c.boneTracks), morphTracks: new Map(c.morphTracks) } : null,
      )
    }
    // Notify selection subscribers with a new array reference (entries were
    // already mutated in place during the drag).
    setSelectedKeyframes((prev) => [...prev])
  }, [commit, commitCamera, tab, setSelectedKeyframes])

  return (
    <div className="flex h-full w-full select-none flex-col" style={{ fontFamily: FONT() }}>
      {/* Toolbar — compact controls + channel tabs; axis hues stay exact via inline `t.color` when set */}
      <div className="flex h-[26px] shrink-0 flex-nowrap items-center gap-0.5 overflow-hidden border-b border-line bg-background px-1.5">
        {/* Where you are, before anything about where you are pointing. */}
        {(
          [
            { key: "arrange" as const, label: t.arrange.arrange, title: t.arrange.arrangeTitle },
            { key: "keys" as const, label: t.arrange.keys, title: t.arrange.keysTitle },
          ]
        ).map((m) => (
          <Button
            key={m.key}
            type="button"
            variant="ghost"
            size="sm"
            title={m.title}
            onClick={() => setMode(m.key)}
            className={cn(
              "h-5 shrink-0 rounded-md px-1.5 font-mono text-[11px] transition-none focus-visible:ring-0",
              mode === m.key
                ? "bg-foreground/90 text-background hover:bg-foreground hover:text-background dark:hover:bg-foreground"
                : "text-muted-foreground opacity-65 hover:bg-transparent hover:opacity-100 dark:hover:bg-transparent",
            )}
          >
            {m.label}
          </Button>
        ))}
        <div className="mx-0.5 h-3.5 w-px shrink-0 bg-line" />
        {/* Fixed square + Lucide icons — avoids uneven unicode box and mixed h-5 / h-[22px] misalignment */}
        {(
          [
            {
              key: "first",
              el: <ChevronsLeft className="size-3.5" strokeWidth={1.75} />,
              onClick: () => setCurrentFrame(0),
            },
            {
              key: "prev",
              el: <ChevronLeft className="size-3.5" strokeWidth={1.75} />,
              onClick: () => setCurrentFrame((p) => Math.max(0, Math.round(typeof p === "number" ? p : 0) - 1)),
            },
          ] as const
        ).map(({ key, el, onClick }) => (
          <Button
            key={key}
            type="button"
            variant="ghost"
            size="sm"
            className={cn(
              "flex size-5 shrink-0 items-center justify-center overflow-hidden p-0 text-muted-foreground",
              "hover:bg-transparent dark:hover:bg-transparent",
              "active:bg-muted/50",
              "focus-visible:outline-none focus-visible:ring-0",
            )}
            onClick={onClick}
          >
            {el}
          </Button>
        ))}
        <Button
          type="button"
          variant="secondary"
          size="sm"
          className={cn(
            "flex size-5 shrink-0 items-center justify-center overflow-hidden p-0",
            "focus-visible:outline-none focus-visible:ring-0",
            "bg-transparent"
          )}
          onClick={() => setPlaying((p) => !p)}
        >
          {playing ? (
            <Pause className="size-3.5 fill-current" strokeWidth={1.5} />
          ) : (
            <Play className="size-3.5 fill-current" strokeWidth={1.5} />
          )}
        </Button>
        {(
          [
            {
              key: "next",
              el: <ChevronRight className="size-3.5" strokeWidth={1.75} />,
              onClick: () => setCurrentFrame((p) => Math.min(fc, Math.round(typeof p === "number" ? p : 0) + 1)),
            },
            {
              key: "last",
              el: <ChevronsRight className="size-3.5" strokeWidth={1.75} />,
              onClick: () => setCurrentFrame(fc),
            },
          ] as const
        ).map(({ key, el, onClick }) => (
          <Button
            key={key}
            type="button"
            variant="ghost"
            size="sm"
            className={cn(
              "flex size-5 shrink-0 items-center justify-center overflow-hidden p-0 text-muted-foreground",
              "hover:bg-transparent dark:hover:bg-transparent",
              "active:bg-muted/50",
              "focus-visible:outline-none focus-visible:ring-0",
            )}
            onClick={onClick}
          >
            {el}
          </Button>
        ))}
        <TransportFrameSlider
          frameCount={fc}
          value={currentFrame}
          thumbRef={thumbElRef}
          label={t.timeline.scrub}
          markers={markers}
          onChange={(f) => {
            setPlaying(false)
            setCurrentFrame(f)
          }}
        />
        <div className="mx-0.5 flex min-w-0 items-center gap-0.5 whitespace-nowrap rounded-chip border border-line bg-surface-raised px-1 py-px font-mono text-[10px] tabular-nums text-muted-foreground">
          <span>F</span>
          <input
            type="text"
            inputMode="numeric"
            ref={frameFieldRef}
            aria-label={t.timeline.currentFrame}
            disabled={!clip}
            value={frameDraft ?? padFrame4(currentFrame)}
            onFocus={() => setFrameDraft(padFrame4(currentFrame))}
            onChange={(e) => setFrameDraft(e.target.value)}
            onBlur={() => {
              const raw = frameDraft ?? ""
              setFrameDraft(null)
              const v = parseInt(raw.replace(/\s/g, ""), 10)
              if (!Number.isFinite(v) || !clip) return
              setPlaying(false)
              setCurrentFrame(Math.max(0, Math.min(fc, v)))
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") (e.target as HTMLInputElement).blur()
            }}
            className={cn(
              "h-4 w-8 min-w-0 rounded border border-transparent bg-transparent px-0.5 text-right text-[10px] tabular-nums outline-none",
              "focus-visible:border-ring focus-visible:ring-1 focus-visible:ring-ring/30",
              !clip && "pointer-events-none opacity-40",
            )}
          />
          <span className="opacity-40">/</span>
          <input
            type="text"
            inputMode="numeric"
            aria-label={t.timeline.endFrame}
            disabled={!clip}
            value={endDraft ?? padFrame4(fc)}
            onFocus={() => setEndDraft(padFrame4(fc))}
            onChange={(e) => setEndDraft(e.target.value)}
            onBlur={() => {
              const raw = endDraft ?? ""
              setEndDraft(null)
              const v = parseInt(raw.replace(/\s/g, ""), 10)
              if (!Number.isFinite(v) || !clip) return
              commit({ ...clip, frameCount: v })
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") (e.target as HTMLInputElement).blur()
            }}
            className={cn(
              "h-4 w-8 min-w-0 rounded border border-transparent bg-transparent px-0.5 text-right text-[10px] tabular-nums outline-none",
              "focus-visible:border-ring focus-visible:ring-1 focus-visible:ring-ring/30",
              !clip && "pointer-events-none opacity-40",
            )}
          />
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          aria-label={t.timeline.marker}
          title={t.timeline.marker}
          aria-pressed={onMarker}
          onClick={() => setMarkers((list) => toggleMarker(list, markerAt))}
          className="flex size-5 shrink-0 items-center justify-center p-0 text-muted-foreground hover:bg-transparent hover:text-foreground focus-visible:ring-0 dark:hover:bg-transparent"
        >
          <Flag className={cn("size-3", onMarker && "fill-marker text-marker")} strokeWidth={1.75} />
        </Button>
        <div className="mx-0.5 h-3.5 w-px shrink-0 bg-line" />
        {arranging ? (
          <>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              title={t.arrange.splitTitle}
              onClick={splitAtPlayhead}
              className="h-5 shrink-0 gap-1 rounded-md px-1.5 font-mono text-[11px] text-muted-foreground hover:bg-transparent hover:text-foreground dark:hover:bg-transparent"
            >
              <Scissors className="size-3" />
              {t.arrange.split}
            </Button>
            {(
              [
                { key: "copy", label: t.arrange.copy, run: copyPlacements, needsSelection: true },
                { key: "cut", label: t.arrange.cut, run: cutPlacements, needsSelection: true },
                { key: "paste", label: t.arrange.paste, run: pastePlacements, needsSelection: false },
              ] as const
            ).map((op) => (
              <Button
                key={op.key}
                type="button"
                variant="ghost"
                size="sm"
                disabled={op.needsSelection && selectedPlacementIds.length === 0}
                onClick={op.run}
                className="h-5 shrink-0 rounded-md px-1.5 font-mono text-[11px] text-muted-foreground hover:bg-transparent hover:text-foreground dark:hover:bg-transparent"
              >
                {op.label}
              </Button>
            ))}
            <div className="mx-0.5 h-3.5 w-px shrink-0 bg-line" />
          </>
        ) : null}
        {/* Channel tabs */}
        {!arranging && visibleTabs.map((tabDef) => {
          if (tabDef.sep)
            return <div key={tabDef.key} className="mx-px h-3.5 w-px shrink-0 bg-line" />
          const active = tab === tabDef.key
          return (
            <Button
              type="button"
              key={tabDef.key}
              variant="ghost"
              size="sm"
              onClick={() => setTab(tabDef.key)}
              className={cn(
                "h-5 max-h-5 min-h-5 shrink-0 overflow-hidden rounded-md px-1.5 font-mono text-[11px]",
                "focus-visible:outline-none focus-visible:ring-0",
                // The Button base ships `transition-all`, which fades the fill
                // in over ~150ms. That was invisible while the active chip was
                // barely a shade off the toolbar; against a solid fill it reads
                // as the highlight lagging the click. A tab is a statement of
                // where you are, not an animation — it should land at once.
                "transition-none",
                // The ghost variant ships `hover:text-accent-foreground` and
                // `dark:hover:bg-accent/50`, both of which out-specify a plain
                // `text-*`/`bg-*` here — so the tab you just clicked kept
                // showing HOVER styling (dark fill, light text) for as long as
                // the pointer stayed on it, which looked like the highlight
                // never arrived. An active tab has nothing to advertise on
                // hover: it is already where you are. So its hover state is
                // pinned to its active state, dark: variant included.
                active
                  ? tabDef.color
                    ? "text-[#0f0f12] hover:text-[#0f0f12] hover:opacity-90 dark:hover:bg-transparent"
                    // The aggregate tabs (All Rot / All Trans / All Tgt) and
                    // Weight carry no hue of their own, so they cannot use the
                    // solid-fill treatment the axis tabs get from `t.color`.
                    // bg-secondary is barely a shade off the toolbar and read
                    // as inactive; a solid light chip gives them the same
                    // weight as a coloured one without claiming a hue that
                    // belongs to a channel.
                    : "bg-foreground/90 text-background hover:bg-foreground hover:text-background dark:hover:bg-foreground"
                  : "opacity-65 hover:opacity-100 hover:bg-transparent dark:hover:bg-transparent active:bg-muted/50",
                !active && !tabDef.color && "text-muted-foreground",
              )}
              style={
                active && tabDef.color
                  ? { backgroundColor: tabDef.color }
                  : !active && tabDef.color
                    ? { color: tabDef.color }
                    : undefined
              }
            >
              {tabLabel(t, tabDef.label)}
            </Button>
          )
        })}
        <div className="min-w-0 flex-1" />
        <span className="shrink-0 px-1 text-[11px] uppercase tracking-wide text-muted-foreground">{t.timeline.time}</span>
        <ZoomRuler min={minPxPerFrame} max={MAX_PX} value={pxPerFrame} onChange={zoomTo} labels={t.timeline} />
        {!arranging ? (
          <>
            <span className="shrink-0 px-1 pl-2 text-[11px] uppercase tracking-wide text-muted-foreground">
              {t.timeline.value}
            </span>
            <ZoomRuler min={Y_ZOOM_MIN} max={Y_ZOOM_MAX} value={yZoom} onChange={setYZoom} labels={t.timeline} />
          </>
        ) : null}
      </div>
      {/* Canvas */}
      <div ref={timelineAreaRef} className="relative" style={{ flex: 1, minHeight: 0 }}>
        {editing && (
          <Popover open onOpenChange={(o) => !o && setEditingMarker(null)}>
            <PopoverAnchor asChild>
              <div
                aria-hidden
                className="pointer-events-none absolute size-0"
                style={{
                  left: (arranging ? ARRANGE_LABEL_W : LABEL_W) - scrollX + editing.frame * pxPerFrame,
                  top: RULER_H,
                }}
              />
            </PopoverAnchor>
            <PopoverContent side="bottom" align="start" className="flex items-center gap-1.5 p-1.5">
              <MarkerEditor
                key={editing.frame}
                marker={editing}
                labels={t.timeline}
                onName={(name) =>
                  setMarkers((list) => list.map((m) => (m.frame === editing.frame ? { frame: m.frame, name } : m)))
                }
                onDelete={() => {
                  setMarkers((list) => list.filter((m) => m.frame !== editing.frame))
                  setEditingMarker(null)
                }}
                onDone={() => setEditingMarker(null)}
              />
            </PopoverContent>
          </Popover>
        )}
        {arranging ? (
          <ArrangeView
            pxPerFrame={pxPerFrame}
            scrollX={scrollX}
            labelWidth={ARRANGE_LABEL_W}
            frameCount={fc}
            markers={markers}
            onPickMarker={pickMarker}
            playheadRef={arrangePlayheadRef}
            onEditPlacement={(id) => {
              setActivePlacement(id)
              setMode("keys")
            }}
          />
        ) : clip ? (
          <TimelineCanvas
            labels={t.timeline}
            offset={activeOffset}
            clip={clip}
            pxPerFrame={pxPerFrame}
            yZoom={yZoom}
            scrollX={scrollX}
            currentFrame={currentFrame}
            selectedBone={selectedBone}
            selectedMorph={selectedMorph}
            cameraTrack={cameraTrack}
            frameCount={fc}
            audioPeaks={audioPeaks}
            audioDuration={audioDuration}
            visibleBones={visibleBones}
            selectedKeyframes={selectedKeyframes}
            tab={tab}
            onSetCurrentFrame={(f) => {
              setPlaying(false)
              setCurrentFrame(f)
            }}
            onSelectKeyframe={onSelectKeyframe}
            onClearSelection={clearSelection}
            onMoveDopeKeyframe={onMoveDopeKeyframe}
            onMoveDopeColumns={onMoveDopeColumns}
            onMarqueeSelect={onMarqueeSelect}
            onMarqueeSelectCurve={onMarqueeSelectCurve}
            onMoveCurveSelection={onMoveCurveSelection}
            onMoveCurveKeyframe={onMoveCurveKeyframe}
            onMoveMorphKeyframe={onMoveMorphKeyframe}
            onMoveCameraKeyframe={onMoveCameraKeyframe}
            onEndKeyframeDrag={onEndKeyframeDrag}
            onDeleteSelectedKeyframes={onDeleteSelectedKeyframes}
            onCopySelectedKeyframes={onCopySelectedKeyframes}
            onCutSelectedKeyframes={onCutSelectedKeyframes}
            onPasteAtPlayhead={onPasteAtPlayhead}
            playheadDrawRef={innerDrawRef}
            dragRedrawRef={dragRedrawRef}
            markers={markers}
            onPickMarker={pickMarker}
          />
        ) : (
          <div
            style={{
              height: "100%",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: C.label,
              fontSize: 11,
              background: C.curveBg,
            }}
          >
            {t.timeline.empty}
          </div>
        )}
      </div>
    </div>
  )
}
