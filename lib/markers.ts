// Markers: frames picked out to come back to, each with an optional name.
//
// They sit on the ARRANGEMENT's axis, so one marker is the same frame in the
// Keys view, the Arrange view and the scrub bar, and a line down every row of
// each. `M` toggles one at the playhead.

export type Marker = { frame: number; name?: string }

/** The markers' yellow (yellow-400), one colour on every row. */
export const MARKER_COLOR = "oklch(85.2% 0.199 91.936)"
/** The words on a marker's tag. */
export const MARKER_TEXT = "#0f0f12"

/** Markers as stored: whole frames, sorted, one per frame, a name only when it
 *  has text. */
export function markersFrom(v: unknown): Marker[] {
  if (!Array.isArray(v)) return []
  const byFrame = new Map<number, Marker>()
  for (const m of v) {
    const f = (m as Marker | null)?.frame
    if (typeof f !== "number" || !Number.isFinite(f) || f < 0) continue
    const frame = Math.round(f)
    const raw = (m as Marker).name
    const name = typeof raw === "string" ? raw.trim() : ""
    byFrame.set(frame, name ? { frame, name } : { frame })
  }
  return [...byFrame.values()].sort((a, b) => a.frame - b.frame)
}

/** Mark `frame`, or unmark it when it already is. */
export function toggleMarker(markers: readonly Marker[], frame: number): Marker[] {
  const at = Math.round(frame)
  return markers.some((m) => m.frame === at)
    ? markers.filter((m) => m.frame !== at)
    : markersFrom([...markers, { frame: at }])
}

/** The marker before or after `frame`, for stepping between them. */
export function neighbourMarker(markers: readonly Marker[], frame: number, direction: -1 | 1): Marker | null {
  const at = Math.round(frame)
  if (direction < 0) return [...markers].reverse().find((m) => m.frame < at) ?? null
  return markers.find((m) => m.frame > at) ?? null
}
