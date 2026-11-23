"""Texture-content audit. Resolution lies; a 4096 map baked from a 512 source
carries no more information than the 512 did. These metrics say how much detail
is actually in the pixels."""
import bpy, sys, os
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]

def stats(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    if w == 0:
        return None
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    rgb = px[:, :, :3]
    a = px[:, :, 3]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    # Detail: mean |Laplacian|, scaled to 0-255 so it reads like image noise.
    lap = np.abs(4 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:])
    detail = float(lap.mean()) * 255.0

    # Effective resolution: how much detail survives a 2x downsample+upsample.
    # A genuinely-sharp map loses a lot; an upscaled one loses almost nothing.
    h2, w2 = h // 2 * 2, w // 2 * 2
    small = lum[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
    up = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    resid = float(np.abs(lum[:h2, :w2] - up).mean()) * 255.0

    # Flatness: share of pixels sitting in near-uniform 4x4 neighbourhoods.
    h4, w4 = h // 4 * 4, w // 4 * 4
    blocks = lum[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4)
    spread = blocks.max(axis=(1, 3)) - blocks.min(axis=(1, 3))
    flat = float((spread < 0.02).mean()) * 100.0

    colors = len(np.unique((rgb * 63).astype(np.uint8).reshape(-1, 3), axis=0))
    alpha_used = float((a < 0.99).mean()) * 100.0
    bpy.data.images.remove(img)
    return dict(w=w, h=h, detail=detail, resid=resid, flat=flat, colors=colors, alpha=alpha_used,
                kb=os.path.getsize(path) / 1024)

print(f"{'texture':<40}{'res':>12}{'KB':>8}{'detail':>9}{'sharp':>8}{'flat%':>8}{'colors':>9}{'alpha%':>8}")
print("-" * 102)
for d in argv:
    label = os.path.basename(d.rstrip("/"))
    print(f"## {label}")
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tga")))
    for f in files:
        s = stats(os.path.join(d, f))
        if not s:
            print(f"  {f:<38} <unreadable>")
            continue
        print(f"  {f:<38}{str(s['w'])+'x'+str(s['h']):>12}{s['kb']:>8.0f}{s['detail']:>9.2f}{s['resid']:>8.2f}"
              f"{s['flat']:>8.1f}{s['colors']:>9}{s['alpha']:>8.1f}")
