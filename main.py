import os
import re
import io
import uuid
import tempfile
import subprocess
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse

import base64
from html import escape

app = FastAPI(title="Logo Sheet Layout API (Vector-preserving)")

# Utility: inches <-> px
def inches_to_px(inches: float, dpi: int) -> int:
    return int(round(inches * dpi))

# Utility: render SVG -> PNG using Inkscape (raster path)
def render_svg_to_cv2_inkscape(svg_bytes: bytes, width_px: int, height_px: int) -> np.ndarray:
    """
    Use Inkscape CLI to render SVG bytes to a PNG, then read into OpenCV (BGRA).
    Requires INKSCAPE_BIN on PATH or set via env INKSCAPE_BIN.
    """
    INKSCAPE_BIN = os.getenv("INKSCAPE_BIN", "inkscape")

    with tempfile.TemporaryDirectory() as tmpdir:
        svg_path = os.path.join(tmpdir, "input.svg")
        png_path = os.path.join(tmpdir, "output.png")

        with open(svg_path, "wb") as f:
            f.write(svg_bytes)

        cmd = [
            INKSCAPE_BIN,
            svg_path,
            f"--export-filename={png_path}",
            f"--export-width={width_px}",
            f"--export-height={height_px}",
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            raise RuntimeError("Inkscape executable not found. Install Inkscape or set INKSCAPE_BIN env var.")
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode(errors="ignore") if e.stderr is not None else str(e)
            raise RuntimeError(f"Inkscape failed: {stderr}")

        # read back into opencv
        png_data = np.fromfile(png_path, dtype=np.uint8)
        img = cv2.imdecode(png_data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError("Failed to decode PNG exported by Inkscape.")

        if img.ndim == 2:
            # grayscale -> convert to BGRA
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)

        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

        return img

# MaxRects-style packing (advanced)
@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int

def _split_free_rectangles(free_rects: List[Rect], used: Rect) -> List[Rect]:
    """Split free rectangles by subtracting the used rectangle (MaxRects splitting)."""
    new_free: List[Rect] = []

    for fr in free_rects:
        # no intersection?
        if used.x >= fr.x + fr.w or used.x + used.w <= fr.x or used.y >= fr.y + fr.h or used.y + used.h <= fr.y:
            new_free.append(fr)
            continue

        # left
        if used.x > fr.x:
            new_free.append(Rect(fr.x, fr.y, used.x - fr.x, fr.h))
        # right
        if used.x + used.w < fr.x + fr.w:
            new_free.append(Rect(used.x + used.w, fr.y, fr.x + fr.w - (used.x + used.w), fr.h))
        # top
        if used.y > fr.y:
            nx = max(fr.x, used.x)
            nw = min(fr.x + fr.w, used.x + used.w) - nx
            if nw > 0:
                new_free.append(Rect(nx, fr.y, nw, used.y - fr.y))
        # bottom
        if used.y + used.h < fr.y + fr.h:
            nx = max(fr.x, used.x)
            nw = min(fr.x + fr.w, used.x + used.w) - nx
            if nw > 0:
                new_free.append(Rect(nx, used.y + used.h, nw, fr.y + fr.h - (used.y + used.h)))

    # prune contained & degenerate
    pruned: List[Rect] = []
    for i, r in enumerate(new_free):
        if r.w <= 0 or r.h <= 0:
            continue
        contained = False
        for j, r2 in enumerate(new_free):
            if i == j:
                continue
            if r.x >= r2.x and r.y >= r2.y and r.x + r.w <= r2.x + r2.w and r.y + r.h <= r2.y + r2.h:
                contained = True
                break
        if not contained:
            pruned.append(r)
    return pruned

def pack_rectangles_with_rotation(rects: List[Dict[str, Any]], sheet_width_px: int, padding_px: int) -> Tuple[List[Dict[str, Any]], int]:
    """
    Advanced MaxRects-style packing with rotation and multiple strategies.
    Returns (placements, sheet_height_px).
    Each placement: dict with keys x, y, rect_w, rect_h, logo_w, logo_h, logo_id, rotated
    """
    # Estimate a sufficiently large bin height
    est_height = sum(max(r["base_w"], r["base_h"]) + 2 * padding_px for r in rects)
    bin_h = max(est_height, 1)

    indexed = list(enumerate(rects))

    def pack_single_order(indexed_rects: List[tuple]) -> Tuple[Optional[List[Dict[str, Any]]], Optional[int]]:
        free_rects: List[Rect] = [Rect(0, 0, sheet_width_px, bin_h)]
        placements: List[Dict[str, Any]] = []

        for idx, r in indexed_rects:
            base_w = r["base_w"]
            base_h = r["base_h"]
            allow_rot = r["allow_rotate"]
            logo_id = r["logo_id"]

            best_choice = None
            # Try all free rects + orientations
            for fr in free_rects:
                # orientation 0
                w0 = base_w + 2 * padding_px
                h0 = base_h + 2 * padding_px
                if w0 <= fr.w and h0 <= fr.h:
                    used = Rect(fr.x, fr.y, w0, h0)
                    score = (used.y, fr.h - h0, used.x)  # prefer topmost, then less vertical waste, then leftmost
                    if best_choice is None or score < best_choice[0]:
                        best_choice = (score, used, False, base_w, base_h)
                # orientation 1
                if allow_rot:
                    w1 = base_h + 2 * padding_px
                    h1 = base_w + 2 * padding_px
                    if w1 <= fr.w and h1 <= fr.h:
                        used = Rect(fr.x, fr.y, w1, h1)
                        score = (used.y, fr.h - h1, used.x)
                        if best_choice is None or score < best_choice[0]:
                            best_choice = (score, used, True, base_h, base_w)

            if best_choice is None:
                # failed to place this rect with current free_rects
                return None, None

            _, used_rect, rotated, logo_w, logo_h = best_choice

            placements.append({
                "logo_id": logo_id,
                "x": used_rect.x,
                "y": used_rect.y,
                "rect_w": used_rect.w,
                "rect_h": used_rect.h,
                "logo_w": logo_w,
                "logo_h": logo_h,
                "rotated": rotated,
            })

            # update free rects
            free_rects = _split_free_rectangles(free_rects, used_rect)

        # compute actual used height
        sheet_h = max((p["y"] + p["rect_h"]) for p in placements) if placements else 0
        return placements, sheet_h

    strategies = [
        ("area", lambda item: item[1]["base_w"] * item[1]["base_h"]),
        ("max_side", lambda item: max(item[1]["base_w"], item[1]["base_h"])),
        ("height", lambda item: item[1]["base_h"]),
        ("width", lambda item: item[1]["base_w"]),
    ]

    best_layout = None  # (placements, sheet_height, wasted_area, strategy_name)

    for name, key_fn in strategies:
        ordered = sorted(indexed, key=key_fn, reverse=True)
        placements, h = pack_single_order(ordered)
        if placements is None:
            continue
        used_area = sum(p["rect_w"] * p["rect_h"] for p in placements)
        total_area = sheet_width_px * h if h > 0 else 1
        wasted = total_area - used_area
        if best_layout is None:
            best_layout = (placements, h, wasted, name)
        else:
            _, best_h, best_waste, _ = best_layout
            if h < best_h or (h == best_h and wasted < best_waste):
                best_layout = (placements, h, wasted, name)

    if best_layout is None:
        raise ValueError("Failed to pack rectangles with any strategy. Check sheet width and logo sizes.")

    placements, sheet_height_px, wasted, strategy_name = best_layout
    # print("Chosen packing:", strategy_name, "height:", sheet_height_px, "waste:", wasted)
    return placements, sheet_height_px

# Compose raster sheet (PNG)
def compose_sheet(sheet_width_px: int, sheet_height_px: int, placements: List[Dict[str, Any]], logo_images: Dict[str, np.ndarray], padding_px: int) -> np.ndarray:
    sheet = np.full((sheet_height_px, sheet_width_px, 4), 255, dtype=np.uint8)
    rotated_cache: Dict[str, np.ndarray] = {}

    for p in placements:
        logo_id = p["logo_id"]
        rotated = p["rotated"]
        base_img = logo_images[logo_id]
        if rotated:
            cache_key = f"{logo_id}_rot"
            if cache_key not in rotated_cache:
                rotated_cache[cache_key] = cv2.rotate(base_img, cv2.ROTATE_90_CLOCKWISE)
            img = rotated_cache[cache_key]
        else:
            img = base_img

        h, w = img.shape[:2]
        rect_w, rect_h = p["rect_w"], p["rect_h"]
        x_padded, y_padded = p["x"], p["y"]

        # center integer placement
        x = int(x_padded + padding_px + (rect_w - 2 * padding_px - w) // 2)
        y = int(y_padded + padding_px + (rect_h - 2 * padding_px - h) // 2)
        x = max(0, min(x, sheet_width_px - w))
        y = max(0, min(y, sheet_height_px - h))

        roi = sheet[y:y+h, x:x+w]
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        sheet[y:y+h, x:x+w, :3] = (alpha * img[:, :, :3] + (1.0 - alpha) * roi[:, :, :3]).astype(np.uint8)
        sheet[y:y+h, x:x+w, 3] = 255

    return sheet

# SVG wrapper construction (vector output)
# with basic ID-uniquify to avoid conflicts
_svg_root_re = re.compile(r"<\?xml[^>]*\?>", flags=re.I)
_svg_tag_re = re.compile(r"<svg\b([^>]*)>(.*)</svg\s*>", flags=re.I | re.S)
_viewbox_re = re.compile(r'viewBox=["\']([^"\']+)["\']', flags=re.I)
_id_attr_re = re.compile(r'\sid=["\']([^"\']+)["\']')
_url_ref_re = re.compile(r'url\(#([^)]+)\)')
_href_ref_re = re.compile(r'(?:href|xlink:href)=["\']#([^"\']+)["\']')

def _extract_svg_inner(svg_text: str) -> Tuple[str, Optional[str]]:
    t = _svg_root_re.sub("", svg_text).strip()
    m = _svg_tag_re.search(t)
    if not m:
        return t, None
    attrs = m.group(1)
    inner = m.group(2)
    vb_m = _viewbox_re.search(attrs)
    vb = vb_m.group(1) if vb_m else None
    return inner, vb

def _uniquify_ids(svg_text: str, prefix: str) -> str:
    """
    Add prefix to all id="..." attributes and update references url(#id) and href="#id".
    This is a pragmatic approach — not perfect for every edge-case but works well for logos.
    """
    # collect ids
    ids = set(m.group(1) for m in _id_attr_re.finditer(svg_text))
    if not ids:
        return svg_text

    new_svg = svg_text
    for idv in ids:
        new_id = f"{prefix}_{idv}"
        # replace id="old"
        new_svg = re.sub(r'(\sid=["\'])' + re.escape(idv) + r'(["\'])', r'\1' + new_id + r'\2', new_svg)
        # replace url(#old)
        new_svg = re.sub(r'url\(#' + re.escape(idv) + r'\)', 'url(#' + new_id + ')', new_svg)
        # replace href="#old" and xlink:href="#old"
        new_svg = re.sub(r'(href=["\'])#' + re.escape(idv) + r'(["\'])', r'\1#' + new_id + r'\2', new_svg)
        new_svg = re.sub(r'(xlink:href=["\'])#' + re.escape(idv) + r'(["\'])', r'\1#' + new_id + r'\2', new_svg)
    return new_svg

def build_wrapper_svg(placements: List[Dict[str, Any]],
                      svg_texts: Dict[str, str],
                      sheet_width_px: int,
                      sheet_height_px: int,
                      padding_px: int) -> str:
    """
    Build wrapper SVG embedding each source SVG as a data:image/svg+xml;base64,... <image>.
    placements: list of dicts with x,y,logo_w,logo_h,logo_id,rotated
    svg_texts: original svg source strings keyed by logo_id
    Returns full wrapper SVG string.
    """
    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_width_px}" height="{sheet_height_px}" '
        f'viewBox="0 0 {sheet_width_px} {sheet_height_px}">'
    )
    parts.append('<rect width="100%" height="100%" fill="white"/>')

    for p in placements:
        lid = p["logo_id"]
        x = int(p["x"])
        y = int(p["y"])
        logo_w = int(p["logo_w"])
        logo_h = int(p["logo_h"])
        rotated = bool(p.get("rotated", False))

        original_svg = svg_texts.get(lid, "")
        if not original_svg:
            continue

        # Create a safe base64 data URI of the original SVG bytes (preserve vector)
        svg_bytes = original_svg.encode("utf-8")
        b64 = base64.b64encode(svg_bytes).decode("ascii")
        data_uri = f"data:image/svg+xml;base64,{b64}"

        # For rotation, we rotate the <image> about the top-left placement point.
        # To rotate 90° clockwise and keep the boxed area correct:
        #  - translate to (x,y), rotate(90), then translate(0, -logo_w) so the image fits.
        if rotated:
            # place an <image> of width=logo_h (since rotated) and height=logo_w
            # Transform: translate(x,y) rotate(90) translate(0, -logo_w)
            transform = f'translate({x},{y}) rotate(90) translate(0,{-logo_w})'
            w_attr = logo_h
            h_attr = logo_w
            # image x,y inside group becomes 0,0
            parts.append(f'<g transform="{transform}">')
            parts.append(
                f'<image x="0" y="0" width="{w_attr}" height="{h_attr}" href="{data_uri}" preserveAspectRatio="xMidYMid meet" />'
            )
            parts.append('</g>')
        else:
            # no rotation. place image at x,y with width=logo_w height=logo_h
            parts.append(
                f'<image x="{x}" y="{y}" width="{logo_w}" height="{logo_h}" href="{data_uri}" preserveAspectRatio="xMidYMid meet" />'
            )

    parts.append('</svg>')
    return "\n".join(parts)

# -----------------------------
# Endpoint: layout-simple (vector-preserving default)
# -----------------------------
@app.post("/layout-simple", response_class=FileResponse)
async def create_layout_simple(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(..., description="Upload one or more SVG logo files"),
    counts: str = Form(..., description="Comma-separated counts, e.g. '10,15'"),
    widths_in: str = Form(..., description="Comma-separated widths in inches, e.g. '5,7'"),
    heights_in: str = Form(..., description="Comma-separated heights in inches, e.g. '3,5'"),
    dpi: int = Form(300, description="Print DPI (pixels per inch)"),
    sheet_width_in: float = Form(22.5, description="Sheet width in inches"),
    padding_in: float = Form(0.1, description="Padding (in inches) around each logo"),
    allow_rotate_all: bool = Form(True, description="Allow rotating logos 90° to save space"),
    output_format: str = Form("pdf", description="Output format: 'pdf' (vector) or 'png' (raster)"),
):
    """
    Simple endpoint:
    - Upload SVG files
    - counts, widths_in, heights_in are comma-separated strings in same order as files
    - output_format: 'pdf' (vector, default) or 'png' (raster)
    """
    # parse inputs
    try:
        counts_list = [int(x.strip()) for x in counts.split(",") if x.strip()]
        widths_list = [float(x.strip()) for x in widths_in.split(",") if x.strip()]
        heights_list = [float(x.strip()) for x in heights_in.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="Failed to parse counts/widths/heights. Use comma-separated numbers like '10,15'.")

    n = len(files)
    if not (len(counts_list) == len(widths_list) == len(heights_list) == n):
        raise HTTPException(status_code=400, detail=f"files, counts, widths_in, heights_in must have the same number of items. Got {n} files, {len(counts_list)} counts, {len(widths_list)} widths, {len(heights_list)} heights.")

    if n == 0:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    sheet_width_px = inches_to_px(sheet_width_in, dpi)
    padding_px = inches_to_px(padding_in, dpi)

    rects_for_packing: List[Dict[str, Any]] = []
    svg_texts: Dict[str, str] = {}
    logo_images: Dict[str, np.ndarray] = {}

    # collect metadata and (optionally) rasterize logos for PNG mode
    for idx, file in enumerate(files):
        logo_id = str(idx)
        count = counts_list[idx]
        width_in_val = widths_list[idx]
        height_in_val = heights_list[idx]

        if count <= 0 or width_in_val <= 0 or height_in_val <= 0:
            raise HTTPException(status_code=400, detail=f"Invalid count/size for logo index {idx} (file {file.filename}).")

        svg_bytes = await file.read()
        try:
            svg_text = svg_bytes.decode("utf-8")
        except UnicodeDecodeError:
            svg_text = svg_bytes.decode("latin-1", errors="ignore")

        svg_texts[logo_id] = svg_text

        base_w = inches_to_px(width_in_val, dpi)
        base_h = inches_to_px(height_in_val, dpi)

        if output_format.lower() == "png":
            try:
                img = render_svg_to_cv2_inkscape(svg_bytes, base_w, base_h)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to rasterize SVG '{file.filename}': {e}")
            logo_images[logo_id] = img

        for _ in range(count):
            rects_for_packing.append({
                "logo_id": logo_id,
                "base_w": base_w,
                "base_h": base_h,
                "allow_rotate": allow_rotate_all,
            })

    if not rects_for_packing:
        raise HTTPException(status_code=400, detail="No logos to pack.")

    # pack
    try:
        placements, sheet_height_px = pack_rectangles_with_rotation(rects_for_packing, sheet_width_px, padding_px)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # PNG path (raster)
    if output_format.lower() == "png":
        sheet_img = compose_sheet(sheet_width_px, sheet_height_px, placements, logo_images, padding_px)
        success, buffer = cv2.imencode(".png", sheet_img)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to encode final PNG.")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        tmp.write(buffer.tobytes())
        tmp.flush()
        tmp_path = tmp.name
        tmp.close()
        # schedule cleanup
        background_tasks.add_task(lambda p: (os.path.exists(p) and os.unlink(p)), tmp_path)
        return FileResponse(tmp_path, media_type="image/png", filename="layout.png")

    # PDF path (vector)
    wrapper_svg = build_wrapper_svg(placements, svg_texts, sheet_width_px, sheet_height_px, padding_px)
    tmp_svg = tempfile.NamedTemporaryFile(delete=False, suffix=".svg", mode="w", encoding="utf-8")
    tmp_svg.write(wrapper_svg)
    tmp_svg.flush()
    tmp_svg_path = tmp_svg.name
    tmp_svg.close()

    tmp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp_pdf_path = tmp_pdf.name
    tmp_pdf.close()

    INKSCAPE_BIN = os.getenv("INKSCAPE_BIN", "inkscape")
    try:
        cmd = [INKSCAPE_BIN, tmp_svg_path, f"--export-filename={tmp_pdf_path}"]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        try:
            os.unlink(tmp_svg_path)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="Inkscape not found. Set INKSCAPE_BIN or install inkscape on PATH.")
    except subprocess.CalledProcessError as e:
        stderr = e.stderr.decode(errors="ignore") if e.stderr is not None else str(e)
        try:
            os.unlink(tmp_svg_path)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Inkscape export failed: {stderr}")

    # cleanup svg wrapper and schedule PDF removal after response
    try:
        os.unlink(tmp_svg_path)
    except Exception:
        pass

    background_tasks.add_task(lambda p: (os.path.exists(p) and os.unlink(p)), tmp_pdf_path)
    return FileResponse(tmp_pdf_path, media_type="application/pdf", filename="layout.pdf")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
