from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.responses import FileResponse
import io
import cv2
import numpy as np
import subprocess
import tempfile
import os
from typing import List, Dict, Any

app = FastAPI(title="Logo Sheet Layout API (Simple Form)")



# Utility functions

def inches_to_px(inches: float, dpi: int) -> int:
    return int(round(inches * dpi))


def render_svg_to_cv2_inkscape(svg_bytes: bytes, width_px: int, height_px: int) -> np.ndarray:
    """
    Convert SVG bytes to an RGBA OpenCV image at given pixel dimensions using Inkscape CLI.
    Requires `inkscape` to be available on PATH.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        svg_path = os.path.join(tmpdir, "input.svg")
        png_path = os.path.join(tmpdir, "output.png")

        # Write SVG
        with open(svg_path, "wb") as f:
            f.write(svg_bytes)

        # Inkscape v1.x CLI
        cmd = [
            "inkscape",
            svg_path,
            f"--export-filename={png_path}",
            f"--export-width={width_px}",
            f"--export-height={height_px}",
        ]

        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Inkscape failed: {e.stderr.decode(errors='ignore')}")

        # Load PNG with OpenCV
        png_data = np.fromfile(png_path, dtype=np.uint8)
        img = cv2.imdecode(png_data, cv2.IMREAD_UNCHANGED)

        if img is None:
            raise RuntimeError("Failed to decode PNG exported by Inkscape.")

        # Ensure 4 channels (BGRA)
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

        return img


# Packing with rotation (shelf-based)

def pack_rectangles_with_rotation(
    rects: List[Dict[str, Any]],
    sheet_width_px: int,
    padding_px: int,
) -> (List[Dict[str, Any]], int):
    """
    Improved packing:
    - Uses the same shelf-based algorithm with rotation.
    - But tries multiple sort orders (by max side, area, height, width).
    - Picks the layout with minimal sheet height, then minimal wasted area.
    """

    def pack_single_order(rects_ordered: List[Dict[str, Any]]) -> (List[Dict[str, Any]], int):
        placements: List[Dict[str, Any]] = []
        current_x = 0
        current_y = 0
        row_height = 0

        for r in rects_ordered:
            base_w = r["base_w"]
            base_h = r["base_h"]
            allow_rotate = r["allow_rotate"]
            logo_id = r["logo_id"]

            def orientation_options_at(x_start: int):
                options = []
                # orientation 0: no rotation
                w0 = base_w + 2 * padding_px
                h0 = base_h + 2 * padding_px
                if x_start + w0 <= sheet_width_px:
                    leftover = sheet_width_px - (x_start + w0)
                    options.append((0, w0, h0, leftover))

                # orientation 1: rotated 90 degrees
                if allow_rotate:
                    w1 = base_h + 2 * padding_px
                    h1 = base_w + 2 * padding_px
                    if x_start + w1 <= sheet_width_px:
                        leftover = sheet_width_px - (x_start + w1)
                        options.append((1, w1, h1, leftover))

                return options

            # Try to place in current row
            options_current_row = orientation_options_at(current_x)

            if options_current_row:
                options_current_row.sort(key=lambda x: (x[3], x[2]))  # leftover, then height
                orientation, rect_w, rect_h, _ = options_current_row[0]

                if orientation == 0:
                    logo_w, logo_h = base_w, base_h
                else:
                    logo_w, logo_h = base_h, base_w

                placements.append(
                    {
                        "logo_id": logo_id,
                        "x": current_x,
                        "y": current_y,
                        "rect_w": rect_w,
                        "rect_h": rect_h,
                        "logo_w": logo_w,
                        "logo_h": logo_h,
                        "rotated": (orientation == 1),
                    }
                )

                current_x += rect_w
                row_height = max(row_height, rect_h)
                continue

            # Start new row
            current_y += row_height
            current_x = 0
            row_height = 0

            options_new_row = orientation_options_at(current_x)
            if not options_new_row:
                # Even on an empty row it doesn't fit → impossible with this sheet width
                raise ValueError(
                    f"Logo (id={logo_id}) is wider than the sheet width. "
                    "Try reducing logo size or increasing sheet width."
                )

            options_new_row.sort(key=lambda x: (x[3], x[2]))
            orientation, rect_w, rect_h, _ = options_new_row[0]

            if orientation == 0:
                logo_w, logo_h = base_w, base_h
            else:
                logo_w, logo_h = base_h, base_w

            placements.append(
                {
                    "logo_id": logo_id,
                    "x": current_x,
                    "y": current_y,
                    "rect_w": rect_w,
                    "rect_h": rect_h,
                    "logo_w": logo_w,
                    "logo_h": logo_h,
                    "rotated": (orientation == 1),
                }
            )

            current_x += rect_w
            row_height = max(row_height, rect_h)

        sheet_height_px = current_y + row_height
        return placements, sheet_height_px

    # Different sort orders to try
    strategies = [
        ("max_side", lambda r: max(r["base_w"], r["base_h"])),
        ("area",     lambda r: r["base_w"] * r["base_h"]),
        ("height",   lambda r: r["base_h"]),
        ("width",    lambda r: r["base_w"]),
    ]

    best_result = None  # (sheet_height_px, wasted_area, placements)

    for name, key_fn in strategies:
        rects_sorted = sorted(rects, key=key_fn, reverse=True)

        try:
            placements, sheet_height_px = pack_single_order(rects_sorted)
        except ValueError:
            
            continue

        # Compute how much area is actually used by rectangles
        used_area = sum(p["rect_w"] * p["rect_h"] for p in placements)
        total_area = sheet_width_px * sheet_height_px
        wasted_area = total_area - used_area

        if best_result is None:
            best_result = (sheet_height_px, wasted_area, placements)
        else:
            best_h, best_waste, _ = best_result
            # Prefer smaller height; if tie, less waste
            if sheet_height_px < best_h or (
                sheet_height_px == best_h and wasted_area < best_waste
            ):
                best_result = (sheet_height_px, wasted_area, placements)

    if best_result is None:
        # If we somehow failed every strategy, just raise a generic error
        raise ValueError(
            "Failed to pack rectangles with any strategy. "
            "Check sheet width and logo sizes."
        )

    sheet_height_px, _, best_placements = best_result
    return best_placements, sheet_height_px




# Image composition


def compose_sheet(
    sheet_width_px: int,
    sheet_height_px: int,
    placements: List[Dict[str, Any]],
    logo_images: Dict[str, np.ndarray],
    padding_px: int,
) -> np.ndarray:
    """
    Create the final sheet (RGBA) by placing each logo image according to its placement.
    """
    sheet = np.full((sheet_height_px, sheet_width_px, 4), 255, dtype=np.uint8)

    rotated_cache: Dict[str, np.ndarray] = {}

    for p in placements:
        logo_id = p["logo_id"]
        rotated = p["rotated"]

        base_img = logo_images[logo_id]

        if rotated:
            cache_key = f"{logo_id}_rot"
            if cache_key not in rotated_cache:
                rotated_img = cv2.rotate(base_img, cv2.ROTATE_90_CLOCKWISE)
                rotated_cache[cache_key] = rotated_img
            img = rotated_cache[cache_key]
        else:
            img = base_img

        h, w = img.shape[:2]
        rect_w = p["rect_w"]
        rect_h = p["rect_h"]
        x_padded = p["x"]
        y_padded = p["y"]

        # Center logo inside rect, leaving padding around
        x = x_padded + padding_px + (rect_w - 2 * padding_px - w) // 2
        y = y_padded + padding_px + (rect_h - 2 * padding_px - h) // 2

        x = max(0, min(x, sheet_width_px - w))
        y = max(0, min(y, sheet_height_px - h))

        roi = sheet[y:y+h, x:x+w]

        alpha = img[:, :, 3:4] / 255.0
        sheet[y:y+h, x:x+w, :3] = alpha * img[:, :, :3] + (1.0 - alpha) * roi[:, :, :3]
        sheet[y:y+h, x:x+w, 3] = 255

    return sheet



@app.post("/layout-simple", responses={200: {"content": {"image/png":{}}}})

async def create_layout_simple(
    files: List[UploadFile] = File(..., description="Upload one or more SVG logo files"),
    counts: str = Form(..., description="Comma-separated counts, e.g. '10,15'"),
    widths_in: str = Form(..., description="Comma-separated widths in inches, e.g. '5,7'"),
    heights_in: str = Form(..., description="Comma-separated heights in inches, e.g. '3,5'"),
    dpi: int = Form(300, description="Print DPI (pixels per inch)"),
    sheet_width_in: float = Form(22.5, description="Sheet width in inches"),
    padding_in: float = Form(0.1, description="Padding (in inches) around each logo"),
    allow_rotate_all: bool = Form(True, description="Allow rotating logos 90° to save space"),
):
    """
    Simple endpoint:
    - Upload SVG files
    - Enter comma-separated counts, widths_in, heights_in in the same order as files.
    """

    # print("RAW COUNTS:", repr(counts))
    # print("RAW WIDTHS:", repr(widths_in))
    # print("RAW HEIGHTS:", repr(heights_in))

    # --- Parse comma-separated strings into lists ---
    try:
        counts_list = [int(x.strip()) for x in counts.split(",") if x.strip()]
        widths_list = [float(x.strip()) for x in widths_in.split(",") if x.strip()]
        heights_list = [float(x.strip()) for x in heights_in.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Failed to parse counts/widths/heights. Use comma-separated numbers like '10,15'.",
        )

    n = len(files)
    if not (len(counts_list) == len(widths_list) == len(heights_list) == n):
        raise HTTPException(
            status_code=400,
            detail=(
                "files, counts, widths_in, heights_in must have the same number of items. "
                f"Got {n} files, {len(counts_list)} counts, "
                f"{len(widths_list)} widths, {len(heights_list)} heights."
            ),
        )

    if n == 0:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    sheet_width_px = inches_to_px(sheet_width_in, dpi)
    padding_px = inches_to_px(padding_in, dpi)

    rects_for_packing: List[Dict[str, Any]] = []
    logo_images: Dict[str, np.ndarray] = {}

    # Build rects and render each logo at its base size
    for idx, file in enumerate(files):
        logo_id = str(idx)
        count = counts_list[idx]
        width_in_val = widths_list[idx]
        height_in_val = heights_list[idx]

        if count <= 0 or width_in_val <= 0 or height_in_val <= 0:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid count/size for logo index {idx} (file {file.filename}).",
            )

        svg_bytes = await file.read()

        base_w = inches_to_px(width_in_val, dpi)
        base_h = inches_to_px(height_in_val, dpi)

        try:
            img = render_svg_to_cv2_inkscape(svg_bytes, base_w, base_h)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to render SVG '{file.filename}' with Inkscape: {e}",
            )

        logo_images[logo_id] = img

        for _ in range(count):
            rects_for_packing.append(
                {
                    "logo_id": logo_id,
                    "base_w": base_w,
                    "base_h": base_h,
                    "allow_rotate": allow_rotate_all,
                }
            )

    if not rects_for_packing:
        raise HTTPException(status_code=400, detail="No logos to pack.")

    # Pack
    try:
        placements, sheet_height_px = pack_rectangles_with_rotation(
            rects_for_packing,
            sheet_width_px,
            padding_px,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Compose final
    sheet_img = compose_sheet(
        sheet_width_px,
        sheet_height_px,
        placements,
        logo_images,
        padding_px,
    )

    success, buffer = cv2.imencode(".png", sheet_img)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode final sheet image.")

    # --- Save PNG to temp file and return as FileResponse ---
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    temp.write(buffer.tobytes())
    temp.close()

    return FileResponse(
        temp.name,
        media_type="image/png",
        filename="layout.png"
    )




if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
