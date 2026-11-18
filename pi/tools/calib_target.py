"""Printable calibration target for the smart camera calibration ([G], round 4): an A4 chessboard.

    python pi/tools/calib_target.py                 # writes calib_target_A4.png and calib_target_A4.pdf here
    python pi/tools/calib_target.py --out /tmp/t    # other folder

Print the PDF at 100 % ("actual size", no "fit to page"), check the 100 mm bar with a ruler, lay the sheet FLAT on
the floor beside the tape, anywhere the camera sees it during the calibration, and tick "Printed target on the
floor" in the calibration dialog. The target is optional: the tape alone is enough; the board pins the field of view
down more firmly (its squares have a known size in both directions).

The board has 8 x 5 squares of 30 mm (7 x 4 inner corners = car/tapecal.py BOARD_INNER / BOARD_SQUARE_MM).
No extra dependency: the PDF is written by hand around a JPEG of the page.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from car.tapecal import BOARD_INNER, BOARD_SQUARE_MM  # noqa: E402

A4_MM = (297.0, 210.0)          # landscape
DPI = 300


def target_image(dpi=DPI, square_mm=BOARD_SQUARE_MM, inner=BOARD_INNER):
    """The A4 page (landscape) as a grey image."""
    k = dpi / 25.4
    W, H = int(round(A4_MM[0] * k)), int(round(A4_MM[1] * k))
    img = np.full((H, W), 255, np.uint8)
    nx, ny = inner[0] + 1, inner[1] + 1
    x0 = (A4_MM[0] - nx * square_mm) / 2.0
    y0 = (A4_MM[1] - ny * square_mm) / 2.0 - 8.0
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2 == 0:
                a = (int(round((x0 + i * square_mm) * k)), int(round((y0 + j * square_mm) * k)))
                b = (int(round((x0 + (i + 1) * square_mm) * k)) - 1, int(round((y0 + (j + 1) * square_mm) * k)) - 1)
                cv2.rectangle(img, a, b, 0, -1)
    # the 100 mm check bar and the instructions
    by = int(round((y0 + ny * square_mm + 12.0) * k))
    bx = int(round(x0 * k))
    cv2.rectangle(img, (bx, by), (bx + int(round(100.0 * k)), by + int(round(2.0 * k))), 0, -1)
    for t in (0.0, 50.0, 100.0):
        x = bx + int(round(t * k))
        cv2.line(img, (x, by - int(3 * k)), (x, by + int(5 * k)), 0, max(1, int(0.3 * k)))
    cv2.putText(img, "100 mm - check with a ruler (print at 100 %, no scaling)", (bx + int(105 * k), by + int(3 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.035 * k * 3.2, 0, max(1, int(0.25 * k)), cv2.LINE_AA)
    cv2.putText(img, f"G7 camera target: {nx} x {ny} squares of {square_mm:g} mm. Lay flat on the floor, in view of the camera.",
                (bx, by + int(13 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.035 * k * 3.2, 0, max(1, int(0.25 * k)), cv2.LINE_AA)
    return img


def write_pdf(path, img, page_mm=A4_MM):
    """A one-page PDF of exactly page_mm with the image filling the page (JPEG inside, written by hand)."""
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("could not encode the page")
    jpg = jpg.tobytes()
    wpt, hpt = page_mm[0] / 25.4 * 72.0, page_mm[1] / 25.4 * 72.0
    h, w = img.shape[:2]
    content = f"q {wpt:.3f} 0 0 {hpt:.3f} 0 0 cm /Im0 Do Q".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wpt:.3f} {hpt:.3f}] /Contents 5 0 R "
            f"/Resources << /XObject << /Im0 4 0 R >> >> >>".encode(),
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray "
            f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >>\nstream\n".encode() + jpg + b"\nendstream",
            f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as f:
        f.write(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=".", help="folder for calib_target_A4.png / .pdf")
    ap.add_argument("--dpi", type=int, default=DPI)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    img = target_image(a.dpi)
    png, pdf = os.path.join(a.out, "calib_target_A4.png"), os.path.join(a.out, "calib_target_A4.pdf")
    cv2.imwrite(png, img)
    write_pdf(pdf, img)
    print(f"wrote {png} and {pdf}: print at 100 % and check the 100 mm bar")


if __name__ == "__main__":
    main()
