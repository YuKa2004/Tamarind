# =============================================================================
#  Tamarind Rover — Camera Geometry Calibration  (headless, HTTP stream)
#
#  HOW TO USE
#  ----------
#  1. Mount the camera exactly as it sits on the rover (same height, same tilt).
#  2. Run:   python3 calib.py
#  3. Open   http://<pi-ip>:8080/   in your browser — you'll see the live feed
#     with 5 numbered horizontal guide lines.
#  4. Place a tamarind (or any object) at a KNOWN distance so that its base
#     aligns with one of the numbered lines.
#  5. In the terminal type:  <line#> <distance_cm>
#     Example:  2 45   (object base on line 2, actual distance = 45 cm)
#  6. Repeat for at least 2 MORE different lines (≥ 3 total, spread across
#     different lines so py values differ — this is essential).
#  7. Type  c  and ENTER to compute the calibration.
#  8. Type  q  and ENTER to quit.
#
#  ANGLE CONVENTION
#  ----------------
#  CAM_TILT_DEG is degrees BELOW horizontal (0 = level, 90 = straight down).
#  A camera that looks mostly forward with a slight downward angle will have
#  a small value (5–20°).  Do NOT confuse with angle-from-vertical.
#
#  cv2.imshow is NOT used — it requires a GUI unavailable on a headless Pi.
# =============================================================================

import cv2
import numpy as np
import math
import subprocess
import shutil
import threading
import sys
import queue
import socket
import time
from http import server
import socketserver
from scipy.optimize import least_squares

# ── match these to run.py ─────────────────────────────────────────────────────
FOCAL_LEN_PX = 491.0
CROP_SIZE    = 480
IMG_W        = CROP_SIZE
IMG_H        = CROP_SIZE
HTTP_PORT    = 8080
# ─────────────────────────────────────────────────────────────────────────────

_CX = IMG_W / 2.0
_CY = IMG_H / 2.0

# ── guide lines ───────────────────────────────────────────────────────────────
# Five horizontal reference rows spread across the frame.
# Objects closer to the camera appear on HIGHER-numbered (lower) lines.
# Adjust these if your camera geometry puts objects outside this range.
GUIDE_ROWS = {
    1: 160,   # farthest objects
    2: 200,
    3: 240,   # frame centre
    4: 280,
    5: 320,   # nearest objects
}

# ── shared state ──────────────────────────────────────────────────────────────
output_frame    = None
frame_condition = threading.Condition()
measurements    = []   # list of (pixel_py, actual_Z_cm)

# ── streaming page ────────────────────────────────────────────────────────────
PAGE = """\
<html>
  <head>
    <title>Tamarind Calibration</title>
    <style>
      body {{ background:#111; color:#eee; text-align:center;
              font-family:monospace; margin:0; padding:16px; }}
      h2   {{ color:#ff0; letter-spacing:2px; }}
      img  {{ border:2px solid #ff0; max-width:100%; }}
      p    {{ color:#aaa; font-size:13px; }}
    </style>
  </head>
  <body>
    <h2>&#128247; CALIBRATION FEED</h2>
    <img src="/stream.mjpg" />
    <p>Align object base with a numbered line, then type: <b>line# distance_cm</b> in terminal.</p>
    <p>Example: &nbsp;<code>3 45</code>&nbsp; means object is on line 3 at 45 cm.</p>
  </body>
</html>
"""

# ── camera ────────────────────────────────────────────────────────────────────

class PiCameraCapture:
    def __init__(self, width=640, height=480, fps=30):
        if shutil.which('rpicam-vid'):
            bin_name = 'rpicam-vid'
        elif shutil.which('libcamera-vid'):
            bin_name = 'libcamera-vid'
        else:
            raise RuntimeError("No rpicam-vid / libcamera-vid found.")
        cmd = [bin_name, '--nopreview', '-t', '0', '--inline',
               '--codec', 'mjpeg',
               '--width', str(width), '--height', str(height),
               '--framerate', str(fps), '-o', '-']
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL)
        self.latest  = None
        self.running = True
        self.lock    = threading.Lock()
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        buf = b''
        while self.running:
            try:
                buf += self.process.stdout.read(8192)
                a = buf.find(b'\xff\xd8')
                b = buf.find(b'\xff\xd9')
                if a != -1 and b != -1:
                    frame = cv2.imdecode(
                        np.frombuffer(buf[a:b+2], np.uint8), cv2.IMREAD_COLOR)
                    buf = buf[b+2:]
                    if frame is not None:
                        with self.lock:
                            self.latest = frame
                if len(buf) > 2 * 1024 * 1024:
                    buf = b''
            except Exception:
                break

    def read(self):
        with self.lock:
            if self.latest is not None:
                return True, self.latest.copy()
        return False, None

    def release(self):
        self.running = False
        self.process.terminate()
        self.process.wait()


def get_camera():
    try:
        cap = PiCameraCapture(640, 480, 30)
        for _ in range(50):
            if cap.process.poll() is None:
                ok, f = cap.read()
                if ok and f is not None:
                    return cap
            time.sleep(0.1)
        cap.release()
    except Exception as e:
        print(f"rpicam-vid failed: {e}")
    for i in range(2):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, f = cap.read()
            if ok:
                return cap
        cap.release()
    return None

# ── overlay ───────────────────────────────────────────────────────────────────

def draw_ui(frame):
    h, w = frame.shape[:2]
    cx = w // 2

    # vertical centre line (dim)
    cv2.line(frame, (cx, 0), (cx, h), (80, 80, 80), 1)

    # numbered horizontal guide lines
    saved_pys = [m[0] for m in measurements]
    for idx, py in GUIDE_ROWS.items():
        if float(py) in saved_pys:
            color     = (50, 255, 50)   # green — captured
            thickness = 2
        else:
            color     = (0, 215, 255)   # amber — available
            thickness = 1

        cv2.line(frame, (0, py), (w, py), color, thickness)
        cv2.putText(frame, str(idx),
                    (w - 22, py - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.line(frame, (cx - 10, py), (cx + 10, py), color, 2)

    # saved measurement list (top-left)
    for i, (py_val, z_actual) in enumerate(measurements):
        line_label = next((k for k, v in GUIDE_ROWS.items()
                           if float(v) == py_val), '?')
        cv2.putText(frame,
                    f"[{i+1}] line={line_label} py={py_val:.0f}  Z={z_actual:.1f}cm",
                    (8, 20 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100), 1)

    hint = "terminal: <line#> <dist_cm>  |  c=compute  q=quit"
    cv2.putText(frame, hint, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1)
    return frame

# ── encode thread ─────────────────────────────────────────────────────────────

_encode_queue = queue.Queue(maxsize=2)

def _encode_worker():
    global output_frame
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
    while True:
        frame = _encode_queue.get()
        ok, enc = cv2.imencode('.jpg', frame, params)
        if ok:
            with frame_condition:
                output_frame = enc.tobytes()
                frame_condition.notify_all()

threading.Thread(target=_encode_worker, daemon=True).start()

# ── camera loop thread ────────────────────────────────────────────────────────

def camera_loop(cap):
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        oh, ow = frame.shape[:2]
        cs = CROP_SIZE
        sy = (oh - cs) // 2
        sx = (ow - cs) // 2
        crop = frame[sy:sy+cs, sx:sx+cs].copy()
        vis  = draw_ui(crop)
        try:
            _encode_queue.put_nowait(vis)
        except queue.Full:
            pass

# ── HTTP server ───────────────────────────────────────────────────────────────

_STREAM_INTERVAL = 1.0 / 25

class StreamHandler(server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == '/':
            body = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type',
                             'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            last = 0.0
            try:
                while True:
                    with frame_condition:
                        frame_condition.wait_for(lambda: output_frame is not None)
                        frame = output_frame
                    gap = _STREAM_INTERVAL - (time.monotonic() - last)
                    if gap > 0:
                        time.sleep(gap)
                    last = time.monotonic()
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
            except Exception:
                pass
        else:
            self.send_error(404)

class CalibServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads      = True

# ── solver ────────────────────────────────────────────────────────────────────

def solve_calibration():
    """
    Fits camera height H (cm) and downward tilt (degrees below horizontal).

    Model:  Z = H / tan(tilt_rad + atan((py - cy) / f))

    Bounds are set for a low-mounted camera (H: 4–20 cm) with a small
    downward tilt (1–45°).  The solver will correct any rough initial guess.
    """
    def residuals(params):
        H, tilt_rad = params
        res = []
        for py, Z_actual in measurements:
            theta = tilt_rad + math.atan((py - _CY) / FOCAL_LEN_PX)
            if theta <= 0.005:
                res.append(1000.0)
                continue
            res.append(H / math.tan(theta) - Z_actual)
        return res

    # Initial guess: H=9 cm, tilt derived from geometry for ~50 cm working dist
    H0    = 9.0
    tilt0 = math.degrees(math.atan(H0 / 50.0))   # ≈ 10°
    x0    = [H0, math.radians(tilt0)]

    # Wide bounds — let the data decide
    bounds = (
        [4.0,  math.radians(1.0)],    # min H=4 cm, min tilt=1°
        [20.0, math.radians(45.0)],   # max H=20 cm, max tilt=45°
    )

    result = least_squares(residuals, x0, bounds=bounds, method='trf')
    H      = result.x[0]
    tilt   = math.degrees(result.x[1])
    rms    = math.sqrt(sum(r**2 for r in result.fun) / len(result.fun))
    return H, tilt, rms

# ── local IP ──────────────────────────────────────────────────────────────────

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    cap = get_camera()
    if cap is None:
        print("ERROR: No camera found.")
        sys.exit(1)

    threading.Thread(target=camera_loop, args=(cap,), daemon=True).start()

    httpd = CalibServer(('0.0.0.0', HTTP_PORT), StreamHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    print("\n=== Tamarind Rover Camera Calibration ===")
    print(f"FOCAL_LEN_PX = {FOCAL_LEN_PX}  CROP_SIZE = {CROP_SIZE}")
    print(f"\nLive feed → http://{get_local_ip()}:{HTTP_PORT}/")
    print("\nGuide lines (pixel row in the 480×480 crop):")
    for idx, py in GUIDE_ROWS.items():
        print(f"  Line {idx}  →  py = {py}")
    print()
    print("Commands (press ENTER after each):")
    print("  <line#> <cm>  — e.g.  '3 45'  object base on line 3 at 45 cm")
    print("  c             — compute calibration  (need ≥ 2 different lines)")
    print("  q             — quit")
    print()
    print("TIP: Spread measurements across as many different lines as possible.")
    print("     Same-line repeats add no new geometric information.\n")

    while True:
        try:
            raw = input("line# dist(cm) / c / q > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nQuitting.")
            break

        if raw == 'q':
            print("Quit — no calibration saved.")
            break

        elif raw == 'c':
            unique_pys = set(m[0] for m in measurements)
            if len(measurements) < 2:
                print("  Need at least 2 measurements first.")
                continue
            if len(unique_pys) < 2:
                print("  All measurements are on the same line — need at least "
                      "2 different lines so the solver can separate H from tilt.")
                continue

            print(f"\nSolving with {len(measurements)} measurement(s) "
                  f"across {len(unique_pys)} distinct line(s)...")
            try:
                H, tilt, rms = solve_calibration()
                print("\n" + "="*55)
                print("  CALIBRATION RESULT")
                print("="*55)
                print(f"  CAM_HEIGHT_CM  = {H:.1f}")
                print(f"  CAM_TILT_DEG   = {tilt:.1f}  (degrees below horizontal)")
                print(f"  RMS fit error  = {rms:.2f} cm")
                print("="*55)
                print("\n  Paste into run.py:\n")
                print(f"  CAM_HEIGHT_CM  = {H:.1f}")
                print(f"  CAM_TILT_DEG   = {tilt:.1f}\n")

                print("  Verification:")
                print(f"  {'line':>5}  {'py':>5}  {'Z_actual':>10}"
                      f"  {'Z_pred':>10}  {'error':>8}")
                tilt_r = math.radians(tilt)
                for py_v, z_v in measurements:
                    theta  = tilt_r + math.atan((py_v - _CY) / FOCAL_LEN_PX)
                    z_pred = H / math.tan(theta) if theta > 0.005 else float('inf')
                    line_label = next((k for k, v in GUIDE_ROWS.items()
                                       if float(v) == py_v), '?')
                    print(f"  {line_label:>5}  {py_v:>5.0f}  {z_v:>10.1f}"
                          f"  {z_pred:>10.1f}  {z_pred - z_v:>+8.1f}")
                print()
                if rms > 3.0:
                    print("  WARNING: RMS > 3 cm.")
                    print("  • Make sure the object BASE (not top) aligns with the line.")
                    print("  • Camera must not move between captures.")
                    print("  • More measurements on spread-out lines improve accuracy.")
            except Exception as e:
                print(f"  Solver failed: {e}")

        else:
            parts = raw.split()
            if len(parts) == 2:
                try:
                    line_idx = int(parts[0])
                    z_actual = float(parts[1])
                    if line_idx not in GUIDE_ROWS:
                        print(f"  Line must be one of {sorted(GUIDE_ROWS.keys())}")
                        continue
                    py = float(GUIDE_ROWS[line_idx])

                    existing = [m for m in measurements if m[0] == py]
                    if existing:
                        print(f"  Note: line {line_idx} already has "
                              f"{len(existing)} measurement(s). "
                              "Adding (redundant for geometry).")

                    measurements.append((py, z_actual))
                    print(f"  Saved [{len(measurements)}]: "
                          f"line={line_idx}  py={py:.0f}  Z={z_actual} cm")
                except ValueError:
                    print("  Format: <line#> <distance_cm>  e.g.  '2 60'")
            else:
                print("  Format: <line#> <distance_cm>  e.g.  '2 60'")
                print(f"  Available lines: {sorted(GUIDE_ROWS.keys())}")

    if hasattr(cap, 'release'):
        cap.release()

if __name__ == '__main__':
    main()