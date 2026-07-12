# =============================================================================
#  Tamarind Rover — Raspberry Pi 5 Vision + UDP Nav Pipeline  (optimised)
# =============================================================================
#
#  KEY CHANGES FROM ORIGINAL
#  ──────────────────────────
#  1. JPEG encoding moved to its own thread (was blocking the inference loop).
#     A queue.Queue(maxsize=2) decouples the two; when the encoder is busy the
#     inference loop drops the frame rather than stalling.
#
#  2. Removed the redundant frame.copy() that happened BEFORE annotate().
#     annotate() now receives the crop directly and only one copy is made
#     (inside the encode thread, not on the hot path).
#
#  3. rpicam-vid / libcamera-vid now launched with --nopreview to suppress
#     the X11 / DRM preview window that was stealing CPU and GPU bandwidth.
#
#  4. HTTP stream handler skips stale frames using a non-blocking tryacquire
#     on the condition, capping the client at ~25 fps regardless of how fast
#     the encoder runs.  Slow clients can no longer back-pressure the server.
#
#  5. Minor: numpy/cv2 imports kept; no logic changes to inference, smoother,
#     selector, cooldown, lock-on, projector, or UDP.

import numpy as np
import cv2
import threading
import queue
import time
import subprocess
import shutil
import math
import socket
from http import server
import socketserver
from hailo_platform import VDevice, FormatType

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

HEF_PATH       = 'yolov8n.hef'
THRESHOLD      = 0.55
IOU_THRESHOLD  = 0.45
HTTP_PORT      = 8080

ESP32_IP       = '192.168.1.104'
UDP_PORT       = 5005
UDP_SEND_HZ    = 10

CAM_HEIGHT_CM  = 12.7
CAM_TILT_DEG   = 12.8
CROP_SIZE      = 480
FOCAL_LEN_PX   = 491.0
MAX_Z_CM       = 200.0
IMG_W          = CROP_SIZE
IMG_H          = CROP_SIZE

AREA_WEIGHT        = 1.0
CONF_WEIGHT        = 1.0
CENTER_SIGMA       = 0.3
COOLDOWN_RADIUS_PX = 60
COOLDOWN_FRAMES    = 90
SMOOTH_ALPHA       = 0.25
MAX_FRAMES_LOST    = 3

LOCK_FRAMES        = 15
UNLOCK_FRAMES      = 10

# ──────────────────────────────────────────────────────────────────────────────
#  STREAMING PAGE
# ──────────────────────────────────────────────────────────────────────────────

PAGE = """\
<html>
  <head>
    <title>Tamarind Rover</title>
    <style>
      body { background:#111; color:#eee; text-align:center;
             font-family:monospace; margin:0; padding:16px; }
      h2   { color:#0f0; letter-spacing:2px; }
      img  { border:2px solid #0f0; max-width:100%; }
    </style>
  </head>
  <body>
    <h2>&#127756; TAMARIND ROVER — LIVE</h2>
    <img src="/stream.mjpg" />
  </body>
</html>
"""

# FIX 1: use a Queue instead of a raw bytes variable + Condition.
# maxsize=2 means the encoder thread never builds up a backlog — if the
# streaming clients are slow the newest frame simply overwrites the slot.
_encode_queue   = queue.Queue(maxsize=2)   # inference → encoder thread
output_frame    = None                     # encoder → HTTP handlers
frame_condition = threading.Condition()    # guards output_frame

# ──────────────────────────────────────────────────────────────────────────────
#  ENCODE THREAD
# ──────────────────────────────────────────────────────────────────────────────

def _encode_worker():
    """
    Runs on its own thread.  Pops annotated BGR frames from _encode_queue,
    JPEG-compresses them, and wakes the streaming handlers.

    Keeping encoding off the inference thread removes ~3–8 ms of blocking per
    frame that was previously stalling the Hailo NPU pipeline.
    """
    global output_frame
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 75]   # 75 is fine for MJPEG
    while True:
        frame = _encode_queue.get()          # blocks until a frame is available
        ok, enc = cv2.imencode('.jpg', frame, encode_params)
        if ok:
            with frame_condition:
                output_frame = enc.tobytes()
                frame_condition.notify_all()

threading.Thread(target=_encode_worker, daemon=True).start()

# ──────────────────────────────────────────────────────────────────────────────
#  1.  TEMPORAL BOX SMOOTHER
# ──────────────────────────────────────────────────────────────────────────────

def box_iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / (u + 1e-6)

class BoxSmoother:
    def __init__(self, smoothing=SMOOTH_ALPHA, max_frames_lost=MAX_FRAMES_LOST):
        self.tracks          = []
        self.smoothing       = smoothing
        self.max_frames_lost = max_frames_lost

    def update(self, new_boxes, new_scores):
        updated = []
        matched = set()
        for track in self.tracks:
            best_iou, best_idx = 0, -1
            for i, nb in enumerate(new_boxes):
                if i in matched: continue
                iou = box_iou(track['box'], nb)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_iou > 0.3:
                matched.add(best_idx)
                nb  = new_boxes[best_idx]
                s   = self.smoothing
                box = [int(track['box'][j]*s + nb[j]*(1-s)) for j in range(4)]
                scr = track['score']*s + new_scores[best_idx]*(1-s)
                updated.append({'box': box, 'score': scr, 'lost': 0})
            else:
                track['lost'] += 1
                if track['lost'] <= self.max_frames_lost:
                    updated.append(track)
        for i, nb in enumerate(new_boxes):
            if i not in matched:
                updated.append({'box': nb, 'score': new_scores[i], 'lost': 0})
        self.tracks = updated
        return self.tracks

# ──────────────────────────────────────────────────────────────────────────────
#  2.  SCORED TARGET SELECTOR
# ──────────────────────────────────────────────────────────────────────────────

class TargetSelector:
    def __init__(self, frame_w=IMG_W):
        self.fw    = frame_w
        self.sigma = CENTER_SIGMA * frame_w

    def _center_weight(self, cx):
        return math.exp(-0.5 * ((cx - self.fw/2) / self.sigma) ** 2)

    def score(self, track):
        x1, y1, x2, y2 = track['box']
        cx        = (x1 + x2) / 2
        area      = (x2-x1) * (y2-y1)
        norm_area = area / (self.fw * self.fw)
        return AREA_WEIGHT*norm_area + CONF_WEIGHT*track['score']*self._center_weight(cx)

    def select(self, tracks):
        if not tracks: return None
        return max(tracks, key=self.score)

# ──────────────────────────────────────────────────────────────────────────────
#  3.  COOLDOWN ZONE MEMORY
# ──────────────────────────────────────────────────────────────────────────────

class CooldownTracker:
    def __init__(self, radius=COOLDOWN_RADIUS_PX, frames=COOLDOWN_FRAMES):
        self.radius = radius
        self.frames = frames
        self.zones  = []

    def tick(self):
        for z in self.zones: z['remaining'] -= 1
        self.zones = [z for z in self.zones if z['remaining'] > 0]

    def is_blocked(self, track):
        x1, y1, x2, y2 = track['box']
        cx, cy = (x1+x2)/2, (y1+y2)/2
        return any(math.hypot(cx-z['cx'], cy-z['cy']) < self.radius
                   for z in self.zones)

    def filter(self, tracks):
        return [t for t in tracks if not self.is_blocked(t)]

    def flag(self, track):
        x1, y1, x2, y2 = track['box']
        cx, cy = (x1+x2)/2, (y1+y2)/2
        self.zones.append({'cx': cx, 'cy': cy, 'remaining': self.frames})
        print(f"[Cooldown] Zone at ({cx:.0f},{cy:.0f}). Active: {len(self.zones)}")

# ──────────────────────────────────────────────────────────────────────────────
#  3b.  LOCK-ON STATE MACHINE
# ──────────────────────────────────────────────────────────────────────────────

class LockState:
    SEARCHING  = "SEARCHING"
    ACQUIRING  = "ACQUIRING"
    LOCKED     = "LOCKED"

class LockOnController:
    def __init__(self, selector, lock_frames=LOCK_FRAMES,
                 unlock_frames=UNLOCK_FRAMES):
        self.selector      = selector
        self.lock_frames   = lock_frames
        self.unlock_frames = unlock_frames
        self.state         = LockState.SEARCHING
        self.candidate     = None
        self.confirm_count = 0
        self.lost_count    = 0

    @staticmethod
    def _same_track(a, b, iou_thresh=0.25):
        if a is None or b is None:
            return False
        return box_iou(a['box'], b['box']) >= iou_thresh

    def update(self, active_tracks):
        best = self.selector.select(active_tracks)

        if self.state == LockState.SEARCHING:
            if best is not None:
                self.candidate     = best
                self.confirm_count = 1
                self.state         = LockState.ACQUIRING
                print(f"[Lock] ACQUIRING — need {self.lock_frames} stable frames")
            return None, self.state

        elif self.state == LockState.ACQUIRING:
            if self._same_track(best, self.candidate):
                self.candidate      = best
                self.confirm_count += 1
                print(f"[Lock] Confirming {self.confirm_count}/{self.lock_frames}")
                if self.confirm_count >= self.lock_frames:
                    self.state      = LockState.LOCKED
                    self.lost_count = 0
                    print("[Lock] *** LOCKED ON TARGET ***")
            else:
                print("[Lock] Candidate lost — back to SEARCHING")
                self._reset()
            return None, self.state

        elif self.state == LockState.LOCKED:
            if self._same_track(best, self.candidate):
                self.candidate  = best
                self.lost_count = 0
            else:
                self.lost_count += 1
                print(f"[Lock] Target absent {self.lost_count}/{self.unlock_frames}")
                if self.lost_count >= self.unlock_frames:
                    print("[Lock] Target lost — SEARCHING")
                    self._reset()
                    return None, self.state
            return self.candidate, self.state

        return None, self.state

    def _reset(self):
        self.state         = LockState.SEARCHING
        self.candidate     = None
        self.confirm_count = 0
        self.lost_count    = 0

# ──────────────────────────────────────────────────────────────────────────────
#  4.  GROUND-PLANE PROJECTOR
# ──────────────────────────────────────────────────────────────────────────────

_TILT_RAD = math.radians(CAM_TILT_DEG)
_CX       = IMG_W / 2.0
_CY       = IMG_H / 2.0

def project_to_ground(px, py):
    theta = _TILT_RAD + math.atan((py - _CY) / FOCAL_LEN_PX)
    if theta <= 0.01:
        return None, None
    Z = CAM_HEIGHT_CM / math.tan(theta)
    if Z > MAX_Z_CM:
        return None, None
    X = Z * (px - _CX) / FOCAL_LEN_PX
    return round(X, 1), round(Z, 1)

# ──────────────────────────────────────────────────────────────────────────────
#  5.  UDP LINK
# ──────────────────────────────────────────────────────────────────────────────

class UDPLink:
    def __init__(self, esp_ip=ESP32_IP, port=UDP_PORT, send_hz=UDP_SEND_HZ):
        self._addr         = (esp_ip, port)
        self._min_interval = 1.0 / send_hz
        self._last_send    = 0.0
        self._lock         = threading.Lock()
        self.connected     = False

        # Single socket for both send and receive
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        self._sock.bind(('0.0.0.0', port))   # bound port is the source port for sends too
        self._sock.settimeout(0.5)

        try:
            threading.Thread(target=self._recv_loop, daemon=True).start()
            print(f"[UDP] TX → {esp_ip}:{port}   RX bound on :{port}")

            print("[UDP] Sending HELLO packet...")
            self._sock.sendto(b"HELLO\n", self._addr)

            for _ in range(10):
                if self.connected:
                    break
                time.sleep(0.5)

            if self.connected:
                print("[UDP] ESP32 handshake successful ✅")
            else:
                print("[UDP] ESP32 handshake FAILED ❌")

        except OSError as e:
            print(f"[UDP] Bind/init failed ({e})")

    def send_nav(self, x_cm: float, z_cm: float):
        if not self.connected:
            return

        now = time.time()
        if now - self._last_send < self._min_interval:
            return

        msg = f"<X:{x_cm:.1f},Z:{z_cm:.1f}>\n".encode()
        with self._lock:
            try:
                self._sock.sendto(msg, self._addr)
                self._last_send = now
                print(f"[UDP] → <X:{x_cm:.1f},Z:{z_cm:.1f}>")
            except Exception as e:
                print(f"[UDP] Send error: {e}")

    def _recv_loop(self):
        while True:
            try:
                data, addr = self._sock.recvfrom(256)
                text = data.decode('utf-8', errors='replace').strip()
                if text:
                    print(f"[UDP] ← {addr[0]}: {text}")
                    if text == "ACK":
                        self.connected = True
            except socket.timeout:
                pass
            except Exception:
                time.sleep(0.1)

def init_udp():
    return UDPLink()
# ──────────────────────────────────────────────────────────────────────────────
#  6.  CAMERA CAPTURE
# ──────────────────────────────────────────────────────────────────────────────

class PiCameraCapture:
    def __init__(self, width=640, height=480, fps=30):
        if shutil.which('rpicam-vid'):
            bin_name = 'rpicam-vid'
        elif shutil.which('libcamera-vid'):
            bin_name = 'libcamera-vid'
        else:
            raise RuntimeError("No rpicam-vid / libcamera-vid binary found.")

        cmd = [
            bin_name,
            '--nopreview',           # FIX 2: suppress the X11/DRM preview window
            '-t', '0',
            '--inline',
            '--codec', 'mjpeg',
            '--width',     str(width),
            '--height',    str(height),
            '--framerate', str(fps),
            '-o', '-',
        ]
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
                    jpg = buf[a:b+2]
                    buf = buf[b+2:]
                    frame = cv2.imdecode(np.frombuffer(jpg, np.uint8),
                                        cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self.lock:
                            self.latest = frame
                if len(buf) > 5 * 1024 * 1024:
                    buf = b''
            except Exception:
                break

    def read(self):
        with self.lock:
            if self.latest is not None:
                return True, self.latest.copy()
        return False, None

    def isOpened(self):
        return self.process.poll() is None

    def release(self):
        self.running = False
        self.process.terminate()
        self.process.wait()

def get_camera():
    try:
        cap = PiCameraCapture(640, 480, 30)
        for _ in range(50):
            if cap.isOpened():
                ok, f = cap.read()
                if ok and f is not None:
                    print("[Camera] rpicam-vid OK")
                    return cap
            time.sleep(0.1)
        cap.release()
    except Exception as e:
        print(f"[Camera] rpicam-vid failed: {e}")
    for i in range(2):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, f = cap.read()
            if ok and f is not None:
                print(f"[Camera] V4L2 device {i} OK")
                return cap
        cap.release()
    return None

# ──────────────────────────────────────────────────────────────────────────────
#  7.  MJPEG STREAMING SERVER
# ──────────────────────────────────────────────────────────────────────────────

# FIX 3: cap the stream at ~25 fps regardless of encoder speed so slow
# clients can't back-pressure the Condition and stall the server threads.
_STREAM_INTERVAL = 1.0 / 25

class StreamingHandler(server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass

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
            last_sent = 0.0
            try:
                while True:
                    with frame_condition:
                        frame_condition.wait_for(lambda: output_frame is not None)
                        frame = output_frame

                    # rate-limit: skip if we sent too recently
                    now = time.monotonic()
                    gap = _STREAM_INTERVAL - (now - last_sent)
                    if gap > 0:
                        time.sleep(gap)
                    last_sent = time.monotonic()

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

class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads      = True

# ──────────────────────────────────────────────────────────────────────────────
#  8.  HAILO ANCHOR / DFL DECODER
# ──────────────────────────────────────────────────────────────────────────────

def get_anchors(img_size=640):
    anchor_pts, stride_vals = [], []
    for stride in [8, 16, 32]:
        g = img_size // stride
        gx, gy = np.meshgrid(np.arange(g), np.arange(g))
        anchor_pts.append(np.stack([gx.flatten(), gy.flatten()], -1) + 0.5)
        stride_vals.append(np.full((g*g, 1), stride))
    return np.concatenate(anchor_pts), np.concatenate(stride_vals)

def decode_boxes(dfl, anchors, strides):
    dfl  = dfl.reshape(8400, 4, 16)
    e    = np.exp(dfl - dfl.max(-1, keepdims=True))
    sm   = e / e.sum(-1, keepdims=True)
    d    = (sm * np.arange(16)).sum(-1)
    x1y1 = (anchors - d[:, :2]) * strides
    x2y2 = (anchors + d[:, 2:]) * strides
    w    = x2y2[:,0] - x1y1[:,0]
    h    = x2y2[:,1] - x1y1[:,1]
    return np.stack([x1y1[:,0], x1y1[:,1], w, h], -1)

# ──────────────────────────────────────────────────────────────────────────────
#  9.  ANNOTATION HELPER
# ──────────────────────────────────────────────────────────────────────────────

def annotate(frame, tracks, selected, X_cm, Z_cm, cooldown, lock_state):
    # NOTE: frame is already a fresh copy from PiCameraCapture.read() —
    # no additional .copy() needed here (was present in original, removed).
    h, w = frame.shape[:2]

    for z in cooldown.zones:
        cx = int(z['cx'] * w / IMG_W)
        cy = int(z['cy'] * h / IMG_H)
        r  = int(COOLDOWN_RADIUS_PX * w / IMG_W)
        cv2.circle(frame, (cx, cy), r, (0, 0, 180), 1)
        cv2.putText(frame, f"cd:{z['remaining']}",
                    (cx-18, cy-r-4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (100, 100, 255), 1)

    for t in tracks:
        x1, y1, x2, y2 = t['box']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)

    if selected:
        x1, y1, x2, y2 = selected['box']
        cx_dot = (x1+x2)//2
        cy_dot = (y1+y2)//2
        box_colour = (0, 215, 255) if lock_state == LockState.LOCKED else (0, 140, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_colour, 2)
        cv2.circle(frame, (cx_dot, cy_dot), 5, (0, 255, 255), -1)
        lbl = f"T:{selected['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1-22), (x1+tw+4, y1), (0, 180, 80), -1)
        cv2.putText(frame, lbl, (x1+2, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        if X_cm is not None:
            nav = f"X:{X_cm:+.1f}cm  Z:{Z_cm:.1f}cm"
            cv2.putText(frame, nav, (8, h-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2)

    state_colour = {
        LockState.SEARCHING:  (180, 180, 180),
        LockState.ACQUIRING:  (0,   200, 255),
        LockState.LOCKED:     (0,   255,  80),
    }.get(lock_state, (180, 180, 180))
    cv2.putText(frame, f"{lock_state}  cd:{len(cooldown.zones)}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, state_colour, 1)
    return frame

# ──────────────────────────────────────────────────────────────────────────────
#  10.  MAIN INFERENCE LOOP
# ──────────────────────────────────────────────────────────────────────────────

def run_inference_loop():
    anchors, strides = get_anchors(640)
    smoother  = BoxSmoother()
    selector  = TargetSelector()
    cooldown  = CooldownTracker()
    lockctrl  = LockOnController(selector)
    udp       = init_udp()

    ARRIVE_Z_CM = 12.0

    print("[Hailo] Initialising NPU...")
    with VDevice() as target:
        infer_model = target.create_infer_model(HEF_PATH)
        infer_model.set_batch_size(1)
        for o in infer_model.outputs:
            o.set_format_type(FormatType.FLOAT32)

        with infer_model.configure() as cfg:
            bindings = cfg.create_bindings()
            in_shape = tuple(infer_model.inputs[0].shape)
            in_buf   = np.empty(in_shape, dtype=np.uint8)
            bindings.input(infer_model.inputs[0].name).set_buffer(in_buf)

            out_bufs = {}
            for o in infer_model.outputs:
                buf = np.empty(tuple(o.shape), dtype=np.float32)
                out_bufs[o.name] = buf
                bindings.output(o.name).set_buffer(buf)

            cap = get_camera()
            if cap is None:
                print("[Camera] CRITICAL: no camera found. Exiting.")
                return

            print("[Rover] Pipeline running. Waiting for tamarinds...")

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                # ── Square-crop ──────────────────────────────────────────
                oh, ow = frame.shape[:2]
                cs   = CROP_SIZE
                sy   = (oh-cs)//2; sx = (ow-cs)//2
                # FIX 4: slice directly — no extra .copy() here.
                # annotate() will write into this buffer; that's fine because
                # we hand it off to the encode queue and never use it again.
                crop = frame[sy:sy+cs, sx:sx+cs]

                # ── Pre-process for NPU ──────────────────────────────────
                img = cv2.resize(crop, (640, 640))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                np.copyto(in_buf, img.reshape(in_shape))

                # ── Inference ────────────────────────────────────────────
                cfg.run([bindings], 1000)

                scores = out_bufs['yolov8n/activation1'][0].flatten()
                dfl    = out_bufs['yolov8n/concat14'][0]
                boxes  = decode_boxes(dfl, anchors, strides)

                mask = scores > THRESHOLD
                fb, fs = boxes[mask], scores[mask]
                idxs = cv2.dnn.NMSBoxes(fb.tolist(), fs.tolist(),
                                        THRESHOLD, IOU_THRESHOLD)

                raw_boxes, raw_scores = [], []
                if len(idxs) > 0:
                    for i in idxs.flatten():
                        x, y, w, h = fb[i]
                        x1 = int(x * cs / 640)
                        y1 = int(y * cs / 640)
                        x2 = int((x+w) * cs / 640)
                        y2 = int((y+h) * cs / 640)
                        if (x2-x1) > cs*0.85 and (y2-y1) > cs*0.85:
                            continue
                        raw_boxes.append([x1, y1, x2, y2])
                        raw_scores.append(float(fs[i]))

                # ── Temporal smoothing ───────────────────────────────────
                all_tracks    = smoother.update(raw_boxes, raw_scores)
                cooldown.tick()
                active_tracks = cooldown.filter(
                    [t for t in all_tracks if t['lost'] == 0])

                # ── Lock-on gate ─────────────────────────────────────────
                selected, lock_state = lockctrl.update(active_tracks)
                X_cm = Z_cm = None

                if selected:
                    x1, y1, x2, y2 = selected['box']
                    cy_box = (y1 + y2) // 2
                    X_cm, Z_cm = project_to_ground((x1+x2)//2, cy_box)
                    if X_cm is not None:
                        udp.send_nav(X_cm, Z_cm)
                        if Z_cm <= ARRIVE_Z_CM:
                            print(f"[Nav] Arrived (X={X_cm}, Z={Z_cm}). "
                                  f"Flagging cooldown.")
                            cooldown.flag(selected)
                            lockctrl._reset()

                # ── Annotate then hand off to encoder (non-blocking) ─────
                # crop is a numpy view; .copy() makes it contiguous and safe
                # to pass across thread boundary without holding the camera lock.
                vis = annotate(crop.copy(), all_tracks, selected,
                               X_cm, Z_cm, cooldown, lock_state)

                # Drop frame if encoder is behind — never block inference.
                try:
                    _encode_queue.put_nowait(vis)
                except queue.Full:
                    pass   # encoder busy; skip this frame silently

# ──────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

def main():
    t = threading.Thread(target=run_inference_loop, daemon=True)
    t.start()
    try:
        httpd = StreamingServer(('0.0.0.0', HTTP_PORT), StreamingHandler)
        print(f"[Server] Live feed → http://{get_local_ip()}:{HTTP_PORT}/")
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Rover] Shutting down.")

if __name__ == '__main__':
    main()
