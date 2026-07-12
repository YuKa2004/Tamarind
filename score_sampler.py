
#!/usr/bin/env python3
"""
Tamarind Score Sampler
======================
Press ENTER when looking at a tamarind to log the detection score.
Press Q then ENTER to quit and see summary.
Live annotated stream: http://<pi-ip>:8080

Run:
  python3 score_sampler.py
"""

import numpy as np
import cv2
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from hailo_platform import VDevice
from picamera2 import Picamera2

# Config
HEF_PATH    = "tamarind_v3.hef"
INPUT_W     = 320
INPUT_H     = 320
STREAM_PORT = 8080

scores_log   = []
latest_dets  = []
det_lock     = threading.Lock()
frame_lock   = threading.Lock()
latest_jpeg  = b""


# MJPEG server
class MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path != "/":
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with frame_lock:
                    jpeg = latest_jpeg
                if jpeg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                time.sleep(0.033)
        except (BrokenPipeError, ConnectionResetError):
            pass

def start_stream_server():
    HTTPServer(("0.0.0.0", STREAM_PORT), MJPEGHandler).serve_forever()


def parse_output(flat):
    num  = int(flat[0])
    dets = []
    for i in range(min(num, 100)):
        base = 1 + i * 5
        if base + 4 >= len(flat):
            break
        y1, x1, y2, x2, score = flat[base:base+5]
        dets.append((float(y1), float(x1), float(y2), float(x2), float(score)))
    return dets


def draw_detections(frame, dets, logged_count):
    h, w = frame.shape[:2]
    for (y1, x1, y2, x2, score) in dets:
        px1 = int(x1 * w); py1 = int(y1 * h)
        px2 = int(x2 * w); py2 = int(y2 * h)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.putText(frame, f"tamarind {score:.3f}", (px1, py1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Detections: {len(dets)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Logged: {logged_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 200, 255), 2)
    cv2.putText(frame, "Press ENTER in terminal to log", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def infer_loop(picam2, configured_model, infer_model):
    global latest_dets, latest_jpeg
    while True:
        frame = picam2.capture_array()
        inp   = cv2.resize(frame, (INPUT_W, INPUT_H)).astype(np.uint8)
        bindings = configured_model.create_bindings()
        bindings.input().set_buffer(inp)
        out_buf = np.empty(infer_model.output().shape, dtype=np.float32)
        bindings.output().set_buffer(out_buf)
        configured_model.run([bindings], timeout=1000)
        dets = parse_output(out_buf.flatten())
        with det_lock:
            latest_dets = dets
        annotated = draw_detections(frame.copy(), dets, len(scores_log))
        annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        _, jpeg = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with frame_lock:
            latest_jpeg = jpeg.tobytes()


def main():
    print("Loading model...")
    threading.Thread(target=start_stream_server, daemon=True).start()
    print(f"[INFO] Stream at http://<your-pi-ip>:{STREAM_PORT}")

    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    ))
    picam2.start()
    time.sleep(2)

    with VDevice() as vdevice:
        infer_model = vdevice.create_infer_model(HEF_PATH)
        infer_model.set_batch_size(1)
        with infer_model.configure() as configured_model:
            t = threading.Thread(
                target=infer_loop,
                args=(picam2, configured_model, infer_model),
                daemon=True
            )
            t.start()
            time.sleep(1)

            print("\nReady! Open browser at http://<pi-ip>:8080")
            print("Point camera at TAMARIND -> press ENTER to log")
            print("Press Q then ENTER to quit\n")

            while True:
                key = input(">> ").strip().lower()
                if key == "q":
                    break
                with det_lock:
                    dets = list(latest_dets)
                if not dets:
                    print("  No detections right now")
                else:
                    best  = max(dets, key=lambda d: d[4])
                    score = best[4]
                    scores_log.append(score)
                    print(f"  Score: {score:.4f}  box=[y1={best[0]:.2f} x1={best[1]:.2f} y2={best[2]:.2f} x2={best[3]:.2f}]  (total: {len(scores_log)})")

    picam2.stop()

    if scores_log:
        arr = np.array(scores_log)
        print("\n" + "=" * 50)
        print("Score Summary")
        print("=" * 50)
        print(f"  Samples : {len(arr)}")
        print(f"  Min     : {arr.min():.4f}")
        print(f"  Max     : {arr.max():.4f}")
        print(f"  Mean    : {arr.mean():.4f}")
        print(f"  Median  : {np.median(arr):.4f}")
        print(f"\n  Suggested SCORE_THRESH: {arr.min() * 0.9:.2f}")
        print("  (set this in detect.py)")
    else:
        print("\nNo scores logged.")


if __name__ == "__main__":
    main()