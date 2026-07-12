import numpy as np
import cv2
import threading
import time
import subprocess
import shutil
from http import server
import socketserver
from hailo_platform import VDevice, FormatType

# --- CONFIGURATION ---
HEF_PATH = 'yolov8n.hef'
THRESHOLD = 0.55      # Adjusted for better stability
IOU_THRESHOLD = 0.45
PORT = 8080

# Global variables for thread-safe frame sharing
output_frame = None
frame_condition = threading.Condition()

PAGE = """\
<html>
  <head>
    <title>Hailo-10H Tamarind Tracker</title>
    <style>body { background-color: #222; color: white; text-align: center; font-family: sans-serif; }</style>
  </head>
  <body>
    <h2>Live Tamarind Detection (Stabilized)</h2>
    <img src="/stream.mjpg" style="border: 2px solid #0f0; max-width: 100%; height: auto;" />
  </body>
</html>
"""

# --- NEW: TEMPORAL BOX SMOOTHER ---
def box_iou(box1, box2):
    """Calculates Intersection over Union for two boxes [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / float(box1_area + box2_area - inter_area + 1e-6)

class BoxSmoother:
    def __init__(self, smoothing=0.6, max_frames_lost=3):
        self.tracks = [] 
        self.smoothing = smoothing
        self.max_frames_lost = max_frames_lost

    def update(self, new_boxes, new_scores):
        updated_tracks = []
        matched_new = set()

        for track in self.tracks:
            best_iou = 0
            best_match_idx = -1
            for i, n_box in enumerate(new_boxes):
                if i in matched_new: continue
                iou = box_iou(track['box'], n_box)
                if iou > best_iou:
                    best_iou = iou
                    best_match_idx = i

            if best_iou > 0.3: # Match found
                matched_new.add(best_match_idx)
                n_box = new_boxes[best_match_idx]
                s = self.smoothing
                
                # Blend the old coordinates with the new ones to eliminate jitter
                smoothed_box = [
                    int(track['box'][0] * s + n_box[0] * (1 - s)),
                    int(track['box'][1] * s + n_box[1] * (1 - s)),
                    int(track['box'][2] * s + n_box[2] * (1 - s)),
                    int(track['box'][3] * s + n_box[3] * (1 - s))
                ]
                
                # Smooth the confidence score too
                smoothed_score = track['score'] * s + new_scores[best_match_idx] * (1 - s)
                updated_tracks.append({'box': smoothed_box, 'score': smoothed_score, 'lost': 0})
            else:
                # Target temporarily lost, keep it alive as a "ghost" frame
                track['lost'] += 1
                if track['lost'] <= self.max_frames_lost:
                    updated_tracks.append(track)

        # Add brand new detections
        for i, n_box in enumerate(new_boxes):
            if i not in matched_new:
                updated_tracks.append({'box': n_box, 'score': new_scores[i], 'lost': 0})

        self.tracks = updated_tracks
        return self.tracks

# --- CAMERA & SERVER LOGIC ---
class PiCameraCapture:
    def __init__(self, width=640, height=480, fps=30):
        if shutil.which('rpicam-vid'):
            bin_name = 'rpicam-vid'
        elif shutil.which('libcamera-vid'):
            bin_name = 'libcamera-vid'
        else:
            raise Exception("No libcamera binaries found.")
            
        cmd = [
            bin_name, '-t', '0', '--inline', '--codec', 'mjpeg',
            '--width', str(width), '--height', str(height),
            '--framerate', str(fps), '-o', '-'
        ]
        
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.latest_frame = None
        self.running = True
        self.lock = threading.Lock()
        
        self.capture_thread = threading.Thread(target=self._update, daemon=True)
        self.capture_thread.start()

    def _update(self):
        buffer = b''
        while self.running:
            try:
                chunk = self.process.stdout.read(8192)
                if not chunk: break
                buffer += chunk
                a = buffer.find(b'\xff\xd8')
                b = buffer.find(b'\xff\xd9')
                if a != -1 and b != -1:
                    jpg = buffer[a:b+2]
                    buffer = buffer[b+2:]
                    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self.lock:
                            self.latest_frame = frame
                if len(buffer) > 5 * 1024 * 1024: 
                    buffer = b''
            except Exception:
                break

    def read(self):
        with self.lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def isOpened(self):
        return self.process.poll() is None

    def release(self):
        self.running = False
        self.process.terminate()
        self.process.wait()

class StreamingHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(PAGE.encode('utf-8'))
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Age', 0)
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with frame_condition:
                        frame_condition.wait()
                        frame = output_frame
                    if frame is None: continue
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
            except Exception as e:
                pass
        else:
            self.send_error(404)
            self.end_headers()

class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True

def get_anchors(img_size=640):
    strides = [8, 16, 32]
    anchor_points = []
    stride_tensor = []
    for stride in strides:
        grid_size = img_size // stride
        grid_x, grid_y = np.meshgrid(np.arange(grid_size), np.arange(grid_size))
        grid_x = grid_x.flatten()
        grid_y = grid_y.flatten()
        anchor_points.append(np.stack([grid_x, grid_y], axis=-1) + 0.5)
        stride_tensor.append(np.full((grid_size * grid_size, 1), stride))
    return np.concatenate(anchor_points), np.concatenate(stride_tensor)

def decode_boxes(dfl_output, anchors, strides):
    dfl_output = dfl_output.reshape(8400, 4, 16)
    exp_scores = np.exp(dfl_output - np.max(dfl_output, axis=-1, keepdims=True))
    softmax = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    dist = np.sum(softmax * np.arange(16), axis=-1)
    x1y1 = (anchors - dist[:, :2]) * strides
    x2y2 = (anchors + dist[:, 2:]) * strides
    width = x2y2[:, 0] - x1y1[:, 0]
    height = x2y2[:, 1] - x1y1[:, 1]
    return np.stack([x1y1[:, 0], x1y1[:, 1], width, height], axis=-1)

def get_working_camera():
    try:
        cap = PiCameraCapture(width=640, height=480, fps=30)
        for _ in range(50):
            if cap.isOpened():
                success, frame = cap.read()
                if success and frame is not None:
                    return cap
            time.sleep(0.1)
        cap.release()
    except Exception as e:
        pass

    for i in range(2):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cap.isOpened():
            success, frame = cap.read()
            if success and frame is not None:
                return cap
        cap.release()
    return None

def run_inference_loop():
    global output_frame
    anchors, strides = get_anchors(640)
    smoother = BoxSmoother(smoothing=0.6, max_frames_lost=3)

    print("Initializing Hailo-10H NPU for live stream...")
    with VDevice() as target:
        infer_model = target.create_infer_model(HEF_PATH)
        infer_model.set_batch_size(1)

        for output_info in infer_model.outputs:
            output_info.set_format_type(FormatType.FLOAT32)

        with infer_model.configure() as configured_infer_model:
            bindings = configured_infer_model.create_bindings()

            input_shape = tuple(infer_model.inputs[0].shape)
            input_buffer = np.empty(input_shape, dtype=np.uint8)
            bindings.input(infer_model.inputs[0].name).set_buffer(input_buffer)

            output_buffers = {}
            for output_info in infer_model.outputs:
                shape = tuple(output_info.shape)
                output_buffers[output_info.name] = np.empty(shape, dtype=np.float32)
                bindings.output(output_info.name).set_buffer(output_buffers[output_info.name])

            cap = get_working_camera()
            if cap is None:
                print("❌ CRITICAL ERROR: Could not pull a frame.")
                return

            print("Camera is active. Starting inference pipeline...")

            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    time.sleep(0.01)
                    continue

                orig_h, orig_w = frame.shape[:2]
                crop_size = min(orig_h, orig_w)
                start_y = (orig_h - crop_size) // 2
                start_x = (orig_w - crop_size) // 2
                cropped_frame = frame[start_y:start_y+crop_size, start_x:start_x+crop_size]

                img_resized = cv2.resize(cropped_frame, (640, 640))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                np.copyto(input_buffer, img_rgb.reshape(input_shape))

                configured_infer_model.run([bindings], 1000)

                scores = output_buffers['yolov8n/activation1'][0].flatten()
                dfl = output_buffers['yolov8n/concat14'][0]

                boxes = decode_boxes(dfl, anchors, strides)
                mask = scores > THRESHOLD
                filtered_boxes = boxes[mask]
                filtered_scores = scores[mask]

                indices = cv2.dnn.NMSBoxes(filtered_boxes.tolist(), filtered_scores.tolist(), THRESHOLD, IOU_THRESHOLD)

                # Collect current raw boxes
                current_boxes = []
                current_scores = []
                if len(indices) > 0:
                    for i in indices.flatten():
                        x, y, w, h = filtered_boxes[i]
                        x1 = int(x * crop_size / 640)
                        y1 = int(y * crop_size / 640)
                        x2 = int((x + w) * crop_size / 640)
                        y2 = int((y + h) * crop_size / 640)

                        if (x2 - x1) > crop_size * 0.85 and (y2 - y1) > crop_size * 0.85:
                            continue
                            
                        current_boxes.append([x1, y1, x2, y2])
                        current_scores.append(filtered_scores[i])

                # Feed to Smoother
                smoothed_tracks = smoother.update(current_boxes, current_scores)

                # Draw Smoothed Tracks
                for track in smoothed_tracks:
                    x1, y1, x2, y2 = track['box']
                    score = track['score']
                    
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(crop_size, x2), min(crop_size, y2)

                    cv2.rectangle(cropped_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"Tamarind: {score:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(cropped_frame, (x1, y1 - 20), (x1 + tw, y1), (0, 255, 0), -1)
                    cv2.putText(cropped_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                ret, encoded_image = cv2.imencode('.jpg', cropped_frame)
                if ret:
                    with frame_condition:
                        output_frame = encoded_image.tobytes()
                        frame_condition.notify_all()

def main():
    inference_thread = threading.Thread(target=run_inference_loop)
    inference_thread.daemon = True
    inference_thread.start()

    try:
        address = ('0.0.0.0', PORT)
        server = StreamingServer(address, StreamingHandler)
        print(f"\n✅ Server started! Go to: http://192.168.31.68:{PORT}/")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")

if __name__ == "__main__":
    main()