#!/usr/bin/env python3
"""DEBUG SCRIPT v2 — single camera instance"""

import cv2
import numpy as np
import time
from picamera2 import Picamera2
from hailo_platform import VDevice

HEF_PATH = "tamarind_v3.hef"
INPUT_W  = 320
INPUT_H  = 320

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
))
picam2.start()
time.sleep(2)

print("=" * 60)
print("STEP 1: CAMERA FORMAT CHECK")
print("=" * 60)
frame = picam2.capture_array()
print(f"frame.shape      : {frame.shape}")
print(f"frame.dtype      : {frame.dtype}")
print(f"frame.min/max    : {frame.min()} / {frame.max()}")
print(f"channel 0 mean   : {frame[:,:,0].mean():.2f}")
print(f"channel 1 mean   : {frame[:,:,1].mean():.2f}")
print(f"channel 2 mean   : {frame[:,:,2].mean():.2f}")

cv2.imwrite("/tmp/test_raw.jpg", frame)
cv2.imwrite("/tmp/test_bgr2rgb.jpg", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
print("Saved /tmp/test_raw.jpg  (no conversion)")
print("Saved /tmp/test_bgr2rgb.jpg  (BGR->RGB applied)")

print()
print("=" * 60)
print("STEP 2: MODEL OUTPUT SHAPE + RAW VALUES")
print("=" * 60)

with VDevice() as vdevice:
    infer_model = vdevice.create_infer_model(HEF_PATH)
    infer_model.set_batch_size(1)

    inp_shape = infer_model.input().shape
    out_shape = infer_model.output().shape

    print(f"input  name/shape : {infer_model.input().name} {inp_shape}")
    print(f"output name/shape : {infer_model.output().name} {out_shape}")
    print(f"output ndim       : {len(out_shape)}")

    with infer_model.configure() as cm:
        for trial in range(3):
            raw = picam2.capture_array()
            # Convert BGR->RGB for model since ch2 is highest (BGR output confirmed)
            rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            inp = cv2.resize(rgb, (INPUT_W, INPUT_H)).astype(np.uint8)

            bindings = cm.create_bindings()
            bindings.input().set_buffer(inp)
            out_buf = np.empty(out_shape, dtype=np.float32)
            bindings.output().set_buffer(out_buf)
            cm.run([bindings], timeout=1000)

            flat = out_buf.flatten()
            print(f"\n--- Trial {trial+1} ---")
            print(f"out_buf.shape  : {out_buf.shape}")
            print(f"out_buf.ndim   : {out_buf.ndim}")
            print(f"flat[0:30]     : {np.round(flat[:30], 4).tolist()}")
            print(f"flat min/max   : {flat.min():.4f} / {flat.max():.4f}")
            print(f"values > 0.25  : {(flat > 0.25).sum()} elements")
            print(f"values > 0.9   : {(flat > 0.9).sum()} elements")
            time.sleep(0.1)

picam2.stop()
print()
print("=" * 60)
print("PASTE EVERYTHING ABOVE THIS LINE")
print("=" * 60)