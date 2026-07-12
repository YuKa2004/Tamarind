# BEFORE (broken — can't skip set_buffer on output)
cm.run([bindings], timeout=1000)
out_buf = bindings.output().get_buffer()   # crash

# AFTER (correct — allocate once, set every frame, read in-place)
out_buf = np.zeros(out_shape, dtype=np.float32)   # once, before loop
# inside loop:
bindings.output().set_buffer(out_buf)             # must set every frame
cm.run([bindings], timeout=1000)
# out_buf is now populated — use directly