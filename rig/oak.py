"""Minimal OAK-1 wrapper (depthai v3): fixed fps, manual exposure/focus, host-synced timestamps.

Frame timestamps come from frame.getTimestamp(), which depthai syncs to the host's monotonic clock,
so they compare directly with time.monotonic() on the GPU machine.
"""
import numpy as np
import depthai as dai
from PIL import Image


class OakCamera:
    def __init__(self, fps=30, cam_size=256, out_size=256, roi=None,
                 exposure_us=3000, iso=800, focus=None, wb_kelvin=None):
        """cam_size: square image the camera outputs (center crop of the sensor).
        roi: optional (x, y, size) square crop inside that image, before resizing to out_size."""
        self.out_size, self.roi = out_size, roi
        self.pipeline = dai.Pipeline()
        cam = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        ctrl = cam.initialControl
        if exposure_us:                      # short exposure = less motion blur; needs bright light
            ctrl.setManualExposure(int(exposure_us), int(iso))
        if focus is not None:                # fixed-focus sensors (OV9782) ignore this
            try:
                ctrl.setManualFocus(int(focus))
            except Exception as e:
                print(f"[oak] manual focus not applied: {e}")
        if wb_kelvin:
            ctrl.setManualWhiteBalance(int(wb_kelvin))
        out = cam.requestOutput((cam_size, cam_size), type=dai.ImgFrame.Type.BGR888i,
                                resizeMode=dai.ImgResizeMode.CROP, fps=float(fps))
        self.q = out.createOutputQueue(maxSize=4, blocking=False)
        self.pipeline.start()

    def get(self):
        """Blocks until the next frame. Returns (rgb uint8 [out,out,3], t_host_monotonic_s, seq)."""
        f = self.q.get()
        img = np.ascontiguousarray(f.getCvFrame()[..., ::-1])    # BGR -> RGB
        if self.roi is not None:
            x, y, s = self.roi
            img = img[y:y + s, x:x + s]
        if img.shape[0] != self.out_size or img.shape[1] != self.out_size:
            img = np.asarray(Image.fromarray(img).resize((self.out_size, self.out_size), Image.BILINEAR))
        return img, f.getTimestamp().total_seconds(), f.getSequenceNum()

    def close(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass
