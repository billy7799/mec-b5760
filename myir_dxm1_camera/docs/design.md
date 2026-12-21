# MYIR DX-M1 USB camera demo
Ubuntu 22.04 / MYC-LR3576. Main window: scalable live view, fixed right registration panel with face preview, name entry, register and delete buttons, gallery, status and start/stop. YOLOv5-s → person gate → full-frame SCRFD with person association → five-point alignment → ArcFace IResNet-50 (MS1M) on DX-M1. Full-frame SCRFD avoids repeated face passes for every person. CPU handles camera MJPEG decode, image transforms and SDK postprocessing; no RGA dependency.

Registration uses a fresh single face, a usable aligned crop and normalized embedding. Multiple faces or multiple people disable registration. Explicit confirmation precedes overwriting a name or deleting. Gallery is a local atomic JSON file bound to the ArcFace model SHA256. All Tk operations stay on main thread; capture uses a bounded-shutdown process and inference uses a worker and bounded latest-frame transfer. Show only processed frames with their matching annotations; no stale bounding boxes over newer frames.

Only one sensible approach for the requested UI: integrate registration directly in the main window. A popup would obscure the preview and repeat the previous focus problem. User requested the proposed name registration/identification functionality on 2026-11-10.

Model review: default changed to IResNet-50 MS1M based on the current official Zoo LFW/throughput tradeoff. Explicit recognition model path supports the other 112x112 RGB uint8 ArcFace variants with a new gallery.
