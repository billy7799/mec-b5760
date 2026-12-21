# MYIR DX-M1 camera implementation plan
Goal: USB people/object detection with same-window face registration and identification.
Architecture: core.py owns alignment/gallery; backend.py adapts installed DX-APP processors and dx_engine; app.py owns Tk and workers. Shell scripts install/check/run; README_KO explains target testing.
Spec: design.md
Constraints: Ubuntu 22.04 Python 3.10; existing DX-RT install unchanged; 1280x720 MJPG default, Sunplus 1bcf:2ccb autodetect.
Review focus: stale registration, multiple people, invalid gallery/model, camera loss, stop/restart worker overlap.
1. Write and run failing gallery/alignment/registration tests. Implement pure core, rerun.
2. Implement SDK adapter using observed official APIs and explicit input metadata checks; no arbitrary tensor decoder.
3. Build responsive main window, status, registration/deletion, camera lifecycle. Verify with synthetic frame source under Xvfb if available.
4. Add install/run/model-download scripts; syntax checks, full tests, package and save zip.
