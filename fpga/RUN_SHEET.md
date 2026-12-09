# SIENNA on the ZCU104: run sheet

Follow these steps in order at the board. Each step says what you should see. If a step shows something else, stop there and send
back the output: the step number, the command and the full text it printed.

The bundle is `sienna_board_<head>.tar.gz`, made by `sienna_jobs/fpga/sw/make_board_bundle.sh`. It holds:
- the notebook;
- the driver;
- SIENNA's Python models;
- the AD01 model and its input;
- the overlay (`sienna.bit` and `sienna.hwh`), if the bundle was made with one;
- two pure-Python wheels: `tflite` and `flatbuffers`.

`BUNDLE.txt` inside the bundle records:
- the SIENNA head the models come from;
- the overlay's checksums.

The models and the bitstream must come from the same head.

## 0. What you need

| Item | Detail |
|---|---|
| Board | ZCU104 with the official PYNQ image for the ZCU104 (PYNQ 3.x) on its SD card |
| Boot switches | SW6 set to SD boot |
| Connections | Ethernet to your laptop or switch; micro-USB (UART) to the laptop, optional but useful |
| On the laptop | the bundle; an SSH client; a browser |

## 1. Boot and find the board

1. Power the board. The PS "done" LED lights, and after about a minute the board takes an address.
2. Find the address:
   - **Through the UART** (115200 8N1, the second of the four USB serial ports): log in as `xilinx` / `xilinx`, then run
     `ip -4 addr show eth0`.
   - **Direct cable:** set the laptop to `192.168.2.1/24`. The board's address is then `192.168.2.99`.
3. Check: `ssh xilinx@<board>` with password `xilinx` gets you a prompt.

## 2. Copy and unpack the bundle

**Over RustDesk:** first copy the bundle to the computer next to the board with RustDesk's file transfer (the "Transfer file"
button, or drag and drop into the session), then run the `scp` below on that computer.

On the laptop:
```
scp sienna_board_<head>.tar.gz xilinx@<board>:~
```
On the board:
```
cd ~ && tar xzf sienna_board_<head>.tar.gz && cat ~/SIENNA/BUNDLE.txt && ls ~/SIENNA/overlay
```
**You should see:** the head line, and `sienna.bit` and `sienna.hwh` in `overlay/`. If `overlay/` is empty, copy the two files in
from `fpga/runs/<config>/overlay/` with `scp`.

## 3. Python packages (once per SD card)

On the board:
```
sudo -i
source /etc/profile.d/pynq_venv.sh
pip3 install --no-index /home/xilinx/SIENNA/wheels/*.whl
python3 -c "import numpy, tflite, flatbuffers, pynq; print('ok', numpy.__version__, pynq.__version__)"
exit
```
**You should see:** `ok`, then the two versions.

TensorFlow is not needed: the gate is the bit-exact model. Section 3 of the notebook reports "no TensorFlow / tflite_runtime here"
and moves on.

## 4. Software alone (no fabric)

This checks the models and the input on the ARM before touching the overlay. On the board:
```
sudo -i
source /etc/profile.d/pynq_venv.sh
cd /home/xilinx/SIENNA
python3 - <<'EOF'
import sys, time; sys.path.insert(0, "scripts")
import model_runner as mr
m = mr.load_int8_graph("models/ad01_int8.tflite", whole=True)
inp, _ = mr.model_inputs("ad01", "models", 1, 7)
q = mr.quantize_input(inp[0][0], m["in_tensor"])
t = time.perf_counter(); y, st = mr.execute_int8(m, q, None); t = time.perf_counter() - t
print("AD01 software", f"{t*1e3:.1f} ms", sum(s["macs"] for s in st), "MACs, output", y.shape)
EOF
exit
```
**You should see:** one `AD01 software ...` line. Note the time; the notebook's speed table should agree with it.

## 5. The demo notebook

1. In the browser, open `http://<board>:9090`. The password is `xilinx`.
2. Open the notebook: Jupyter's home folder is `/home/xilinx`, so open `SIENNA/fpga/sw/SIENNA_demo.ipynb`.
3. Run **Kernel → Restart & Run All**.

**What each cell should show:**

| Cell | Expected |
|---|---|
| Overlay | `SIENNA int8 N=8 T=4 lanes=8, 1 instance(s), fabric clock 100.0 MHz`. The driver checks the wrapper's VERSION and INFO registers against its own build; a mismatch stops here with the values it read. |
| Model | `ad01: ... operators; input dcase01 slice 0 ...` |
| 1. Software | the time in ms on the ARM, and the MAC count |
| 2. SIENNA | `every layer bit-exact against the model: PASS` and `model output identical to software: True` |
| 3. TFLite | "no TensorFlow / tflite_runtime here" (expected) |
| 4. Speed | software ms, SIENNA wall ms, SIENNA fabric ms, the two speedups, and a bar chart |
| 4. Batch of 40 clips | software and SIENNA times for all 40 clips at once, `identical: True`, and the speedup per clip |
| 5. Live anomaly detection | threshold, `held-out normal clips flagged: 0 of 20`, `faulty clips caught: 40 of 40` (the software model gives exactly this), then `SIENNA scores identical to software on 16 clips: True` and a scatter chart: grey/blue normal clips under the dashed threshold, red faulty ones above |
| 6. Fault severity | two charts: the score rising from 0 to 12 dB, and the detection rate (0% up to 4 dB, then about 10%, 70%, 100%, 100% at 6 to 12 dB) |
| 7. Power | a table of power rails (idle, busy, delta) and the energy per clip, or "power rails not available on this board image" (fine) |
| 8. Summary | one card: the mesh, clock, software and SIENNA times, the batch speedup, bit-exact PASS, the detection result, and the FPGA utilization |
| 9. Scaling | "one instance in this overlay" for a one-instance overlay; a table with every row `True` for a 2- or 4-instance one |

**To run without the browser** (same result, written to a file):
```
sudo -i
source /etc/profile.d/pynq_venv.sh
cd /home/xilinx/SIENNA/fpga/sw
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 SIENNA_demo.ipynb --output SIENNA_demo_run.ipynb
```

## 6. What to send back

- `~/SIENNA/BUNDLE.txt`.
- `SIENNA_demo_run.ipynb`, or a screenshot of each cell's output.
- If a cell failed: its full traceback, plus `dmesg | tail -40`.

## If something goes wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| `Overlay(...)`: "Bitstream not found" or "hwh" | the overlay files are not in `~/SIENNA/overlay/` | step 2 |
| `PermissionError` or `/dev/mem` | not running as root | use `sudo -i` and the `pynq_venv` line; Jupyter already runs as root |
| VERSION / INFO mismatch | the bitstream and `sienna_pynq.py` come from different builds | rebuild the bundle with the right overlay |
| The notebook hangs in cell 2 | a DMA waits for data that never comes | interrupt the kernel and send the traceback; it shows which wait hung, and the STATUS, OUT_BEATS and OUT_SENT registers |
| `layer ... bad` (FAIL) | a layer's codes differ from the model | send the run notebook; the failing layer's tag is printed |
| `ModuleNotFoundError: tflite` | step 3 was skipped | step 3 |
