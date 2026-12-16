# ChiliTPU: Applying Dynamic Partitioning to Systolic Arrays to Achieve Blazing Speeds

A multi-tenant INT8 systolic array accelerator that runs two neural networks at once on one
12 × 12 array. It is built in SystemVerilog and runs on a Digilent Zybo Z7-20 (Zynq-7020). The
Arm Cortex-A9 loads each network's weights and input over AXI. A hardware partition controller
then splits the array between the two networks while they run.

We started from Reshadi and Gregg's dynamic array partitioning, *Dynamic Resource Partitioning
for Multi-Tenant Systolic Array Based DNN Accelerator* (Euromicro PDP 2023,
[arXiv:2302.10806](https://arxiv.org/abs/2302.10806)), and rebuilt it on the same board as our
point of comparison. **Two LeNet-5s finish in 15,662 cycles: 1.93× faster than our rebuild of
the paper's scheme and 2.74× faster than our single-tenant baseline.** Each layer's output
matches the INT8 golden model bit for bit.

CPE 5350 final project. Team: Long ([@hhlong7](https://github.com/hhlong7)), Carter Oates,
Phuong Nguyen, Andrew Tran.

## Demo

[![ChiliTPU demo: two networks sharing one systolic array](results/figures/video/chilliTPU_cover.png)](results/figures/video/chilliTPU_two_networks.mp4)

**[Watch the video (MP4, 112 s)](results/figures/video/chilliTPU_two_networks.mp4)**. It
follows two LeNet-5s from the Arm core into the TPU and back: network A reads a 7 and network B
a 2. Then network B is swapped for a smaller workload, so you can watch the split move.
[results/figures/video/](results/figures/video/) also has an HTML version you can scrub through.

## What we changed

![The array as 4 slices of 3 columns, and the four partition modes](results/figures/slides/05_slices_and_modes.png)

- **Four slices of three columns.** Each network gets 1, 2, 3 or 4 slices, and the split is
  decided again at every output tile, not once per layer.
- **One feed per network.** In the paper's scheme, the two partitions share one input path, so
  only one can stream at a time. Here each network has its own feed and both stream together.
- **Weight loading overlapped with compute.** Each PE holds a spare (shadow) weight register.
  The next tile's weights load while the current tile computes, then swap in. The paper shares
  wires for weights and partial sums, so it cannot overlap the two.
- **A dynamic split rule without a divider.** If A has more than twice B's work left, A gets
  3 slices and B 1. If B has more than twice A's, B gets 3. Otherwise each gets 2. A network
  never gets more slices than its tile can use, and spare slices go to the other network.

The `MODE` register picks the scheme at run time, so one bitstream gives every comparison
point. 0 is sequential, 1 is the paper's shared feed, 2 is an equal split and 3 is the dynamic
split.

## Results

All cycle counts run from `CTRL.START` to `DONE` at 50 MHz. Board counts equal the RTL
simulation exactly.

### Two LeNet-5s at once, measured on the board

| Design | Cycles | Time | Speedup | PE utilization | Energy per inference | LUTs |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (one network at a time, no partitioning) | 42,864 | 857 µs | 1.00× | 9.1% | 682 µJ | 17,271 (32%) |
| Paper's scheme, rebuilt on our board | 30,216 | 604 µs | 1.42× | 12.9% | 535 µJ | 24,095 (45%) |
| **ChiliTPU** | **15,662** | **313 µs** | **2.74×** | **25.0%** | **278 µJ** | 24,346 (46%) |

Cycles, LUTs and PE utilization are measured. Energy is estimated: Vivado's vectorless power
times the measured run time, divided by 2 inferences. Both networks predict correctly, and
LeNet-5 is 98.46% accurate on MNIST in both float and INT8.

![Cycles to finish two LeNet-5s](results/figures/slides/07_chart_cycles.png)

### Where the 1.93× comes from

![Where the speedup over the paper comes from](results/figures/slides/08_chart_waterfall.png)

| Same bitstream, two LeNet-5s on the board | Cycles |
|---|---:|
| Sequential: one network, then the other (mode 0) | 22,431 |
| Equal split, weight-load overlap off | 27,365 |
| Equal split, overlap on (mode 2) | 15,662 |
| Dynamic split, overlap on (mode 3) | 15,662 |

Two copies of LeNet-5 always have the same work left, so the dynamic split picks 2 + 2, exactly
like the equal split.

### Utilization, energy and cost

![Share of the 144 PEs doing useful work](results/figures/slides/09_chart_utilization.png)

![Energy per inference](results/figures/slides/11_chart_energy.png)

![LUTs after place and route](results/figures/slides/10_chart_luts.png)

Compared with the paper's scheme, ChiliTPU costs 251 more LUTs and the same 94 BRAM36 and 24
DSPs. Both close timing at 50 MHz.

### Two different networks: LeNet-5 + a layer mix

![LeNet-5 + a layer mix](results/figures/slides/12_chart_dynamic_vs_equal.png)

| Mode | LeNet-5 done | Layer mix done | Both done |
|---|---:|---:|---:|
| Sequential | 11,215 | 18,071 | 18,071 |
| Paper's shared feed | 15,667 | 13,870 | 15,667 |
| **Equal split** | 14,111 | 9,795 | **14,111** |
| Dynamic split | 14,406 | 11,606 | 14,406 |

With uneven work, the dynamic split moves slices to the network with more work left, and gives
every slice to LeNet-5 once the mix is done. Each move first drains the slices being handed
over, so on this pair it ends 2% behind the equal split. One feed per network matters more than
the split rule. Source: RTL simulation, [results/m4.md](results/m4.md).

Full tables are in [results/report.md](results/report.md), regenerated by
`python3 sw/py/analyze.py`. They cover Vivado synthesis and implementation, timing, power, area
per module, and the design-time cycle model.

## Quick start (Mac)

```bash
python3 -m pip install -r requirements.txt
make help
make sim TB=smoke      # UVM smoke test in Verilator
make lint              # lint all RTL
make report            # rebuild results/report.md
```

To lint only the PE and systolic array with Verilator (Bash on Mac/Linux or the MSYS2 UCRT64
shell on Windows):

```bash
bash scripts/lint.sh                 # both modules; fails if either fails
bash scripts/lint.sh pe              # PE only
bash scripts/lint.sh systolic_array  # array, including its PE dependency
```

Terminal synthesis and directed simulation (Bash or MSYS2 UCRT64):

```bash
bash scripts/synth.sh                 # Vivado synthesis: PE and default 12x12 array
bash scripts/synth.sh pe              # PE only; or use systolic_array
bash scripts/run_tb.sh                # all six directed test configurations
bash scripts/run_tb.sh 12 12          # one array configuration
bash scripts/run_tb.sh 2 3 4 16       # ROWS COLS DATA_W PSUM_W
```

Synthesis requires Vivado. The script detects standard Windows installs or accepts
`VIVADO=/path/to/vivado`. Set `FPGA_PART` and `CLK_PERIOD_NS` to override the Zybo Z7-20 part
(`xc7z020clg400-1`) and 10 ns clock. Checkpoints, netlists, and utilization/timing reports go to
`build/synth/<top>/`. Timing reports are unplaced synthesis estimates. Install Vivado's
Zynq-7000 device support for the Zybo target. Stock Yosys cannot read this array's unpacked
ports directly. Tests require Icarus Verilog (`iverilog` and `vvp`); compile and run logs go to
`build/systolic_array/<configuration>/`.

Without Bash, run synthesis from a Vivado command prompt or PowerShell with Vivado on `PATH`:

```text
vivado -mode batch -source scripts/synth.tcl -tclargs all xc7z020clg400-1 10
```

Building the bitstreams and running them on the board: [docs/board-runbook.md](docs/board-runbook.md).

## Documentation

- **Plan, schedule, and task list:** [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Multi-tenant design:** [docs/m4-design.md](docs/m4-design.md)
- **Datapath memory layout and controller interface:** [docs/datapath.md](docs/datapath.md)
- **Register map:** [docs/regmap.md](docs/regmap.md)
- **Original brief:** [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md)
- **Decisions and results:** [results/log.md](results/log.md)

## Layout

| Folder | What lives there |
|---|---|
| `spec/` | `regmap.yaml`: registers and layer descriptor (source of truth) |
| `sw/py/` | Golden model, quantization, vector generation, cycle model, analysis |
| `rtl/` | Synthesizable SystemVerilog (`rtl/pkg/dnn_pkg.sv` holds shared parameters) |
| `tb/` | `common/` shared UVM kit, one UVM env folder per RTL module, `smoke/` |
| `fw/` | Bare-metal C for the Arm core |
| `fpga/` | Vivado batch Tcl and constraints (run on the Vivado PC) |
| `scripts/` | Test runners, generators, and the figure and video scripts |
| `third_party/` | Accellera UVM 2020.3.1 (pinned) |
| `results/` | Reports, decision log, board logs, figures, and the demo video |
