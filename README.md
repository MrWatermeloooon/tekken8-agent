# Tekken 8 Agent

A reinforcement-learning bot for Tekken 8. A CUDA simulator trains one policy that plays all 41
sourced fighters with their full move lists. The same policy then plays the real game in offline
modes, from screen capture through a virtual controller.

> [!WARNING]
> **Experimental and unfinished.** The simulator, trainer and live tools work, but the simulator
> runs on partly provisional data. The bot has not yet been tested in full matches against the
> real game. Simulator win rates are not real-game strength.

> [!IMPORTANT]
> The bot never reads or modifies the game's memory or files. It sees only what is on screen and
> plays only through a virtual controller. Use it only in offline modes (Practice, local versus)
> where automation is allowed.

## How it works

```text
 move data (6,393 moves, 41 fighters)            screen capture (60 fps)
              |                                           |
   move compiler + binder                  pose tracker, HUD and Practice readers
              |                                           |
   frame-stepped combat engine                screen observation (same features
   (one CUDA/C++ source, bitwise parity)       the trainer used, with its noise)
              |                                           |
   PPO self-play, 32,768 fights at once                   |
              |                                           |
              +-------------> one policy <----------------+
                                   |
                 scores every legal move of the fighter
                                   |
                     virtual Xbox pad (ViGEm) -> Tekken 8
```

- **One policy, every fighter.** Each fighter's moves are encoded by their properties (startup,
  recovery, advantage, hit levels, damage, crush, Heat and Rage use, and more). The policy scores
  every move that is legal right now and picks one. It learns from these properties, not from move
  IDs, so it can learn its own combos.
- **The engine is one source for CPU and GPU.** The frame step is written once as
  `__host__ __device__` code. The CPU engine and the CUDA simulator run it with bitwise-identical
  results (checked on randomized fights with `--fmad=false`).
- **Trained the way it will play.** The live bot is trained only on what the screen can show:
  positions, posture, health, recoverable health, its own move in progress and the opponent's
  pose. The live setup's flaws are simulated too: position noise, misreads, 2 to 6 frames of
  capture latency, a 12-frame perception delay and 8-frame button holds. A policy trained without
  this noise lost badly when tested with it.

## Status

| Part | State |
|---|---|
| Move data | 6,393 moves for 41 fighters (Bob has no source data). About 98.7% bind to the engine; the 81 that don't are listed by `t8_v2_full_move_inspect --all --list-unbound`. |
| Combat engine | Launches, juggles, walls, floors, scaling, Heat, Rage, armor, crushes, parries, throws and throw breaks, recoverable health, orthogonal mode+stance (`NSS`, `WAR`), back-turned states, opponent-posture gates (`OTG`, wall-splat, airborne), and unblockable lows (`ubl`). Much geometry (range, tracking, active frames) still uses stand-in values. |
| Training | Main v4 run: 44.4B steps, screen-only observation with live noise (`full-move-screen-noise-151-v4`). Screen contract `v5` (`full-move-screen-noise-151-v5`, plus screen+memory `full-move-screen-noise-m-241-v5`) exposes opponent-move features 50–55; CUDA PPO now runs at ~1.0M steps/s live (~1.09M steps/s benchmark) on an RTX 5070 Ti with TF32. |
| Practice validation | 2,190 moves confirmed in the game (startup and damage) across 30 base-roster fighters (10 unowned DLC fighters are auto-skipped; `devil-jin` and `zafina` still pending). |
| Live perception | Pose tracking, posture, health, recoverable health, and debounced Heat gauge tracking (`HudTracker`) work; distance is calibrated to 0.28 m RMS. Heat features stay disabled in `v5` until verified on live match captures. |
| Opponent-move recognizer | Temporal 1D-CNN (`TemporalRecognizer`, 138 skeletal motion channels including root lunge/hip-drop) wired into live screen observation features 50–55 (`LiveMoveRecognizer`). Trained on 106K windows across the base roster (unseen moves): attack recall 0.91, level accuracy 0.57 (macro 0.44, high 0.51, throw 0.45), timing MAE 5.5 frames. |
| Full matches in the real game | Not done yet. |

### What the experiments showed

Each comparison is a fork of the same run, trained for the same number of steps, then played
head-to-head in the simulator over several seeds.

- **Entropy floor 1.0** beat 1.5 in 70% of games. 0.5 won more often (79%) but leaned on one move.
- **Training with live noise** is essential: in noisy fights the noise-trained policy won 86%
  against a clean-trained one.
- **Screen-only observation** costs a lot without the opponent's move: the screen-only bot won
  only about 6% against a noise-trained bot that sees everything. That missing input is what the
  move recognizer is for.
- **A memory of recent moves** and **self-play scenarios** gave no measurable gain. They are kept
  as opt-in flags.
- **Deeper networks** (3 layers, or separate heads) gave nothing at 5B steps and ran 25% slower,
  so the policy stays at 2 × 512.

## Repository layout

| Path | Contents |
|---|---|
| `include/t8_v2/`, `src/*.cpp`, `src/*.cu` | Combat engine, CUDA simulator, PPO, trainers, arena, inspect tool, T8Train launcher |
| `src/t8_agent/moves/` | Move compiler, command-notation parser, legality, validation and provenance |
| `src/t8_agent/live/` | Live runtime: observation builder, move recognizer, Practice panel and HUD readers, menu automation |
| `src/t8_agent/io/` | Screen capture, pose tracker, virtual-controller backends (Windows and Linux) |
| `config/`, `contracts/` | Live screen calibration example (`live_screen.example.yaml`) and contract fixtures |
| `data/characters/` | Saved move sources per fighter |
| `data/generated/` | Compiled catalog, engine bindings, stances and candidate lists |
| `data/character_modules/` | Stance and resource state machines per fighter |
| `data/validation/` | Moves confirmed in Practice mode, with provenance |
| `scripts/` | Training, visualizers, calibration, move validation, data collection, live play |
| `tools/` | Catalog building, evaluation, ranking, sweeps, recognizer training |
| `tests/`, `benchmarks/` | C++, CUDA and Python tests; throughput benchmarks |

## Requirements

- Windows 10 or 11 with Visual Studio 2022 (Desktop development with C++), or Linux with GCC 13+
- NVIDIA GPU and CUDA Toolkit 12.8+ (13.x tested; Blackwell needs 12.8+)
- CMake 3.24+ and Python 3.10+

For live play you also need Tekken 8 and the ViGEmBus driver (Windows) or `uinput` access (Linux).
Install Python live packages with `.[live]` on Windows (`dxcam`, `opencv-python`, `keyboard`,
`vgamepad`, `torch`) or `.[live-linux]` on Linux (`evdev`, `mss`, `opencv-python`, `keyboard`,
`torch`). Optional extras `.[viz]` (`pygame`, for the desktop visualizers and headless visualizer
test) and `.[pose]` (`ultralytics`, for YOLOv8n-pose tracking with `models/yolov8n-pose.pt`
downloaded into `models/`) are also defined in `pyproject.toml`. Pretrained `.t8ppo` checkpoints
and `models/` weights are gitignored and not bundled in this repository.

## Build and test

Create `.venv` **before** configuring CMake so CTest detects `pytest` and registers the Python and
visualizer tests.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install -e ".[dev,live,viz,pose]"

cmake -S . -B build-gpu -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-gpu --config Release --parallel
ctest --test-dir build-gpu -C Release --output-on-failure
.venv\Scripts\python.exe -m pytest tests -q
```

**Linux:**
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]" pygame

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89-real;120"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
.venv/bin/python -m pytest tests -q
```

Use the architecture of your GPU (`120` is the RTX 50 series). Without CUDA,
`-DT8_V2_ENABLE_CUDA=OFF` builds and tests only the CPU parts. If you compiled with CUDA on a
machine without a GPU, run `ctest --test-dir build-gpu -C Release -LE gpu --output-on-failure`.

`run_all_tests.bat` runs everything that doesn't need the game, one step after another: build,
C++ and Python tests, CPU-only build, data reproducibility, Compute Sanitizer and training smokes.
It prints a PASS/FAIL summary and writes logs to `test_logs/`. Tests that need a GPU have the
CTest label `gpu`.

## Training

Run `T8Train.exe` from the repository root. On first run it writes `training.ini`, then trains
one policy for all fighters in `runs/train_all`. It resumes automatically, keeps the PC awake,
writes `runs/train_all/launcher.log`, and serves a live HTML dashboard at
`runs/train_all/dashboard.html`. Keys while it runs:

| Key | Action |
|---|---|
| `V` | Open the fight visualizer on the current champion |
| `N` | Open the neural-network visualizer |
| `C` | Rank the champion's characters (which it plays best) |
| `Q` | Save a checkpoint and quit |

Every 500M steps the newest checkpoint plays the current champion. It is promoted at 53% or
better; after two results under 45%, training rolls back to the champion.

The defaults in `training.ini` are the winners of the experiments above:
- PPO: 32,768 environments, minibatch 16,384, 2 × 512 network, learning rate 5e-4 annealed to
  1e-4, TF32, entropy floor 1.0;
- self-play with an annealed opponent pool;
- screen observation with live noise, 8-frame holds and 12-frame perception delay.

The trainer can also be run directly:

```powershell
build-gpu\Release\t8_v2_full_move_train.exe --help
```

Useful options:
- `--fork CHECKPOINT` starts an A/B branch from an existing run;
- `--memory`, `--live-noise`, `--screen-observation` and `--self-play-scenarios` toggle the
  experimental inputs;
- `--exploit-target CHECKPOINT` trains a best response against a frozen policy.

## Evaluating

```powershell
build-gpu\Release\t8_v2_full_move_arena.exe --allow-provisional --mixed --sample `
  --perception-delay 12 --hold-frames 8 --output arena.csv a.t8ppo b.t8ppo
python tools\rank_checkpoints.py arena.csv            # Bradley-Terry ranking with bootstrap intervals
python tools\character_ranking.py --run runs\train_all # which fighter the policy plays best
python tools\fundamentals.py --run runs\train_all      # throws, throw breaks, punishes, counter-attacks
python tools\move_usage.py --run runs\train_all        # how varied the policy's move choice is
build-gpu\Release\t8_v2_full_move_inspect.exe --all --blockers
```

Scripted bots are no longer a useful benchmark, because trained policies beat every tier almost
100% of the time. Strength is measured head-to-head in the arena across several seeds.

Throughput benchmarks (`t8_v2_full_move_benchmark`, `t8_v2_training_benchmark`,
`t8_v2_gpu_benchmark`) are built in `build-gpu\Release\` and can also be run via
`python tools\run_isolated_benchmarks.py`.

## Move data & patch updates

After editing or fetching updated character frame data (for a Tekken 8 patch), rebuild the
generated catalog and engine bindings (CI verifies reproducibility against `data/generated/`):

```powershell
python tools\patch_update.py jun --fetch --apply      # diff & apply an upstream patch snapshot
python tools\compile_full_move_catalog.py             # rebuild data/generated/full_move_catalog.*
python tools\export_full_combat_bindings.py           # rebuild data/generated/full_combat_bindings.csv
```

## Visualizers

```powershell
.venv\Scripts\python.exe scripts\visualizer.py --run runs\train_all
network_visualizer.bat
```

`visualizer.py` opens a desktop window where the champion fights itself across random matchups.
It shows a Tekken-style HUD, the move names and frame data, and the policy's top choices with
their probabilities. Keys: `Space` pause, `1/2/3` speed, `N` next match, `G` greedy/sampled,
`P` policy overlay, `Esc` quit.

`network_visualizer.bat` shows the policy as a classic node-and-edge network, lit up by each real
decision. It reloads automatically when a new champion appears. Keys: `W` live/weights, `Space`
pause, `N` next matchup, `Esc` quit.

## Real game (offline only)

Start Tekken 8 in Practice mode and unplug your own controller; the virtual pad takes over.
Copy `config/live_screen.example.yaml` to `config/live_screen.yaml` and calibrate screen regions
first (with `scripts/calibrate_live_screen.py` and `scripts/controller_calibration.py`).

```powershell
.venv\Scripts\python.exe scripts\check_live_setup.py
.venv\Scripts\python.exe scripts\auto_calibrate_distance.py --write-config  # fits screen distance to Practice readout
.venv\Scripts\python.exe scripts\validate_moves.py --character jun --write-ledger
.venv\Scripts\python.exe scripts\measure_move_geometry.py --character jun --write-measurements  # optional: measure real range/pushback/travel
.venv\Scripts\python.exe scripts\collect_characters.py                      # every fighter: validation + pose recordings
.venv\Scripts\python.exe tools\train_move_recognizer.py                     # train TCN opponent-move recognizer
.venv\Scripts\python.exe scripts\live_vision_play.py --dry-run --allow-unvalidated --agent full-move `
  --ppo-checkpoint <path-to-checkpoint.t8ppo> --move-recognizer models\move_recognizer.pt `
  --controlled-character jun
```

- `validate_moves.py` performs each move against the dummy and checks the Practice panel's startup
  and damage against the data. Matching moves are written to `data/validation/`.
- `collect_characters.py` switches fighters through the pause menu using grid-cursor detection and
  name templates (automatically skipping locked DLC slots). For each fighter it validates moves and
  records both fighters' pose skeletons. Progress is kept in `runs/collect_characters/progress.json`
  so a stopped run resumes where it left off (`--reset-failures` retries prior failures).
- `live_vision_play.py` refuses checkpoints whose fighter hasn't passed validation unless both
  `--dry-run` and `--allow-unvalidated` are passed. In the game, `F8` pauses or resumes controller
  output, `F7` flips facing, and `F6` resets live history. Output stops on its own whenever fresh
  frames stop arriving.

Screen regions are set in `config/live_screen.yaml`; `config/live_screen.example.yaml` documents
every key.

## Known limits and next steps

- **Move geometry is provisional.** Range, tracking, active frames and some recovery are stand-in
  values; `scripts/measure_move_geometry.py` automates Practice-mode range/pushback/travel
  measurement into `data/measurements/`. Engine-wide constants (scaling, Heat duration, juggle
  timing) are not measured yet.
- **Practice validation covers 30 base-roster fighters (standing-start moves).** Non-standing setup
  (`FC`, `WS`, `SS`, Heat) is available via `validate_moves.py --include-non-standing` and still
  needs live timing tuning; `devil-jin` and `zafina` remain for standing collection, and 10 unowned
  DLC fighters cannot be validated locally.
- **Train a `v5` policy.** Train a `full-move-screen-noise-151-v5` (or screen+memory
  `full-move-screen-noise-m-241-v5`) policy that uses opponent-move features 50–55.
- **Live Heat gauge integration.** `HudTracker` is hardened against hit flashes and tested, and
  still needs live Practice verification before enabling Heat features (`26–28, 31`) in the screen
  contract.
- **Remaining engine edge cases (81 unbound moves).** Counter-hit-only follow-ups, landing/running
  states, and variable chain-throw breaks are not modeled yet, and Bob has no frame-data source.
- **Full real-game matches** against the CPU and in local versus are the next milestone.

## Author

Branden Agnello ([@MrWatermeloooon](https://github.com/MrWatermeloooon))

Tekken and its characters are the property of Bandai Namco Entertainment. This is an independent
project and is not affiliated with or endorsed by Bandai Namco. Move data comes from community
frame-data sources and the author's own Practice-mode measurements.
