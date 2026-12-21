# SimpleRUA

**Contributor:** HITSZ PHANES Lab | **Original code:** https://github.com/zhanxch/SimpleRUA/tree/submit/robodojo-agent-track

**SimpleRUA** is a zero-training, RGB-only, ground-truth-free (GT-free), task-agnostic dual-arm manipulation agent built by **HITSZ PHANES Lab**, pairing a general-purpose reasoning vision-language model (`gpt-6.3-astra`, `reasoning_effort=xhigh`) with a verifiable **Robot-Use Interface (RUI)** over the Model Context Protocol (MCP) for **RoboDojo** and **XPolicyLab**. Operating without learned vision-language-action (VLA) weights, depth sensors, external segmentation models, or simulator oracle states, **SimpleRUA** executes every manipulation task under the exact same frozen system prompt, the verbatim official RoboDojo Detail Description, and an identical 8-tool MCP interface.

---

## Why Open-Loop Robot Interfaces Fail

When general-purpose reasoning VLMs operate physical or simulated robots through conventional pass-through APIs—consuming raw RGB frames and emitting raw end-effector targets—even frontier models capable of strong high-level task reasoning routinely fail on high-precision, contact-rich, and long-horizon manipulation. In sequential decision-making terms, the central failure mode is **compounding execution errors** driven by **belief–reality divergence**: small, unintercepted discrepancies between intended and realized transitions silently accumulate across turns, causing the agent's internal belief about what it perceived, executed, and achieved to drift progressively away from physical reality.

### Root-Cause Attribution Across Three Modalities

In software domains, structured **Agent-Computer Interfaces (ACIs)** (such as SWE-agent) enable reliable multi-step autonomy because digital environments provide deterministic verification via compilers, linters, and test suites. Physical manipulation lacks native digital determinism; across an unverified VLM–robot boundary, belief–reality divergence arises from three modality-level gaps:

- **Vision *(Spatial Grounding Ambiguity & Partial Observability)*** — Projecting 3D workspaces onto 2D RGB images discards metric geometry, leaving pixel-level localization ambiguity and spatial grounding errors undetected before motion commits.
- **Action *(Command–Execution Discrepancy)*** — Commanded Cartesian end-effector poses do not guarantee feasible, continuous, or accurately tracked physical trajectories due to kinematic singularities, discrete inverse-kinematics (IK) branch flips, joint-limit clipping, and controller tracking lag. Passive pass-through APIs neither reject discontinuous solutions prior to execution nor surface tracking residuals afterward.
- **State *(Unverified Post-Conditions)*** — Single-frame post-action RGB observations poorly disambiguate physical contact, grasp retention under load, and subgoal completion under manipulator self-occlusion. Without grounded proprioceptive verification separating commanded motor intent from realized state, the agent plans subsequent steps on false state assumptions.

---

## The Verifiable Principle

Closing these modality gaps requires redefining the **Robot-Use Interface (RUI)** from a passive command wrapper into a **Verifiable Interface**—the physical counterpart to an Agent-Computer Interface:

> **The Verifiable Principle:** Every perception grounding, motor command, and state transition crossing the VLM–robot boundary must be explicitly verifiable—pre-checked before physical commitment or immediately falsifiable upon execution—so physical discrepancies are exposed and resolved within a single turn rather than compounding across horizons.

Crucially, **RUI** maintains a strict architectural boundary between *interface verification* and *agentic policy*, remaining a pure interface rather than a task-specific controller or scripted pipeline:

- **Task-Agnostic** — Exposes identical perception, geometry, motion, and receipt primitives across all tasks without task-specific logic, motion templates, or hand-tuned heuristics.
- **Decision-Free** — Encodes zero task policies; 100% of semantic reasoning, subgoal planning, error recovery, and episode termination resides in the general-purpose VLM.
- **GT-Free** — Operates strictly on calibrated upright RGB images and standard robot joint/gripper proprioception, with zero access to depth sensors, external segmentation models, simulator object poses, or oracle predicates.

---

## SimpleRUA: Three Verification Systems + General VLM

**SimpleRUA** pairs a general-purpose reasoning VLM (`gpt-6.3-astra`, `reasoning_effort=xhigh`) with **RUI**, instantiating the Verifiable Principle into three modality-aligned **Verification Systems** across the MCP boundary:

```text
+-----------------------------------------------------------------------------------+
|                                     SimpleRUA                                     |
|                                                                                   |
|  +-----------------------------------------------------------------------------+  |
|  |                General-Purpose Reasoning VLM (gpt-6.3-astra)                |  |
|  |       Task Decomposition   |   Spatial Grounding   |   Error Recovery       |  |
|  +--------------------------------------^--------------------------------------+  |
|                                         |  8-Tool MCP Interface                   |
|  +--------------------------------------v--------------------------------------+  |
|  |         RUI (Verifiable Robot-Use Interface: Task-Agnostic, GT-Free)        |  |
|  +-------------------------+-------------------------+-------------------------+  |
|  |  1. Vision Verification |  2. Action Verification |  3. State Verification  |  |
|  |   Calibrated RGB Grids  |   0-Step IK Pre-Checks  |  Grasp/Place Primitives |  |
|  |   3D->2D Reprojection   |   URDF IK & Joint Limits|   Measured Jaw & TCP    |  |
|  |   Epipolar & Ray-Plane  |   Branch-Flip & Watchdog|   Receipts & RGB Check  |  |
|  +-------------------------+------------^------------+-------------------------+  |
+-----------------------------------------|-----------------------------------------+
                                          |  Public get_obs / take_action / is_episode_end
                        +-----------------v-----------------+
                        |     Dual-Arm Robot Embodiment     |
                        |      (RoboDojo / XPolicyLab)      |
                        +-----------------------------------+
```

- **Vision Verification System** *(Pre-Action Spatial & Geometric Verification)* — Verifies 3D spatial targets purely from public RGB observations and static ARX-X5 hardware camera calibration prior to motion commitment through multi-view pixel coordinate grids (`observe(overlay_grid=True)`), zero-step high-resolution ROI crops with 3D→2D world-point reprojection overlays (`zoom_inspect`), and analytical calibrated RGB geometry (`measure_geometry`: epipolar patch matching `locate_3d` reporting `ncc_score` and `confidence_margin`, two-view `triangulate` reporting `ray_gap_m` and `reproj_err_px`, plane intersections `ray_plane` / `batch_ray_plane`, Kabsch rigid alignment `planar_transform` reporting `rms_residual_m`, and `project_3d_to_2d`).
- **Action Verification System** *(Pre-Execution Kinematic & Runtime Execution Verification)* — Verifies kinematic feasibility, joint-space continuity, and trajectory tracking strictly from public ARX-X5 hardware specs (`X5A.urdf` joint limits and `5.0 rad/s` actuator velocity limit at `25 Hz`) via client-side pure-CPU DLS IK (`check_reach`), URDF joint-limit and physical branch-flip (`> π/2 rad`) checks, smooth hardware-matched `autoretime` interpolation (`execute_chunk`), pure public `joint` action dispatch (`TASK_ENV.take_action`), and a runtime `>4 cm` TCP tracking-error watchdog abort.
- **State Verification System** *(Post-Condition Proprioceptive & Visual Verification)* — Verifies physical contact, grasp retention, and placement outcomes through closed-loop primitives (`pick_and_verify`, `place_and_release`, `execute_joint_hold`) with fixed-dwell jaw closure and guarded lift/retreat, public `obs["state"]` proprioception (achieved TCP and gripper opening), structured execution receipts (`ari.receipt.v1`), and post-action multi-view visual confirmation before episode completion.

---

## 8 Task-Agnostic MCP Tools

Every episode across all RoboDojo tasks exposes the same 8 MCP tools:

1. `observe` — Multi-view upright RGB (`head`, `wrist_l`, `wrist_r`) from public `TASK_ENV.get_obs()` with optional pixel grid overlay, static ARX-X5 hardware camera calibration (`ari.manifest.v1`), and public `obs["state"]` robot proprioception.
2. `zoom_inspect` — Zero-step high-resolution pixel ROI crop labeled in full-frame `(u, v)` coordinates with optional 3D→2D world-point reprojection overlays.
3. `measure_geometry` — Zero-step calibrated RGB geometry: `locate_3d`, `triangulate`, `ray_plane`, `batch_ray_plane`, `planar_transform`, and `project_3d_to_2d`.
4. `check_reach` — Zero-step client-side URDF IK reachability and arm/approach preset pre-checker (`auto`/`left`/`right`, `down`/`down45`/`forward`).
5. `execute_chunk` — Guarded dual-arm trajectory execution (up to 48 steps at 25 Hz via `targets`, `segments`, `actions`, or `return_home`) with hardware-matched `autoretime`, URDF limit / branch-flip checks, and `>4 cm` TCP watchdog.
6. `execute_joint_hold` — IK-free stationary joint hold and gripper actuation/settling (up to 48 steps, logged to `actions.jsonl`).
7. `pick_and_verify` — Closed-loop approach, fixed-dwell grasp, and guarded lift primitive with `down→down45` reach fallback and measured jaw-width proprioception.
8. `place_and_release` — Closed-loop transport, descend, release/settle, and vertical retreat primitive with `down→down45` reach fallback.

---

## Quick Start & Official XPolicyLab Deployment

### 1. Offline Conformance Tests (No GPU or API Key Required)

```bash
pip install -e ".[dev]" -c deploy/robodojo_xpolicylab/constraints-offline-tested.txt
pytest -q tests/
```

### 2. Install into `RoboDojo/XPolicyLab`

1. Copy or symlink `deploy/robodojo_xpolicylab/` into `RoboDojo/XPolicyLab/policy/SimpleRUA/`:
   ```bash
   ln -sfn /path/to/SimpleRUA/deploy/robodojo_xpolicylab RoboDojo/XPolicyLab/policy/SimpleRUA
   ```
2. Install **SimpleRUA** (`robot-use-interface`) and lightweight MCP runtime dependencies into the RoboDojo Python environment, and ensure the official Codex CLI (`@openai/codex`) is installed on the evaluation host:
   ```bash
   bash RoboDojo/XPolicyLab/policy/SimpleRUA/install.sh /path/to/robodojo/python /path/to/SimpleRUA
   npm install -g @openai/codex
   ```
3. When opening a PR to `XPolicyLab/XPolicyLab`, register `"SimpleRUA"` in `CUSTOM_LOOPS` inside `XPolicyLab/tests/test_adapter_deploy_loops.py` alongside other client-side Agent Track adapters.

### 3. Offline XPolicyLab Wiring Check (`EVAL_ENV_TYPE=debug`)

Verify policy-server and client WebSocket wiring across both plain and encoded observation streams without a GPU, simulator, or API key:

```bash
cd RoboDojo/XPolicyLab/policy/SimpleRUA
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls gpt-6.3-astra arx_x5 joint 0 0 0 <policy_env> <eval_env>
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls gpt-6.3-astra arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

### 4. Official RoboDojo Evaluation (`scripts/robodojo.sh`)

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."

cd RoboDojo
# Single-task evaluation
bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/SimpleRUA \
  --task stack_bowls --ckpt gpt-6.3-astra \
  --env-cfg arx_x5 --action-type joint --seed 0 \
  --policy-gpu 0 --env-gpu 0 \
  --policy-env <policy_env> --eval-env <eval_env>

# Multi-GPU benchmark sweep
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/SimpleRUA \
  --ckpt gpt-6.3-astra --env-cfg arx_x5 --action-type joint --seed 0 \
  --eval-num native \
  --policy-env <policy_env> --eval-env <eval_env> \
  --gpu-ids 0,1,2,3
```

See [deploy/robodojo_xpolicylab/README.md](deploy/robodojo_xpolicylab/README.md) for full adapter settings, split-machine environment notes, and artifact details.

---

## Repository Layout

```text
SimpleRUA/
├── ari/
│   ├── core/
│   │   ├── geometry.py              # Calibrated 2D/3D projection, ray-plane, triangulation, epipolar NCC, Kabsch alignment
│   │   └── schemas.py               # Manifest/receipt schemas (ari.manifest.v1, ari.receipt.v1)
│   ├── adapters/robodojo/           # 8-tool RoboDojo MCP server, hardware URDF IK & camera calibration, closed-loop primitives
│   └── runner/
│       └── codex_runner.py          # Isolated local Codex CLI MCP runner (raw_api_qa.v1 logging, zero secrets on disk)
├── deploy/robodojo_xpolicylab/      # Official XPolicyLab policy adapter (policy_name: SimpleRUA)
└── tests/                           # Offline zero-GPU unit and conformance test suite
```

---

## Configuration & Per-Episode Logs

### Runtime Defaults (`deploy/robodojo_xpolicylab/deploy.yml`)

- **Model & Runner**: Official Codex CLI (`@openai/codex`) invoking `model: gpt-6.3-astra` (`RUI_MODEL`), `reasoning_effort: xhigh` (`RUI_EFFORT`), zero cross-episode state (`experience_mode: none`), `max_wall_seconds: 7200`, `mcp_tool_timeout_sec: 600`, `require_live_detail_description: true`.
- **Execution Isolation**: Each episode launches an ephemeral read-only `codex exec` process (`--ignore-user-config --ignore-rules --ephemeral --sandbox read-only`) with all non-MCP built-in tools disabled and only the local 8-tool SimpleRUA MCP server mounted.
- **Authentication**: Supports either `OPENAI_API_KEY` (+ optional `OPENAI_BASE_URL`) passed strictly via environment variables (never written to disk) or an existing authenticated `CODEX_HOME` (`RUI_CODEX_HOME` / `~/.codex`).

### Per-Episode Audit Artifacts

Each episode writes a self-contained directory under `./results/simplerua/<task>_<timestamp_ns>/` (override via `RUI_RESULT_DIR`):

- `codex-events.jsonl` — Complete sanitized Codex CLI JSONL event stream.
- `api-raw-qa.jsonl` — Episode-level raw request/response summary (`schema: "raw_api_qa.v1"`, API keys excluded).
- `messages.json` — Full multi-turn agent conversation transcript.
- `prompt_system.txt` & `prompt_detail_description.txt` — Exact frozen system prompt and verbatim official RoboDojo Detail Description used for the episode.
- `commands.jsonl` — Write-ahead pre-physics command requests paired with post-step execution results and observation paths.
- `actions.jsonl` — All 25 Hz joint-space commands dispatched to the simulator (including stationary `execute_joint_hold` steps).
- `xpolicylab_episode_summary.json` — Episode completion summary and resolved `effective_config`.

---

## License

Released under the [MIT License](LICENSE) (`HITSZ PHANES Lab`).
