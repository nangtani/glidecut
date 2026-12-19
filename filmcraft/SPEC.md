# AI Morph Cut for FilmCraft: specification

Status: proposal, written against FilmCraft 0.21.1 (Windows) on 2026-12-17.
FilmCraft has no plugin host yet (README: "No plugins"; craft-extensions puts FilmCraft
at rollout step P11). This document says how an AI Morph Cut should look in FilmCraft, so
that it can be built either as a built-in transition or as a craft-extensions native
extension. The engine, protocol and behaviour are already implemented and tested for
Blender and Kdenlive/Shotcut in this repository.

## 1. What FilmCraft does today (observed, not guessed)

Inspected with `filmcraft-cli` on the demo project:

* `effects.list` has `morph_cut` and `cross_dissolve`, both `kind: VideoTransition`,
  folder `Video Transitions/Dissolve`, **no parameters**.
* `sequence.applyVideoTransition` takes
  `{"clip", "effect", "frames", "edge": "in"|"out", "align": "center"|"start"|"end", "params", "reverse"}`.
* In the saved project (`.fcproj`, JSON) each transition is a record on the track:

```json
{"id": 900011,
 "effect": {"effect": "morph_cut", "enabled": true, "params": {}},
 "start": 1154809656000, "duration": 211891680000,
 "from": 29, "to": 32, "align": "CenterAtCut", "reverse": false}
```

  Times are ticks (254016000000 per second). `cross_dissolve` is stored the same way,
  with only the effect id different. A transition is purely declarative: no cached
  analysis is saved.
* Rendering the middle frame of a 20-frame transition on the demo took 151 ms
  (`morph_cut`) against 44 ms (`cross_dissolve`). The `morph_cut` frame shows
  block-shaped warping, so it computes motion on every frame. This matches PR #811
  (optical-flow warp + blend, no face tracking, no cache).
* `clip.setTimeInterpolation` offers `frameSampling | frameBlending | opticalFlow`.

## 2. The new transition

Add one transition, **`ai_morph_cut`** ("AI Morph Cut"), next to `morph_cut` in
`Video Transitions/Dissolve`. Same record shape, same commands; only the effect id and
parameters are new:

| param | type | default | meaning |
|---|---|---|---|
| `engine` | choice `auto, ai, flow, dissolve` | `auto` | `auto` = AI if a model is installed, else flow |
| `model` | choice from installed models | first installed | e.g. `rife-4.25` |
| `source` | choice `edges, handles` | `edges` | see 2.1 |
| `quality` | choice `draft, full` | `full` | `draft` runs the model at half size for previews |
| `protect_audio` | bool | `true` | the transition never changes audio |

Applying it uses the existing command:

```
filmcraft-cli exec sequence.applyVideoTransition \
  '{"clip":29,"effect":"ai_morph_cut","frames":6,"edge":"out","align":"center","params":{"engine":"auto"}}'
```

### 2.1 Which frames it uses (the key difference from a dissolve)

A dissolve with `CenterAtCut` shows both clips' **handles**, the media past the cut
points. For a jump cut those handles are exactly the words you removed, so they must
never be seen. With `source: "edges"` (the default) the transition behaves like this:

* For a transition of N frames centred on the cut, `take_a = ceil(N/2)` frames come off
  the end of the outgoing clip and `take_b = floor(N/2)` off the start of the incoming
  clip. The timeline length does not change.
* Key frame A is the last outgoing frame **before** the transition. Key frame B is the
  first incoming frame **after** it.
* Output frame i (1..N) is `interp(A, B, t = i / (N + 1))`.
* Audio is untouched (the audio transition, if any, is separate).

`source: "handles"` keeps Premiere-style behaviour (interpolate A(t) toward B(t) through
the handles) for cases where the handles are usable.

This is exactly `glidecut.plan_cut` (`engine/glidecut/core.py`) and what the Blender
and Kdenlive/Shotcut adapters do today.

### 2.2 Caching (required for real-time playback)

An AI model can't run at 25 fps on a CPU. The renderer should therefore:

1. compute the N bridge frames once, when the transition is applied or its inputs
   change;
2. key the cache on `hash(clip A media + out point, clip B media + in point, N, engine,
   model, effects applied below the transition)`;
3. store frames in the media cache (Preferences > Media Cache already exists);
4. until the cache is ready, show `morph_cut` (flow) or `cross_dissolve` as a live
   preview, with a small "analysing" badge on the transition (like Premiere's Morph Cut
   banner);
5. at export, wait for the cache to be ready.

## 3. Engine and process boundary

craft-extensions only allows sandboxed WASM (wasmi, CPU, no imports) or native code in a
**separate process** labelled "full access". An ONNX model plus a runtime does not fit
the WASM sandbox (size limits, no SIMD threads, no GPU), so AI Morph Cut is a **native
helper process**. That is also how EffectCraft's external helpers and the proposed
OpenFX host (#1819) work.

The helper is `python -m glidecut serve` today; a Rust port (the `ort` crate with
OpenVINO/DirectML/CPU) would remove the Python dependency. Protocol: JSON lines on
stdin/stdout, version 1:

```
-> {"op":"hello"}
<- {"ok":true,"name":"glidecut","version":"0.1.0","protocol":1,"engines":["rife","flow","dissolve"]}
-> {"op":"bridge","id":7,"a":"<path>","b":"<path>","frames":6,"engine":"auto",
    "model":"<path.onnx>","out":"<dir>","prefix":"bridge_","format":"png"}
<- {"progress":"RIFE rife-4.25.onnx via CPUExecutionProvider (three)","id":7}
<- {"ok":true,"id":7,"engine":"rife","frames":6,"seconds":4.8,"files":["<dir>/bridge_0001.png", "..."]}
-> {"op":"quit"}
```

Planned for protocol 2: pass frames through shared memory as RGBA f32 (FilmCraft's GPU
frames read back once per key frame), so no files are written.

## 4. Models and hardware (this PC: i5-10300H, Intel UHD, no discrete GPU)

* RIFE v4.x (Practical-RIFE, MIT): the default model. The adapter accepts the common
  ONNX layouts: 3 inputs (img0, img1, timestep), 7-channel concat, or 6-channel concat
  with a fixed t of 0.5 (bisected).
* Execution provider order: OpenVINO, then DirectML, then CPU. Expect roughly
  0.5–2 s per 1080p frame on this CPU (an estimate from published CPU benchmarks, not
  measured here), so a 6-frame bridge takes seconds, which is fine with the cache in 2.2.
* Fallback `flow`: the same warp + blend family as FilmCraft's `morph_cut`, plus
  forward/backward occlusion weights. Pure numpy; about 20 s for 6 frames at 1080p.

## 5. UI

* Effects panel: "AI Morph Cut" under Dissolve. A drop on a cut applies `frames` = 6
  (not the 24/30 default; long morphs warp faces).
* Transition inspector: the params in section 2 plus "Re-analyse" and "Show source frames".
* Transcript editing: after "Remove Filler Words" or "Remove Pauses", offer "Add AI Morph
  Cut to all new cuts" (one `applyVideoTransition` per created edit).

## 6. Acceptance tests (the ones the other adapters already pass)

1. Timeline length unchanged after applying.
2. Audio bit-identical before and after (`max |diff| = 0`).
3. Frames outside the transition unchanged.
4. Every bridge frame is closer to both key frames than the key frames are to each
   other, and monotone from A to B.
5. On the synthetic moving-texture test, `flow` beats `dissolve` by at least 25%
   (measured: 0.032 against 0.050).
6. Undo removes the transition and restores the clip in/out points exactly.

## 7. Where to file it

* storytold/filmcraft#5515: AI interpolation request. Attach this spec.
* storytold/filmcraft#5892: shared plugin system for FilmCraft. Note that this needs
  the "native helper" path.
