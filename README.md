# Tangle Body · 纏繞體

**Live site: https://expceo.github.io/tangle-body/** (繁體中文) · [English](https://expceo.github.io/tangle-body/en/) · [3D replay](https://expceo.github.io/tangle-body/viewer.html)

An open research notebook: a frozen language model (Qwen2.5-3B) reads its body's state once a second and drives 1,000–10,000 randomly tangled, simulated artificial muscles through a region-based, self-calibrating cerebellum. Chapter 14 of the *New-era Bionics* series.

| Path | What |
|---|---|
| `index.html`, `en/` | write-up with results, charts, video, interactive 3D replay |
| `viewer.html`, `assets/viewer.js` | WebGL replay (three.js) of full-body recordings |
| `data/scenes/` | full-body recordings (`.json` topology + `.bin` int16 positions / uint8 activations) |
| `data/summary.json`, `data/raw/` | metrics and per-episode trajectories + every LLM output |
| `media/` | video, poster |
| `code/` | simulation (`tangle_sim2.py`, `tangle_loop.py`), experiment plan, analysis |

Run: see the *Reproduce* section of the site. Ran on one free Google Colab T4 (≈ 22 min total GPU time for this chapter).

Licences: text, data, figures, video — CC BY 4.0; code — MIT; three.js (`vendor/`) — MIT (see `vendor/THREE_LICENSE`).

## Chapter 15 · Robot dog (tendon-driven quadruped)

[expceo.github.io/tangle-body/dog/](https://expceo.github.io/tangle-body/dog/) · [English](https://expceo.github.io/tangle-body/en/dog/)

A 3.3 kg MuJoCo quadruped with no motors on its legs: 16 spool motors in the torso pull hips and knees through elastic fishing-line tendons. CPG + line-length mapping + co-contraction + vestibular reflex, evolved per line stiffness (soft / nylon / Dyneema), tested with cut tendons, side pushes and rough ground. Code: `code/dog.py` (CPU only). Data: `data/dog/`.
