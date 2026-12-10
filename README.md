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
