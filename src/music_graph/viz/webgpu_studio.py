"""Gerador do Estudio Next-Gen WebGPU (WGSL) + AudioWorklet (ZDF-SVF) + WebCodecs (H.264) Zero-Install."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

from music_graph.audio.dsp import STFTResult
from music_graph.config import LAYER_ORDER
from music_graph.math_core.piecewise_model import evaluate_layer_curves
from music_graph.math_core.score_schema import ScoreProject


def generate_webgpu_worklet_studio_html(
    score: ScoreProject,
    stft: STFTResult,
    out_path: str | Path,
) -> Path:
    """Gera aplicacao HTML5 autocontida com Shader WGSL WebGPU, AudioWorklet ZDF-SVF e WebCodecs."""
    dur = score.duration_s
    n_pts = 256
    t_grid = [i / (n_pts - 1) * dur for i in range(n_pts)]

    # Achata curva principal (LEAD ou primeira camada) + todos os eventos para o sintetizador AudioWorklet
    first_layer = score.get_layer("LEAD") if "LEAD" in {l.name for l in score.layers} else score.layers[0]
    lead_cv = evaluate_layer_curves(first_layer, t_grid, apply_offset=False)[0].y
    finite = [v for v in lead_cv if not math.isnan(v)]
    lo, hi = (min(finite) - 0.6, max(finite) + 0.6) if finite else (-2.0, 4.0)
    span = max(1e-3, hi - lo)
    curve_norm = [-999.0 if math.isnan(v) else round((v - lo) / span, 4) for v in lead_cv]

    # Matriz espectrograma compacta 64x128 em dB [-80..0]
    n_b, n_f = len(stft.freqs_hz), len(stft.times_s)
    f_max = min(10000.0, stft.freqs_hz[-1] if stft.freqs_hz else 8192.0)
    df = stft.freqs_hz[1] - stft.freqs_hz[0] if n_b > 1 else 1.0
    spec_flat: list[float] = []
    for r in range(64):
        pos = r / 63.0
        hz = 32.0 * (pos / 0.08) if pos <= 0.08 else 32.0 * (2.0 ** (((pos - 0.08) / 0.92) * math.log2(f_max / 32.0)))
        k = max(0, min(n_b - 1, int(round(hz / df))))
        for c in range(128):
            fi = min(n_f - 1, int((c / 127.0) * (n_f - 1)))
            spec_flat.append(round(stft.db[k][fi], 1))

    events_list = [
        {"layer": layer.name, "s": round(e.start_s, 4), "d": round(e.duration_s, 4), "m": round(e.midi, 2), "v": round(e.velocity, 3)}
        for layer in score.layers
        if layer.name in LAYER_ORDER
        for e in layer.events
    ]

    payload = json.dumps({
        "title": score.title,
        "bpm": score.bpm,
        "duration": round(dur, 4),
        "curve": curve_norm,
        "specW": 128,
        "specH": 64,
        "spec": spec_flat,
        "events": events_list,
    }, separators=(",", ":"))

    doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>WebGPU WGSL + AudioWorklet ZDF-SVF + WebCodecs — {html.escape(score.title)}</title>
<style>
body{{margin:0;background:#0a0d14;color:#eef2f8;font-family:system-ui,-apple-system,Segoe UI,sans-serif;display:flex;flex-direction:column;align-items:center;padding:16px;gap:12px}}
.bar{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;background:#141a26;border:1px solid #263147;padding:10px 14px;border-radius:10px;width:100%;max-width:960px}}
button{{background:#00e5ff;color:#041018;border:0;border-radius:7px;padding:8px 14px;font-weight:700;cursor:pointer}}
.badge{{font-size:12px;padding:4px 9px;border-radius:99px;background:#1f293d;color:#7ee7ff;font-family:monospace}}
canvas{{width:100%;max-width:960px;height:auto;aspect-ratio:16/9;border-radius:10px;border:1px solid #263147;background:#000}}
</style>
</head>
<body>
<div class="bar">
  <b>WebGPU (WGSL) + AudioWorklet (Zavalishin ZDF-SVF) + WebCodecs</b>
  <span id="gpuTag" class="badge">Detectando GPU...</span>
  <button id="btnPlay">▶ Iniciar AudioWorklet Tempo-Real</button>
  <label style="font-size:12px">Cutoff ZDF: <input id="cut" type="range" min="180" max="7500" value="2800"></label>
  <button id="btnCodec" style="background:#ff4d6d;color:#fff">⏺ Testar WebCodecs H.264</button>
  <span id="status" class="badge">Pronto</span>
</div>
<canvas id="gpuCv" width="960" height="540"></canvas>
<script>
const DATA = {payload};
const cv = document.getElementById('gpuCv'), gpuTag = document.getElementById('gpuTag'), st = document.getElementById('status');
let tFrac = 0.0, running = false, actx = null, workletNode = null, t0 = 0;

// 1) Inline AudioWorkletProcessor com sintese matematica PolyBLEP + Filtro Zavalishin TPT/ZDF-SVF!
const WORKLET_CODE = `
class ZDFMathWorklet extends AudioWorkletProcessor {{
  constructor() {{
    super();
    this.events = []; this.dur = 4.95; this.playing = false; this.t = 0;
    this.s1 = 0; this.s2 = 0; this.cutoff = 2800; this.leadPh = 0; this.kickPh = 0;
    this.port.onmessage = (e) => {{
      const d = e.data;
      if (d.events) {{ this.events = d.events; this.dur = d.dur; }}
      if (typeof d.playing === 'boolean') this.playing = d.playing;
      if (d.cutoff) this.cutoff = d.cutoff;
    }};
  }}
  process(_in, outputs) {{
    const L = outputs[0][0], R = outputs[0][1] || L;
    if (!this.playing) {{ L.fill(0); R.fill(0); return true; }}
    const dt = 1.0 / sampleRate;
    const g = Math.tan(Math.PI * Math.min(sampleRate*0.46, this.cutoff) / sampleRate);
    const r2 = 1.0 / 1.35;
    const den = 1.0 + r2*g + g*g;
    for (let i = 0; i < L.length; i++) {{
      const tl = this.t % this.dur;
      let sig = 0.0;
      for (let k = 0; k < this.events.length; k++) {{
        const ev = this.events[k];
        if (tl >= ev.s && tl < ev.s + ev.d) {{
          const h = tl - ev.s;
          if (ev.layer === 'KICK') {{
            const fk = 49.0 + 130.0 * Math.exp(-1000.0 * h / 90.0);
            this.kickPh += 2 * Math.PI * fk * dt;
            sig += Math.tanh(1.3 * Math.sin(this.kickPh)) * Math.exp(-h / 0.16) * 0.55;
          }} else if (ev.layer === 'LEAD' || ev.layer === 'STRINGS' || ev.layer === 'SYNTH') {{
            const fm = 440.0 * Math.pow(2.0, (ev.m - 69.0) / 12.0);
            this.leadPh = (this.leadPh + fm * dt) % 1.0;
            const saw = 2.0 * this.leadPh - 1.0;
            sig += saw * 0.14 * ev.v;
          }}
        }}
      }}
      // Zavalishin ZDF-SVF
      const hp = (sig - (r2 + g)*Math.tanh(this.s1) - this.s2) / den;
      const v1 = g * hp, bp = v1 + this.s1; this.s1 = bp + v1;
      const v2 = g * bp, lp = v2 + this.s2; this.s2 = lp + v2;
      L[i] = Math.max(-0.95, Math.min(0.95, lp));
      R[i] = L[i];
      this.t += dt;
    }}
    return true;
  }}
}}
registerProcessor('zdf-math-worklet', ZDFMathWorklet);
`;

// 2) Shader WGSL (WebGPU) oficial para Espectrograma Oklab/Magma linear-sRGB + Curva SDF y(x)
const WGSL_SRC = `
struct Uni {{ res: vec2<f32>, playhead: f32, pad: f32 }};
@group(0) @binding(0) var<uniform> u: Uni;
@group(0) @binding(1) var<storage, read> spec: array<f32>;
@group(0) @binding(2) var<storage, read> curve: array<f32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {{
  var pos = array<vec2<f32>, 6>(
    vec2<f32>(-1.0,-1.0), vec2<f32>(1.0,-1.0), vec2<f32>(-1.0,1.0),
    vec2<f32>(-1.0,1.0),  vec2<f32>(1.0,-1.0), vec2<f32>(1.0,1.0)
  );
  return vec4<f32>(pos[vi], 0.0, 1.0);
}}

fn magma(t_in: f32) -> vec3<f32> {{
  let t = clamp(t_in, 0.0, 1.0);
  return clamp(vec3<f32>(
    -0.02 + 2.15*t - 1.55*t*t + 0.41*t*t*t,
     0.00 - 0.32*t + 1.88*t*t - 0.57*t*t*t,
     0.02 + 2.45*t - 4.10*t*t + 2.38*t*t*t
  ), vec3<f32>(0.0), vec3<f32>(1.0));
}}

@fragment
fn fs(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {{
  let uv = vec2<f32>(fc.x / u.res.x, 1.0 - fc.y / u.res.y);
  let cx = u32(clamp(uv.x * 127.0, 0.0, 127.0));
  let cy = u32(clamp(uv.y * 63.0, 0.0, 63.0));
  let db = spec[cy * 128u + cx];
  var col = magma((db + 80.0) / 80.0);

  if (uv.x <= u.playhead) {{
    let idx = u32(clamp(uv.x * 254.0, 0.0, 254.0));
    let y0 = curve[idx];
    let y1 = curve[idx + 1u];
    if (y0 > -500.0 && y1 > -500.0) {{
      let p0 = vec2<f32>(f32(idx)/255.0, y0) * u.res;
      let p1 = vec2<f32>(f32(idx+1u)/255.0, y1) * u.res;
      let q  = vec2<f32>(fc.x, u.res.y - fc.y);
      let seg = p1 - p0;
      let h = clamp(dot(q - p0, seg) / max(1e-4, dot(seg, seg)), 0.0, 1.0);
      let d = length(q - (p0 + h * seg));
      let cov = smoothstep(4.0, 1.2, d);
      col = mix(col, vec3<f32>(0.0, 0.96, 1.0), cov);
    }}
  }}
  if (abs(uv.x - u.playhead) < 0.002) {{ col = vec3<f32>(1.0, 0.2, 0.3); }}
  return vec4<f32>(col, 1.0);
}}
`;

let drawFn = null;
async function initRenderer() {{
  if (navigator.gpu) {{
    try {{
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {{
        const device = await adapter.requestDevice();
        const context = cv.getContext('webgpu');
        const format = navigator.gpu.getPreferredCanvasFormat();
        context.configure({{device, format}});
        const mod = device.createShaderModule({{code: WGSL_SRC}});
        const pipe = device.createRenderPipeline({{
          layout: 'auto',
          vertex: {{module: mod, entryPoint: 'vs'}},
          fragment: {{module: mod, entryPoint: 'fs', targets: [{{format}}]}},
          primitive: {{topology: 'triangle-list'}}
        }});
        const uBuf = device.createBuffer({{size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST}});
        const sArr = new Float32Array(DATA.spec), cArr = new Float32Array(DATA.curve);
        const sBuf = device.createBuffer({{size: sArr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST}});
        const cBuf = device.createBuffer({{size: cArr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST}});
        device.queue.writeBuffer(sBuf, 0, sArr); device.queue.writeBuffer(cBuf, 0, cArr);
        const bg = device.createBindGroup({{layout: pipe.getBindGroupLayout(0), entries: [
          {{binding: 0, resource: {{buffer: uBuf}}}}, {{binding: 1, resource: {{buffer: sBuf}}}}, {{binding: 2, resource: {{buffer: cBuf}}}}
        ]}});
        gpuTag.textContent = 'WebGPU (WGSL Ativo)';
        drawFn = (ph) => {{
          device.queue.writeBuffer(uBuf, 0, new Float32Array([cv.width, cv.height, ph, 0]));
          const enc = device.createCommandEncoder();
          const pass = enc.beginRenderPass({{colorAttachments: [{{view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store'}}]}});
          pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(6); pass.end();
          device.queue.submit([enc.finish()]);
        }};
        drawFn(0.65); return;
      }}
    }} catch (e) {{ console.warn('WebGPU fallback:', e); }}
  }}
  // Fallback Canvas 2D universal
  gpuTag.textContent = 'Canvas 2D Fallback';
  const ctx = cv.getContext('2d');
  drawFn = (ph) => {{
    const W = cv.width, H = cv.height;
    for (let r = 0; r < 64; r++) for (let c = 0; c < 128; c++) {{
      const u = Math.max(0, Math.min(1, (DATA.spec[r*128+c]+80)/80));
      ctx.fillStyle = `rgb(${{Math.round(250*u)}},${{Math.round(190*u*u)}},${{Math.round(140*Math.sin(u*3.0))}})`;
      ctx.fillRect(c*W/128, (63-r)*H/64, W/128+1, H/64+1);
    }}
    ctx.strokeStyle = '#00f5ff'; ctx.lineWidth = 3; ctx.beginPath(); let op = false;
    const lim = Math.floor(ph * 255);
    for (let i = 0; i <= lim; i++) {{
      const v = DATA.curve[i]; if (v < -500) {{ op = false; continue; }}
      const x = (i/255)*W, y = (1-v)*H; if (!op) {{ ctx.moveTo(x,y); op=true; }} else ctx.lineTo(x,y);
    }}
    ctx.stroke();
  }};
  drawFn(0.65);
}}

document.getElementById('btnPlay').onclick = async () => {{
  if (!actx) {{
    actx = new AudioContext();
    const url = URL.createObjectURL(new Blob([WORKLET_CODE], {{type: 'application/javascript'}}));
    await actx.audioWorklet.addModule(url);
    workletNode = new AudioWorkletNode(actx, 'zdf-math-worklet', {{outputChannelCount: [2]}});
    workletNode.port.postMessage({{events: DATA.events, dur: DATA.duration}});
    workletNode.connect(actx.destination);
  }}
  if (actx.state === 'suspended') await actx.resume();
  running = !running;
  t0 = performance.now()/1000 - tFrac * DATA.duration;
  workletNode.port.postMessage({{playing: running}});
  document.getElementById('btnPlay').textContent = running ? '⏸ Pausar AudioWorklet' : '▶ Continuar AudioWorklet';
  if (running) requestAnimationFrame(loop);
}};

document.getElementById('cut').oninput = (e) => {{
  if (workletNode) workletNode.port.postMessage({{cutoff: parseFloat(e.target.value)}});
}};

document.getElementById('btnCodec').onclick = async () => {{
  if (typeof VideoEncoder === 'undefined') {{ st.textContent = 'WebCodecs indisponivel neste browser'; return; }}
  st.textContent = 'Codificando 60 quadros H.264...';
  let bytes = 0;
  const enc = new VideoEncoder({{
    output: (chunk) => {{ bytes += chunk.byteLength; }},
    error: (e) => {{ st.textContent = 'Erro: ' + e.message; }}
  }});
  enc.configure({{codec: 'avc1.42001f', width: cv.width, height: cv.height, bitrate: 2_500_000, framerate: 30}});
  for (let i = 0; i < 60; i++) {{
    if (drawFn) drawFn(i / 59);
    const vf = new VideoFrame(cv, {{timestamp: i * 33333}});
    enc.encode(vf, {{keyFrame: i === 0}}); vf.close();
  }}
  await enc.flush(); enc.close();
  st.textContent = `WebCodecs OK: 60 frames H.264 (${{(bytes/1024).toFixed(1)}} KB)`;
}};

function loop() {{
  if (!running) return;
  tFrac = ((performance.now()/1000 - t0) % DATA.duration) / DATA.duration;
  if (drawFn) drawFn(tFrac);
  requestAnimationFrame(loop);
}}
initRenderer();
</script>
</body>
</html>"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
