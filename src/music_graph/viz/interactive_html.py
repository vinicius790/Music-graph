"""Estudio HTML5 interativo 100% offline (Canvas 2D + Web Audio API + JSON embutido)."""

from __future__ import annotations

import base64
import io
import json
import math
import wave
from pathlib import Path

from music_graph.audio.dsp import AudioAnalysisReport, STFTResult
from music_graph.audio.io import AudioBuffer
from music_graph.config import LAYER_ORDER
from music_graph.math_core.piecewise_model import build_equation_lines, evaluate_layer_curves
from music_graph.math_core.score_schema import ScoreProject


def _encode_wav_base64(buf: AudioBuffer, target_sr: int = 16000) -> str:
    """Reamostra mono PCM16 em memoria para embutir audio real leve dentro do HTML."""
    mono = buf.to_mono()
    sr_in = buf.sample_rate
    step = max(1, int(round(sr_in / target_sr)))
    eff_sr = sr_in // step
    down = mono[::step]
    mem = io.BytesIO()
    with wave.open(mem, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(eff_sr)
        frames = bytearray()
        for v in down:
            s = max(-32767, min(32767, int(round(v * 32767.0))))
            frames.extend(int(s).to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return base64.b64encode(mem.getvalue()).decode("ascii")


def _downsample_waveform(samples: list[float], bins: int = 260) -> list[list[float]]:
    n = len(samples)
    if n == 0:
        return [[0.0, 0.0]] * bins
    peak = max((abs(v) for v in samples), default=1.0) or 1.0
    out: list[list[float]] = []
    for i in range(bins):
        a = int(i * n / bins)
        b = max(a + 1, int((i + 1) * n / bins))
        seg = samples[a:min(n, b)]
        out.append([round(min(seg) / peak, 3), round(max(seg) / peak, 3)])
    return out


def _downsample_spec(stft: STFTResult, n_freq: int = 64, n_time: int = 120) -> list[list[int]]:
    n_b = len(stft.freqs_hz)
    n_f = len(stft.times_s)
    f_max = min(10000.0, stft.freqs_hz[-1] if stft.freqs_hz else 8192.0)
    df = stft.freqs_hz[1] - stft.freqs_hz[0] if n_b > 1 else 1.0
    f_ref = 32.0
    grid: list[list[int]] = []
    for r in range(n_freq):
        pos = r / max(1, n_freq - 1)
        hz = f_ref * (pos / 0.08) if pos <= 0.08 else f_ref * (2.0 ** (((pos - 0.08) / 0.92) * math.log2(f_max / f_ref)))
        k = max(0, min(n_b - 1, int(round(hz / df))))
        row: list[int] = []
        for c in range(n_time):
            fi = min(n_f - 1, int((c / max(1, n_time - 1)) * (n_f - 1)))
            val = max(0, min(255, int(round((stft.db[k][fi] + 80.0) / 80.0 * 255.0))))
            row.append(val)
        grid.append(row)
    return grid


def generate_interactive_studio_html(
    score: ScoreProject,
    audio: AudioBuffer,
    stft: STFTResult,
    report: AudioAnalysisReport,
    out_path: str | Path,
) -> Path:
    """Gera aplicacao HTML5 interativa unica (offline, zero CDN) com as 5 visualizacoes."""
    dur = score.duration_s
    n_pts = 240
    t_grid = [i / (n_pts - 1) * dur for i in range(n_pts)]
    layer_payload: dict[str, dict] = {}
    for name in LAYER_ORDER:
        if name not in {l.name for l in score.layers}:
            continue
        layer = score.get_layer(name)
        curves = evaluate_layer_curves(layer, t_grid, apply_offset=False)
        layer_payload[name] = {
            "y_offset": layer.y_offset,
            "events": [
                {"s": round(e.start_s, 4), "e": round(e.end_s, 4), "m": round(e.midi, 2), "v": e.voice}
                for e in layer.events
            ],
            "curves": [
                {
                    "label": cv.label,
                    "y": [None if math.isnan(v) else round(v, 3) for v in cv.y],
                }
                for cv in curves
            ],
            "formula": build_equation_lines(layer, 0.0, compact=True)[0].expression,
        }

    left_ch, right_ch = audio.to_stereo()
    payload = {
        "title": score.title,
        "bpm": score.bpm,
        "key": score.key_signature,
        "duration": round(dur, 4),
        "sampleRate": audio.sample_rate,
        "layers": layer_payload,
        "layerOrder": list(layer_payload.keys()),
        "waveL": _downsample_waveform(left_ch, 260),
        "waveR": _downsample_waveform(right_ch, 260),
        "waveMono": _downsample_waveform(audio.to_mono(), 220),
        "spec": _downsample_spec(stft, 64, 120),
        "analysis": {
            "rms_dbfs": report.rms_dbfs,
            "peak_dbfs": report.peak_dbfs,
            "f0_hz": report.fundamental_f0_hz,
            "est_bpm": report.estimated_bpm,
            "est_key": report.estimated_key,
            "onsets": len(report.onset_times_s),
        },
        "audioB64": _encode_wav_base64(audio),
    }

    data_json = json.dumps(payload, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Music Graph Studio — {score.title}</title>
<style>
:root{{--bg:#0d1016;--panel:#151a24;--ink:#eef1f7;--muted:#8f9bb3;--acc:#00e5ff;--line:#252c3b}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,Segoe UI,sans-serif}}
header{{padding:12px 18px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}}
h1{{margin:0;font-size:17px}}.meta{{font-size:12px;color:var(--muted)}}
.tabs{{display:flex;gap:6px;padding:10px 18px;background:#10141c;flex-wrap:wrap}}
button{{background:#1e2636;color:var(--ink);border:1px solid var(--line);padding:7px 12px;border-radius:6px;cursor:pointer;font-size:13px}}
button.active{{background:var(--acc);color:#061018;font-weight:700;border-color:var(--acc)}}
main{{padding:14px 18px;display:flex;flex-direction:column;align-items:center;gap:12px}}
canvas{{max-width:100%;border-radius:8px;border:1px solid var(--line);background:#000}}
.controls{{width:100%;max-width:960px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;display:flex;flex-direction:column;gap:10px}}
.row{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
input[type=range]{{flex:1;min-width:180px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;width:100%;max-width:960px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font-size:12px}}
.card b{{display:block;font-size:15px;color:var(--acc);margin-top:2px}}
</style>
</head>
<body>
<header>
  <h1>Music Graph Studio — math functions you can hear</h1>
  <div class="meta">{score.title} · {score.bpm:.2f} BPM · {score.key_signature} · Offline Zero-CDN</div>
</header>
<div class="tabs" id="modeTabs">
  <button data-mode="desmos" class="active">Desmos 9:16</button>
  <button data-mode="spec">Spectrogram (magma)</button>
  <button data-mode="stereo">Stereo 4-Panel</button>
  <button data-mode="wave3d">3D Wave Surface</button>
  <button data-mode="osc">Oscilloscope</button>
</div>
<main>
  <canvas id="cv" width="960" height="540"></canvas>
  <div class="controls">
    <div class="row">
      <button id="playBtn">Play</button>
      <input id="seek" type="range" min="0" max="1" step="0.001" value="0.5">
      <span id="timeLbl" class="meta">0.00s / 0.00s</span>
      <button id="loopBtn" class="active">Loop ON</button>
    </div>
    <div class="row" id="layerBtns"></div>
  </div>
  <div class="stats" id="stats"></div>
</main>
<script>
const D = {data_json};
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const playBtn = document.getElementById('playBtn'), seek = document.getElementById('seek');
const timeLbl = document.getElementById('timeLbl'), loopBtn = document.getElementById('loopBtn');
const audio = new Audio('data:audio/wav;base64,' + D.audioB64);
audio.loop = true;
let mode = 'desmos', activeSection = 'ALL TOGETHER', tFrac = 0.52, playing = false;

const magmaStops = [[0,[0,0,4]],[0.25,[68,15,118]],[0.5,[163,48,126]],[0.75,[236,101,94]],[1,[252,253,191]]];
const thermStops = [[0,[4,2,6]],[0.3,[100,16,20]],[0.65,[220,82,18]],[1,[255,244,168]]];
const w3dStops = [[0,[70,212,242]],[0.3,[110,224,178]],[0.55,[238,238,88]],[0.8,[250,156,48]],[1,[235,62,34]]];
function lut(stops, u){{
  u = Math.max(0, Math.min(1, u));
  for(let i=0;i<stops.length-1;i++){{
    const [a,ca]=stops[i],[b,cb]=stops[i+1];
    if(u<=b||i===stops.length-2){{
      const k=(u-a)/Math.max(1e-6,b-a);
      return `rgb(${{Math.round(ca[0]+(cb[0]-ca[0])*k)}},${{Math.round(ca[1]+(cb[1]-ca[1])*k)}},${{Math.round(ca[2]+(cb[2]-ca[2])*k)}})`;
    }}
  }}
}}

// Monta botoes de camada e cards de estatisticas.
const lb = document.getElementById('layerBtns');
['ALL TOGETHER', ...D.layerOrder].forEach(name => {{
  const b = document.createElement('button');
  b.textContent = name;
  if(name === activeSection) b.classList.add('active');
  b.onclick = () => {{ activeSection = name; [...lb.children].forEach(x=>x.classList.remove('active')); b.classList.add('active'); draw(); }};
  lb.appendChild(b);
}});
const stEl = document.getElementById('stats');
[['RMS', D.analysis.rms_dbfs+' dBFS'],['Peak', D.analysis.peak_dbfs+' dBFS'],['f0 (HPS/AC)', D.analysis.f0_hz+' Hz'],['BPM est.', D.analysis.est_bpm],['Key est.', D.analysis.est_key],['Onsets', D.analysis.onsets]].forEach(([k,v])=>{{
  const d=document.createElement('div'); d.className='card'; d.innerHTML=`${{k}}<b>${{v}}</b>`; stEl.appendChild(d);
}});
document.querySelectorAll('#modeTabs button').forEach(b=>b.onclick=()=>{{
  mode=b.dataset.mode;
  document.querySelectorAll('#modeTabs button').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');
  cv.width = mode==='desmos' ? 540 : 960;
  cv.height = mode==='desmos' ? 760 : 540;
  draw();
}});
playBtn.onclick = ()=>{{ if(playing){{audio.pause();playing=false;playBtn.textContent='Play';}} else {{audio.play();playing=true;playBtn.textContent='Pause';requestAnimationFrame(tick);}} }};
loopBtn.onclick = ()=>{{ audio.loop = !audio.loop; loopBtn.textContent = audio.loop?'Loop ON':'Loop OFF'; loopBtn.classList.toggle('active', audio.loop); }};
seek.oninput = ()=>{{ tFrac = parseFloat(seek.value); if(!isNaN(audio.duration)) audio.currentTime = tFrac * audio.duration; draw(); }};

function isActive(name, t){{ return D.layers[name].events.some(e => t >= e.s && t < e.e); }}

function drawDesmos(){{
  const W=cv.width, H=cv.height; ctx.fillStyle='#fff'; ctx.fillRect(0,0,W,H);
  ctx.fillStyle='#000'; ctx.font='bold 22px system-ui'; ctx.textAlign='center';
  ctx.fillText('math functions you can hear', W/2, 42);
  const badge=activeSection; const bw=Math.max(110, badge.length*13+34);
  ctx.beginPath(); ctx.roundRect((W-bw)/2,58,bw,36,12); ctx.fill();
  ctx.fillStyle='#fff'; ctx.font='bold 16px system-ui'; ctx.fillText(badge, W/2, 82);

  const x0=52,x1=W-48,y0=132,y1=H-245;
  const names = activeSection==='ALL TOGETHER' ? D.layerOrder : [activeSection];
  let ymin=1e9,ymax=-1e9;
  names.forEach(n=>D.layers[n].curves.forEach(c=>c.y.forEach(v=>{{ if(v!==null){{ const val=v+(activeSection==='ALL TOGETHER'?D.layers[n].y_offset:0); ymin=Math.min(ymin,val); ymax=Math.max(ymax,val); }} }})));
  if(!isFinite(ymin)){{ymin=-2;ymax=3;}} const pad=Math.max(0.7,(ymax-ymin)*0.16); ymin=Math.min(-0.8,ymin-pad); ymax=Math.max(1.2,ymax+pad);
  const tx=i=>x0+(i/239)*(x1-x0), ty=v=>y1-((v-ymin)/(ymax-ymin))*(y1-y0);
  const ay=Math.max(y0+16,Math.min(y1-16,ty(0))), ax=(x0+x1)/2;
  ctx.strokeStyle='#000'; ctx.lineWidth=1.8;
  ctx.beginPath(); ctx.moveTo(x0-10,ay); ctx.lineTo(x1+14,ay); ctx.moveTo(ax,y1+10); ctx.lineTo(ax,y0-14); ctx.stroke();
  ctx.fillStyle='#000'; ctx.font='italic 18px Georgia'; ctx.fillText('x',x1+24,ay+5); ctx.fillText('y',ax+12,y0-8);
  const lim = Math.max(1, Math.round(tFrac*239));
  names.forEach(n=>{{
    const off = activeSection==='ALL TOGETHER'?D.layers[n].y_offset:0;
    D.layers[n].curves.forEach(c=>{{
      ctx.strokeStyle='#000'; ctx.lineWidth=names.length===1?2.6:1.9;
      ctx.beginPath(); let open=false;
      for(let i=0;i<=lim;i++){{
        const v=c.y[i]; if(v===null){{open=false;continue;}}
        const px=tx(i), py=ty(v+off);
        if(!open){{ctx.moveTo(px,py);open=true;}} else ctx.lineTo(px,py);
      }} ctx.stroke();
      const cvy=c.y[lim];
      if(cvy!==null){{
        const px=tx(lim), py=ty(cvy+off);
        ctx.fillStyle='rgba(120,120,120,0.34)'; ctx.beginPath(); ctx.arc(px,py,12,0,Math.PI*2); ctx.fill();
        ctx.fillStyle='#000'; ctx.beginPath(); ctx.arc(px,py,4.8,0,Math.PI*2); ctx.fill();
      }}
    }});
  }});

  const tNow = tFrac * D.duration;
  let ey = H - 205; ctx.font='14px Georgia'; ctx.textAlign='center';
  names.forEach(n=>{{
    const act = isActive(n, tNow);
    const txt = (names.length>1 ? n+': ' : 'y = ') + D.layers[n].formula;
    const tw = ctx.measureText(txt).width + 18;
    if(act){{ ctx.fillStyle='#000'; ctx.beginPath(); ctx.roundRect((W-tw)/2, ey-15, tw, 24, 5); ctx.fill(); ctx.fillStyle='#fff'; }}
    else {{ ctx.fillStyle='#000'; }}
    ctx.fillText(txt, W/2, ey+2); ey += 28;
  }});
}}

function drawSpec(){{
  const W=cv.width,H=cv.height; ctx.fillStyle='#fff'; ctx.fillRect(0,0,W,H);
  const x0=70,y0=46,pw=W-170,ph=H-100;
  const rows=D.spec.length, cols=D.spec[0].length;
  const cw=pw/cols, ch=ph/rows;
  for(let r=0;r<rows;r++) for(let c=0;c<cols;c++){{
    ctx.fillStyle=lut(magmaStops, D.spec[r][c]/255);
    ctx.fillRect(x0+c*cw, y0+(rows-1-r)*ch, cw+0.8, ch+0.8);
  }}
  ctx.fillStyle='#000'; ctx.font='bold 18px system-ui'; ctx.textAlign='center';
  ctx.fillText('Spectrogram (magma, -80 dB .. +0 dB)', x0+pw/2, 28);
  const px = x0 + tFrac*pw; ctx.strokeStyle='#fff'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(px,y0); ctx.lineTo(px,y0+ph); ctx.stroke();
  for(let i=0;i<ph;i++){{ ctx.fillStyle=lut(magmaStops,1-i/ph); ctx.fillRect(x0+pw+18,y0+i,22,2); }}
  ctx.textAlign='left'; ctx.font='12px system-ui'; ctx.fillText('+0 dB',x0+pw+46,y0+10); ctx.fillText('-80 dB',x0+pw+46,y0+ph);
  ctx.textAlign='right'; [0,64,128,256,512,1024,2048,4096,8192].forEach((hz,i)=>{{ ctx.fillText(hz,x0-8,y0+ph-(i/8)*ph+4); }});
}}

function drawStereo(){{
  const W=cv.width,H=cv.height; ctx.fillStyle='#101216'; ctx.fillRect(0,0,W,H);
  const ph=(H-36)/4, x0=20, pw=W-40;
  [['L WAVEFORM',D.waveL,0],['R WAVEFORM',D.waveR,1]].forEach(([lbl,w,k])=>{{
    const y0=12+k*(ph+4), mid=y0+ph/2; ctx.fillStyle='#08080a'; ctx.fillRect(x0,y0,pw,ph);
    ctx.strokeStyle='#87e8bc'; ctx.lineWidth=1.5;
    w.forEach(([lo,hi],i)=>{{ const x=x0+i*pw/w.length; ctx.beginPath(); ctx.moveTo(x,mid-hi*ph*0.46); ctx.lineTo(x,mid-lo*ph*0.46); ctx.stroke(); }});
    ctx.fillStyle='#87e8bc'; ctx.font='bold 12px monospace'; ctx.textAlign='left'; ctx.fillText(lbl,x0+8,y0+16);
  }});
  const rows=D.spec.length, cols=D.spec[0].length, cw=pw/cols, ch=ph/rows;
  [2,3].forEach(k=>{{
    const y0=12+k*(ph+4);
    for(let r=0;r<rows;r++) for(let c=0;c<cols;c++){{ ctx.fillStyle=lut(thermStops,D.spec[r][c]/255); ctx.fillRect(x0+c*cw,y0+(rows-1-r)*ch,cw+0.8,ch+0.8); }}
    ctx.fillStyle='#ffd978'; ctx.font='bold 12px monospace'; ctx.fillText(k===2?'L SPECTROGRAM':'R SPECTROGRAM',x0+8,y0+16);
  }});
  const px=x0+tFrac*pw; ctx.strokeStyle='#ff3333'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(px,12); ctx.lineTo(px,H-12); ctx.stroke();
}}

function drawWave3D(){{
  const W=cv.width,H=cv.height; ctx.fillStyle='#000'; ctx.fillRect(0,0,W,H);
  const ox=80,oy=H*0.54,ax=W*0.70,ay=H*0.13,tx=W*0.34,ty=-H*0.28,zh=H*0.34;
  const proj=(u,t,z)=>{{const p=1-0.18*t;return[ox+u*ax*p+t*tx,oy+u*ay*p+t*ty-z*zh*p];}};
  const ph=tFrac*Math.PI*2;
  for(let j=15;j>=0;j--){{
    const tf=j/15, front=j===0;
    ctx.lineWidth=front?4:1.3;
    for(let i=0;i<68;i++){{
      const u0=i/68,u1=(i+1)/68;
      const z0=(0.78*Math.cos(2*Math.PI*1.45*u0-tf*2.1-ph)+0.22*Math.cos(2*Math.PI*2.9*u0-1.3*tf*2.1-ph))*(1-0.18*tf);
      const z1=(0.78*Math.cos(2*Math.PI*1.45*u1-tf*2.1-ph)+0.22*Math.cos(2*Math.PI*2.9*u1-1.3*tf*2.1-ph))*(1-0.18*tf);
      const [x0,y0]=proj(u0,tf,z0),[x1,y1]=proj(u1,tf,z1);
      ctx.strokeStyle=front||j%3===0?lut(w3dStops,(z0+1)/2):'rgba(140,145,155,0.28)';
      ctx.beginPath(); ctx.moveTo(x0,y0); ctx.lineTo(x1,y1); ctx.stroke();
    }}
  }}
  ctx.fillStyle='#fff'; ctx.font='italic 16px Georgia';
  const [xe,ye]=proj(1.03,0,0); ctx.fillText('x',xe+6,ye+4);
  const [te,tpy]=proj(0,1.08,0); ctx.fillText('Time',te+6,tpy-4);
}}

function drawOsc(){{
  const W=cv.width,H=cv.height; ctx.fillStyle='#000204'; ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#0e361c'; ctx.lineWidth=1;
  for(let x=0;x<W;x+=68){{ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}}
  for(let y=0;y<H;y+=64){{ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();}}
  const mid=H/2, hh=H*0.44, n=D.waveMono.length;
  for(let i=0;i<n;i++){{
    const [lo,hi]=D.waveMono[i], x=12+i*(W-24)/n, f=i/n;
    const col=`rgb(${{Math.round(56*f)}},${{Math.round(245-141*f)}},255)`;
    ctx.fillStyle=col;
    ctx.fillRect(x, mid-hi*hh, 2.5, Math.max(2,(hi-lo)*hh));
  }}
  const px=tFrac*(W-1); ctx.strokeStyle='#ff2a2a'; ctx.lineWidth=2;
  ctx.beginPath(); ctx.moveTo(px,0); ctx.lineTo(px,H); ctx.stroke();
}}

function draw(){{
  timeLbl.textContent = `${{(tFrac*D.duration).toFixed(2)}}s / ${{D.duration.toFixed(2)}}s`;
  seek.value = tFrac;
  if(mode==='desmos') drawDesmos();
  else if(mode==='spec') drawSpec();
  else if(mode==='stereo') drawStereo();
  else if(mode==='wave3d') drawWave3D();
  else drawOsc();
}}
function tick(){{
  if(!playing) return;
  if(!isNaN(audio.duration) && audio.duration>0) tFrac = (audio.currentTime % audio.duration) / audio.duration;
  draw();
  requestAnimationFrame(tick);
}}
draw();
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
