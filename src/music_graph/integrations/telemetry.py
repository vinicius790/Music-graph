"""Telemetria musical em tempo real (Capitulo 9.6): UDP OSC nativo, Servidor WebSocket RFC 6455 e Widget Jupyter."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import socket
import struct
from pathlib import Path
from typing import Any, Callable

from music_graph.integrations.exporters import encode_osc_message
from music_graph.math_core.mapping import midi_to_freq
from music_graph.math_core.piecewise_model import active_events_at_time, evaluate_event_y
from music_graph.math_core.score_schema import ScoreProject

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def build_ws_accept_key(sec_websocket_key: str) -> str:
    """Calcula o cabecalho `Sec-WebSocket-Accept` conforme RFC 6455 Secao 1.3."""
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_ws_text_frame(payload: str) -> bytes:
    """Codifica um quadro de texto WebSocket RFC 6455 nao mascarado (servidor -> cliente)."""
    data = payload.encode("utf-8")
    n = len(data)
    if n < 126:
        header = bytes([0x81, n])
    elif n < 65536:
        header = struct.pack("!BBH", 0x81, 126, n)
    else:
        header = struct.pack("!BBQ", 0x81, 127, n)
    return header + data


def build_telemetry_frame(score: ScoreProject, t_s: float) -> tuple[dict[str, Any], list[bytes]]:
    """Computa um pacote de telemetria instantaneo (JSON + pacotes binarios OSC 1.0) no instante `t_s`."""
    t_loop = t_s % score.duration_s
    x_pos = -8.0 + 16.0 * (t_loop / score.duration_s)
    active: dict[str, dict[str, float]] = {}
    osc_packets: list[bytes] = []

    for layer in score.layers:
        evs = active_events_at_time(layer, t_loop)
        if evs:
            ev = evs[0]
            y_val = evaluate_event_y(layer.name, ev, t_loop - ev.start_s)
            hz = float(midi_to_freq(ev.midi))
            active[layer.name] = {
                "midi": round(float(ev.midi), 3),
                "y": round(float(y_val), 4),
                "freq_hz": round(hz, 2),
                "velocity": round(float(ev.velocity), 3),
            }
            osc_packets.append(
                encode_osc_message(
                    f"/music_graph/{layer.name.lower()}",
                    [float(x_pos), float(y_val), float(ev.midi), hz],
                )
            )

    packet = {
        "title": score.title,
        "bpm": score.bpm,
        "t": round(t_loop, 4),
        "x": round(x_pos, 4),
        "active": active,
    }
    return packet, osc_packets


async def stream_score_telemetry(
    score: ScoreProject,
    host: str = "127.0.0.1",
    osc_port: int = 57120,
    fps: int = 60,
    duration_s: float = 1.0,
    send_udp: bool = True,
    on_frame: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Transmite telemetria em tempo real via UDP OSC 1.0 a `fps` Hz por `duration_s` segundos."""
    dt = 1.0 / max(1, fps)
    total_frames = max(1, int(round(duration_s * max(1, fps))))
    sent_osc = 0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if send_udp else None
    try:
        for i in range(total_frames):
            t_cur = i * dt
            frame_pkt, osc_list = build_telemetry_frame(score, t_cur)
            if on_frame is not None:
                on_frame(frame_pkt)
            if sock is not None and osc_port > 0:
                for raw in osc_list:
                    sock.sendto(raw, (host, osc_port))
                    sent_osc += 1
            if i + 1 < total_frames:
                await asyncio.sleep(dt)
    finally:
        if sock is not None:
            sock.close()
    return {"frames_emitted": total_frames, "osc_packets_sent": sent_osc}


async def start_websocket_telemetry_server(
    score: ScoreProject,
    host: str = "127.0.0.1",
    port: int = 8765,
    fps: int = 30,
    max_frames_per_client: int | None = None,
) -> asyncio.base_events.Server:
    """Inicia servidor WebSocket RFC 6455 em Python puro (asyncio) enviando JSON de telemetria em tempo real."""
    dt = 1.0 / max(1, fps)

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_req = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            headers: dict[str, str] = {}
            for line in raw_req.decode("utf-8", errors="replace").split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            ws_key = headers.get("sec-websocket-key")
            if not ws_key:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            accept = build_ws_accept_key(ws_key)
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            writer.write(resp.encode("ascii"))
            await writer.drain()

            idx = 0
            while max_frames_per_client is None or idx < max_frames_per_client:
                frame_pkt, _ = build_telemetry_frame(score, idx * dt)
                writer.write(encode_ws_text_frame(json.dumps(frame_pkt, separators=(",", ":"))))
                await writer.drain()
                idx += 1
                if max_frames_per_client is None or idx < max_frames_per_client:
                    await asyncio.sleep(dt)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    return await asyncio.start_server(_handle_client, host=host, port=port)


class JupyterMusicGraphWidget:
    """Widget interativo compativel com JupyterLab / VS Code Notebooks (`_repr_html_`) e `anywidget`."""

    def __init__(self, score: ScoreProject, ws_url: str = "ws://127.0.0.1:8765") -> None:
        self.score = score
        self.ws_url = ws_url

    def _repr_html_(self) -> str:
        payload = json.dumps(self.score.to_dict(), separators=(",", ":"))
        title = html.escape(self.score.title)
        ws = html.escape(self.ws_url)
        return (
            f'<div class="music-graph-widget" style="background:#0e121a;color:#eef2f8;'
            f'border:1px solid #263147;border-radius:10px;padding:12px;font-family:Segoe UI,Arial,sans-serif;max-width:740px">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
            f'<strong>{title} — Live Telemetry Widget ({self.score.bpm:.2f} BPM)</strong>'
            f'<span style="font-size:11px;color:#00e5ff">WS: {ws}</span></div>'
            f'<canvas id="mgwCanvas" width="710" height="220" style="width:100%;background:#141a26;border-radius:6px"></canvas>'
            f'<script>(function(){{const score={payload};const c=document.getElementById("mgwCanvas");'
            f'if(!c)return;const ctx=c.getContext("2d");let t=0;const colors=["#00e5ff","#ff9f43","#ff4d6d","#a29bfe","#2ecc71","#feca57"];'
            f'function draw(){{ctx.fillStyle="#141a26";ctx.fillRect(0,0,c.width,c.height);'
            f'const dur=score.loop_samples/score.sample_rate;const xNow=((t%dur)/dur)*c.width;'
            f'score.layers.forEach((L,li)=>{{ctx.strokeStyle=colors[li%colors.length];ctx.lineWidth=2;'
            f'L.events.forEach(ev=>{{const x0=(ev.start_s/dur)*c.width;const x1=((ev.start_s+ev.duration_s)/dur)*c.width;'
            f'const y=c.height-20-((ev.midi-24)/72)*(c.height-40);ctx.beginPath();ctx.moveTo(x0,y);ctx.lineTo(x1,y);ctx.stroke();}});}});'
            f'ctx.strokeStyle="#ff2a2a";ctx.beginPath();ctx.moveTo(xNow,0);ctx.lineTo(xNow,c.height);ctx.stroke();'
            f't+=0.016;requestAnimationFrame(draw);}}draw();}})();</script></div>'
        )


def export_jupyter_widget_html(score: ScoreProject, out_path: str | Path, ws_url: str = "ws://127.0.0.1:8765") -> Path:
    """Exporta pagina HTML autocontida do Jupyter/WebSocket Telemetry Widget."""
    w = JupyterMusicGraphWidget(score, ws_url=ws_url)
    doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(score.title)} — Jupyter Telemetry Widget</title></head>"
        "<body style='background:#080a0f;margin:24px'>"
        + w._repr_html_()
        + "</body></html>"
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
