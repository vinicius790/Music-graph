// Gerado automaticamente por music_graph — Sunline Math Groove (Original) (97.00 BPM)
// Compilavel com: faust2vst, faust2clap, faust2wasm, faust2jaqt
import("stdfaust.lib");

midi_to_y(m) = (log(440.0 / 178.75) + (m - 69.0) * log(2.0) / 12.0) / 0.45;
y_to_freq(y) = 178.75 * exp(0.45 * y);

gate = button("gate");
midi_note = hslider("midi", 77, 24, 96, 1);
h = ba.time * (gate > 0) / ma.SR;
vib_y = 0.07 * os.osc(5.2) * min(1.0, h / 0.5);

freq = y_to_freq(midi_to_y(midi_note) + vib_y);
env  = en.adsr(0.012, 0.06, 0.72, 0.08, gate);
sig  = (0.72 * os.sawtooth(freq) + 0.28 * os.osc(freq * 0.5))
       : fi.resonlp(min(18000.0, freq * 5.0), 1.8, 1.0) * env * 0.42;

process = sig <: (_, _);
