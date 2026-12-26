// SuperCollider Score — Sunline Math Groove (Original) (97.00 BPM)
s.waitForBoot({
  SynthDef(\mgVoice, { |freq=440, amp=0.2, dur=0.3|
    var env = EnvGen.kr(Env.linen(0.012, max(0.01, dur-0.06), 0.05), doneAction: 2);
    var sig = RLPF.ar(Saw.ar(freq, amp), min(16000, freq * 4.8), 0.5) * env;
    Out.ar(0, sig ! 2);
  }).add;
  s.sync;
  Routine({
    Synth(\mgVoice, [\freq, 698.46, \amp, 0.198, \dur, 0.421]); // LEAD
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.209, \dur, 0.220]); // KICK
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    Synth(\mgVoice, [\freq, 174.61, \amp, 0.158, \dur, 2.381]); // STRINGS
    Synth(\mgVoice, [\freq, 87.31, \amp, 0.185, \dur, 1.144]); // SYNTH
    Synth(\mgVoice, [\freq, 261.63, \amp, 0.141, \dur, 1.175]); // SYNTH
    0.3093.wait;
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.101, \dur, 0.045]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 622.25, \amp, 0.176, \dur, 0.278]); // LEAD
    0.1546.wait;
    Synth(\mgVoice, [\freq, 185.00, \amp, 0.202, \dur, 0.160]); // SNARE
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    0.3093.wait;
    Synth(\mgVoice, [\freq, 523.25, \amp, 0.189, \dur, 0.526]); // LEAD
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.189, \dur, 0.220]); // KICK
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.101, \dur, 0.045]); // HI-HAT
    0.3093.wait;
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    Synth(\mgVoice, [\freq, 69.30, \amp, 0.176, \dur, 1.144]); // SYNTH
    Synth(\mgVoice, [\freq, 207.65, \amp, 0.136, \dur, 1.175]); // SYNTH
    0.3093.wait;
    Synth(\mgVoice, [\freq, 466.16, \amp, 0.172, \dur, 0.297]); // LEAD
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.101, \dur, 0.045]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.189, \dur, 0.220]); // KICK
    0.1546.wait;
    Synth(\mgVoice, [\freq, 523.25, \amp, 0.194, \dur, 0.482]); // LEAD
    Synth(\mgVoice, [\freq, 185.00, \amp, 0.202, \dur, 0.160]); // SNARE
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    0.3093.wait;
    Synth(\mgVoice, [\freq, 1174.66, \amp, 0.172, \dur, 0.140]); // HI-HAT
    0.3093.wait;
    Synth(\mgVoice, [\freq, 783.99, \amp, 0.202, \dur, 0.421]); // LEAD
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.209, \dur, 0.220]); // KICK
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    Synth(\mgVoice, [\freq, 207.65, \amp, 0.154, \dur, 2.381]); // STRINGS
    Synth(\mgVoice, [\freq, 87.31, \amp, 0.180, \dur, 1.144]); // SYNTH
    Synth(\mgVoice, [\freq, 349.23, \amp, 0.136, \dur, 1.175]); // SYNTH
    0.3093.wait;
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.101, \dur, 0.045]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 698.46, \amp, 0.185, \dur, 0.278]); // LEAD
    0.1546.wait;
    Synth(\mgVoice, [\freq, 185.00, \amp, 0.202, \dur, 0.160]); // SNARE
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    0.3093.wait;
    Synth(\mgVoice, [\freq, 622.25, \amp, 0.189, \dur, 0.526]); // LEAD
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.189, \dur, 0.220]); // KICK
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.101, \dur, 0.045]); // HI-HAT
    0.3093.wait;
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    Synth(\mgVoice, [\freq, 65.41, \amp, 0.180, \dur, 1.144]); // SYNTH
    Synth(\mgVoice, [\freq, 329.63, \amp, 0.132, \dur, 1.175]); // SYNTH
    0.1546.wait;
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.189, \dur, 0.220]); // KICK
    0.1546.wait;
    Synth(\mgVoice, [\freq, 523.25, \amp, 0.176, \dur, 0.297]); // LEAD
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.101, \dur, 0.045]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 1567.98, \amp, 0.084, \dur, 0.040]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 415.30, \amp, 0.187, \dur, 0.507]); // LEAD
    Synth(\mgVoice, [\freq, 185.00, \amp, 0.202, \dur, 0.160]); // SNARE
    Synth(\mgVoice, [\freq, 1396.91, \amp, 0.158, \dur, 0.045]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 49.00, \amp, 0.189, \dur, 0.220]); // KICK
    0.1546.wait;
    Synth(\mgVoice, [\freq, 1174.66, \amp, 0.172, \dur, 0.140]); // HI-HAT
    0.1546.wait;
    Synth(\mgVoice, [\freq, 1567.98, \amp, 0.088, \dur, 0.040]); // HI-HAT
  }).play;
});
