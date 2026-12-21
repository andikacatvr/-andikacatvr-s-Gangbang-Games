// Every sound is synthesised except the title song (title_music.wav, packed into the page as #titleMusic).
let ac, out, nz, rum, crowd, mus, on = true, next = 0, step = 0, pbuf = null, pLight = [], pHeavy = [], wbuf = null, wHits = [];
function sliceHits(buf, minT = 0, minDur = .08, minPeak = .25, maxDur = .65) {
  const ch = buf.getChannelData(0), sr = buf.sampleRate, win = Math.floor(sr * .01), hits = [];
  let inHit = false, s = 0, silence = 0, peak = 0;
  for (let i = Math.floor(minT * sr); i < ch.length; i += win) {
    let e = 0, mx = 0; const end = Math.min(ch.length, i + win);
    for (let j = i; j < end; j++) { const a = Math.abs(ch[j]); e += a * a; if (a > mx) mx = a; }
    const rms = Math.sqrt(e / Math.max(1, end - i));
    if (!inHit) {
      if (rms > .04 || mx > .18) { inHit = true; s = Math.max(0, i - Math.floor(sr * .012)); silence = 0; peak = mx; }
    } else {
      if (mx > peak) peak = mx;
      if (rms < .008) {
        silence += win;
        if (silence >= sr * .12) {
          const dur = (i - s) / sr;
          if (dur >= minDur && peak > minPeak) hits.push({ t: s / sr, d: Math.min(dur, maxDur), p: peak });
          inHit = false;
        }
      } else silence = 0;
    }
  }
  if (inHit) { const dur = (ch.length - s) / sr; if (dur >= minDur && peak > minPeak) hits.push({ t: s / sr, d: Math.min(dur, maxDur), p: peak }); }
  return hits;
}
function playBuf(buf, pool, vol, rate = 1) {
  if (!ac || !buf || !pool.length) return false;
  const h = pool[Math.floor(Math.random() * pool.length)];
  const src = ac.createBufferSource(); src.buffer = buf; src.playbackRate.value = rate;
  const g = ac.createGain(); g.gain.value = vol;
  src.connect(g); g.connect(out);
  src.start(ac.currentTime, h.t, h.d);
  return true;
}
function decodeEl(id, onLoad) {
  const e = document.getElementById(id); if (!e || !ac) return;
  try {
    // async + deferred: no multi-MB atob loop blocking the click that triggered it
    const txt = e.textContent.trim();
    setTimeout(() => fetch('data:application/octet-stream;base64,' + txt).then(r => r.arrayBuffer()).then(ab => ac.decodeAudioData(ab)).then(onLoad, err => console.warn(id + ' failed to decode', err)), 300);
  } catch (err) { console.warn(id + ' error', err); }
}
function loadPunchSfx() {
  if (!pbuf) decodeEl('punchSfx', d => {
    pbuf = d;
    const sorted = sliceHits(d).sort((a, b) => a.d * a.p - b.d * b.p);
    const mid = Math.max(1, Math.floor(sorted.length * .55));
    pLight = sorted.slice(0, Math.min(sorted.length, mid + 2));
    pHeavy = sorted.slice(Math.max(0, sorted.length - Math.max(3, Math.ceil(sorted.length * .5))));
  });
  if (!wbuf) decodeEl('weaponSfx', d => {
    wbuf = d;
    wHits = sliceHits(d, 5.5, .10, .28, .9);
  });
}
export function start() {
  if (ac) return ac.resume(); ac = new (window.AudioContext || window.webkitAudioContext)(); const cmp = ac.createDynamicsCompressor(); out = ac.createGain(); out.gain.value = .8; out.connect(cmp); cmp.connect(ac.destination);
  nz = ac.createBuffer(1, ac.sampleRate * 2, ac.sampleRate); const d = nz.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  const loop = (type, f, q) => { const s = ac.createBufferSource(); s.buffer = nz; s.loop = true; const b = ac.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; const g = ac.createGain(); g.gain.value = 0; s.connect(b); b.connect(g); g.connect(out); s.start(); return { g: g.gain, f: b.frequency }; };
  rum = loop('lowpass', 130, 1); crowd = loop('bandpass', 750, .6); crowd.g.value = .012; mus = ac.createGain(); mus.gain.value = .30; mus.connect(out);
  loadPunchSfx();
}
export const toggle = () => { on = !on; if (out) out.gain.value = on ? .8 : 0; if (tg) tg.gain.value = on ? 1 : 0; return on; };
function noise(t, dur, type, f0, f1, g, q = 1, to = out) { const s = ac.createBufferSource(); s.buffer = nz; const b = ac.createBiquadFilter(); b.type = type; b.Q.value = q; b.frequency.setValueAtTime(f0, t); b.frequency.exponentialRampToValueAtTime(f1, t + dur); const a = ac.createGain(); a.gain.setValueAtTime(g, t); a.gain.exponentialRampToValueAtTime(.001, t + dur); s.connect(b); b.connect(a); a.connect(to); s.start(t, Math.random()); s.stop(t + dur); }
function tone(t, dur, type, f0, f1, g, to = out) { const o = ac.createOscillator(); o.type = type; o.frequency.setValueAtTime(f0, t); o.frequency.exponentialRampToValueAtTime(f1, t + dur); const a = ac.createGain(); a.gain.setValueAtTime(g, t); a.gain.exponentialRampToValueAtTime(.001, t + dur); o.connect(a); a.connect(to); o.start(t); o.stop(t + dur); }
export function sfx(n) {
  if (!ac || !on) return; const t = ac.currentTime, r = .92 + Math.random() * .16;
  if (n === 'whoosh') noise(t, .16, 'bandpass', 500 * r, 1900 * r, .16, 1.4);
  if (n === 'whooshBig') noise(t, .30, 'bandpass', 260 * r, 1500 * r, .30, 1.2);
  if (n === 'punch') { if (!playBuf(pbuf, pLight, .9, .95 + Math.random() * .12)) { noise(t, .07, 'lowpass', 3200 * r, 500, .55); tone(t, .11, 'sine', 190 * r, 60, .5); } }
  if (n === 'kick') { if (!playBuf(pbuf, pHeavy, .95, .86 + Math.random() * .12)) { noise(t, .09, 'lowpass', 2200 * r, 300, .6); tone(t, .15, 'sine', 150 * r, 45, .65); } }
  if (n === 'heavy' || n === 'slam') { if (playBuf(pbuf, pHeavy, 1.05, .80 + Math.random() * .10)) { tone(t, .22, 'sine', 110 * r, 34, .45); } else { noise(t, .16, 'lowpass', 2600 * r, 160, .85); tone(t, .30, 'sine', 125 * r, 34, 1); noise(t + .02, .22, 'bandpass', 900, 300, .25, 2); } }
  if (n === 'ulti') { noise(t, .5, 'lowpass', 5000, 90, 1); tone(t, .9, 'sine', 110, 26, 1.1); tone(t, .5, 'sawtooth', 80, 30, .35); }
  if (n === 'block') { noise(t, .06, 'bandpass', 1500 * r, 700, .5, 2); tone(t, .08, 'triangle', 240, 130, .25); }
  if (n === 'parry') { tone(t, .5, 'triangle', 1700, 1500, .22); tone(t, .35, 'sine', 2550, 2300, .14); noise(t, .05, 'highpass', 4000, 3000, .3); }
  if (n === 'burn') { noise(t, .07, 'lowpass', 3000 * r, 500, .45); noise(t, .38, 'highpass', 5200 * r, 2600, .22, .8); }
  if (n === 'smoke') noise(t, .55, 'bandpass', 1100 * r, 380, .22, .7);
  if (n === 'flick') { noise(t, .12, 'highpass', 6000, 3000, .25); tone(t, .05, 'square', 1800 * r, 900, .05); }
  if (n === 'splash') { noise(t, .35, 'lowpass', 2400 * r, 260, .6); noise(t + .03, .5, 'bandpass', 1400 * r, 500, .25, .8); }
  if (n === 'grab') noise(t, .10, 'bandpass', 700 * r, 350, .4, 1.2);
  if (n === 'metal') { if (!playBuf(wbuf, wHits, 1.0, .94 + Math.random() * .14)) { for (const f of [210, 347, 523, 811]) tone(t, .55, 'square', f * r, f * .97, .07); noise(t, .2, 'lowpass', 1800, 200, .7); } }
  if (n === 'horn') for (const f of [311, 370, 466]) { const o = ac.createOscillator(), g = ac.createGain(); o.type = 'sawtooth'; o.frequency.value = f; g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(.085, t + .05); g.gain.setValueAtTime(.085, t + .8); g.gain.exponentialRampToValueAtTime(.001, t + 1.1); o.connect(g); g.connect(out); o.start(t); o.stop(t + 1.15); }
  if (n === 'charge') { tone(t, .8, 'sawtooth', 60, 420, .16); noise(t, .8, 'bandpass', 300, 3600, .22, 1.5); }
  if (n === 'bell') for (const f of [880, 1320, 2210]) tone(t, 1.3, 'sine', f, f * .995, .14);
  if (n === 'chime') { tone(t, .5, 'sine', 660, 655, .12); tone(t + .28, .7, 'sine', 523, 520, .12); }
  if (n === 'alarm') for (let i = 0; i < 8; i++) tone(t + i * .25, .24, 'square', i % 2 ? 620 : 880, i % 2 ? 600 : 860, .05);
  if (n === 'thunder') { noise(t, 3.2, 'lowpass', 520, 45, 1.0); noise(t, .5, 'lowpass', 2600, 260, .55); tone(t, 2.2, 'sine', 55, 30, .5); }
  if (n === 'wood') { if (!playBuf(wbuf, wHits, .95, .80 + Math.random() * .12)) { noise(t, .09, 'bandpass', 950 * r, 420, .6, 1.4); tone(t, .16, 'sine', 170 * r, 80, .55); noise(t, .2, 'lowpass', 1300, 150, .55); } }
  if (n === 'glass') { playBuf(wbuf, wHits, .65, 1.15 + Math.random() * .1); noise(t, .05, 'highpass', 5200, 3000, .7); for (const f of [2100, 2900, 3700, 4600]) tone(t + Math.random() * .08, .25, 'sine', f * r, f * .9, .06); noise(t + .03, .3, 'bandpass', 6000, 2500, .25, 3); }
  if (n === 'ui') tone(t, .07, 'square', 520, 760, .06);
  if (n === 'cheer') { crowd.g.cancelScheduledValues(t); crowd.g.setValueAtTime(Math.max(crowd.g.value, .02), t); crowd.g.linearRampToValueAtTime(.17, t + .18); crowd.g.exponentialRampToValueAtTime(.012, t + 2.4); }
}
export function train(level) { if (ac) { rum.g.setTargetAtTime(Math.min(.75, level), ac.currentTime, .12); rum.f.setTargetAtTime(90 + 260 * level, ac.currentTime, .2); } }
// battle music disabled
export function music() {}

// title song: loops seamlessly while the title / main menu is up, fades out when you head into the game. Browsers refuse sound
// before the first click or key press, so its audio context is only made (and the song decoded) on that first gesture: making or
// resuming it any earlier just floods the console with autoplay warnings.
let tc, tg, tf, tsrc, tbuf, tv = 0;
function tUnlock() {
  if (tc) { if (tc.state === 'suspended') tc.resume().catch(() => {}); return; }
  const e = document.getElementById('titleMusic'); if (!e) return; tc = new (window.AudioContext || window.webkitAudioContext)(); tg = tc.createGain(); tg.gain.value = on ? 1 : 0; tf = tc.createGain(); tf.gain.value = 0; tf.connect(tg); tg.connect(tc.destination);
  const txt = e.textContent.trim(), ctx = tc; setTimeout(() => fetch('data:application/octet-stream;base64,' + txt).then(r => r.arrayBuffer()).then(ab => ctx.decodeAudioData(ab)).then(d => { tbuf = d; }, err => console.warn('title song failed to decode', err)), 50);
}
for (const ev of ['pointerdown', 'keydown', 'touchstart']) addEventListener(ev, tUnlock, true);
export function title(want, dt) {
  if (!tc) return;
  if (want && tbuf && !tsrc) { tsrc = tc.createBufferSource(); tsrc.buffer = tbuf; tsrc.loop = true; tsrc.connect(tf); tsrc.start(); }
  tv += ((want ? .75 : 0) - tv) * Math.min(1, dt * (want ? 2.5 : 1.8)); if (!want && tv < .005) tv = 0; tf.gain.value = tv;
  if (!want && tv === 0 && tsrc) { tsrc.stop(); tsrc.disconnect(); tsrc = null; }   // next time the title comes up it starts from the top
}
