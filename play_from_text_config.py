import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

import numpy as np
import pygame


CONFIG_PATH = "synth_config.json"


# =========================
# Config I/O
# =========================
def write_default_config(path: str = CONFIG_PATH) -> None:
    """音源パラメータ(数値)のデフォルトJSONを作成する。"""
    default = {
        "audio": {
            "sample_rate": 44100,
            "buffer": 512,
            "channels": 1,
            "master_volume": 0.9
        },
        "scale": {
            "notes": {
                "C4": 261.6256, "D4": 293.6648, "E4": 329.6276, "F4": 349.2282,
                "G4": 391.9954, "A4": 440.0000, "B4": 493.8833, "C5": 523.2511
            },
            "keymap": {
                "a": "C4", "s": "D4", "d": "E4", "f": "F4",
                "g": "G4", "h": "A4", "j": "B4", "k": "C5"
            }
        },
        "instruments": {
            "piano": {
                "seconds": 1.2,
                "volume": 0.18,
                "detune_hz": 0.7,
                "partials": [[1, 1.00], [2, 0.55], [3, 0.30], [4, 0.18]],
                "env": {
                    "attack_s": 0.008,
                    "decay_s": 0.18,
                    "sustain_level": 0.35,
                    "release_s": 0.25
                },
                "saturation_drive": 0.0
            },
            "organ80s": {
                "seconds": 1.2,
                "volume": 0.22,
                "detune_hz": 0.9,
                "vib_rate_hz": 5.8,
                "vib_depth": 0.0045,
                "partials": [[1, 1.00], [2, 0.55], [3, 0.40], [4, 0.25], [5, 0.18], [6, 0.12], [8, 0.10]],
                "env": {
                    "attack_s": 0.006,
                    "release_s": 0.11
                },
                "key_click": {
                    "len_s": 0.006,
                    "level": 0.18
                },
                "saturation_drive": 1.6
            },
            "drums": {
                "kick": {
                    "seconds": 0.35,
                    "volume": 0.85,
                    "start_freq": 160.0,
                    "end_freq": 52.0,
                    "pitch_env_time": 0.05,
                    "pitch_curve": "exp",
                    "amp_env": {"attack_s": 0.002, "decay_s": 0.14, "release_s": 0.08},
                    "click": {"len_s": 0.004, "level": 0.20},
                    "drive": 1.2
                },
                "snare": {
                    "seconds": 0.30,
                    "volume": 0.70,
                    "tone_freq": 190.0,
                    "tone_level": 0.35,
                    "noise_level": 0.85,
                    "env": {"attack_s": 0.001, "decay_s": 0.18, "release_s": 0.08},
                    "noise_filter": {"highpass_hz": 1800.0, "lowpass_hz": 12000.0},
                    "drive": 1.1
                },
                "hihat_closed": {
                    "seconds": 0.08,
                    "volume": 0.55,
                    "noise_level": 1.0,
                    "env": {"attack_s": 0.0008, "decay_s": 0.04, "release_s": 0.02},
                    "filter": {"highpass_hz": 7000.0, "lowpass_hz": 16000.0},
                    "metal_partials": [1.0, 1.34, 1.72, 2.41, 2.98],
                    "metal_level": 0.35,
                    "drive": 1.0,
                    "choke_group": "hh"
                },
                "hihat_open": {
                    "seconds": 0.55,
                    "volume": 0.55,
                    "noise_level": 1.0,
                    "env": {"attack_s": 0.0008, "decay_s": 0.28, "release_s": 0.18},
                    "filter": {"highpass_hz": 6500.0, "lowpass_hz": 16000.0},
                    "metal_partials": [1.0, 1.34, 1.72, 2.41, 2.98],
                    "metal_level": 0.40,
                    "drive": 1.0,
                    "choke_group": "hh"
                }
            }
        },
        "autoplay": {
            "bpm": 160.0,
            "loop": True
        }
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(default, f, ensure_ascii=False, indent=2)


def load_config(path: str = CONFIG_PATH) -> dict:
    if not os.path.exists(path):
        write_default_config(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================
# DSP helpers
# =========================
def _normalize(x: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 1e-9:
        return x
    return x / peak


def env_adsr(sr: int, seconds: float, attack_s: float, decay_s: float, sustain_level: float, release_s: float) -> np.ndarray:
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.zeros(n, dtype=np.float32)

    a_end = attack_s
    d_end = attack_s + decay_s

    for i, ti in enumerate(t):
        if ti < a_end:
            env[i] = ti / max(attack_s, 1e-6)
        elif ti < d_end:
            x = (ti - attack_s) / max(decay_s, 1e-6)
            env[i] = (1.0 - x) * 1.0 + x * sustain_level
        else:
            env[i] = sustain_level

    r = int(sr * release_s)
    if 0 < r < n:
        env[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)

    return env


def env_organ(sr: int, seconds: float, attack_s: float, release_s: float) -> np.ndarray:
    n = int(sr * seconds)
    env = np.ones(n, dtype=np.float32)
    a = int(sr * attack_s)
    r = int(sr * release_s)
    if a > 1:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if r > 1 and r < n:
        env[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)
    return env


def onepole_highpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    # simple 1-pole HP via RC (good enough for noise shaping)
    if cutoff_hz <= 0:
        return x
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    y = np.zeros_like(x, dtype=np.float32)
    y[0] = x[0]
    for i in range(1, x.size):
        y[i] = alpha * (y[i - 1] + x[i] - x[i - 1])
    return y


def onepole_lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    if cutoff_hz <= 0:
        return x
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    y = np.zeros_like(x, dtype=np.float32)
    y[0] = x[0]
    for i in range(1, x.size):
        y[i] = y[i - 1] + alpha * (x[i] - y[i - 1])
    return y


def soft_saturate(x: np.ndarray, drive: float) -> np.ndarray:
    if drive <= 0:
        return x
    return np.tanh(drive * x).astype(np.float32)


# =========================
# Synth: Piano / Organ
# =========================
def synth_piano(sr: int, freq: float, p: dict) -> np.ndarray:
    seconds = float(p["seconds"])
    volume = float(p["volume"])
    detune_hz = float(p["detune_hz"])
    partials = [(int(k), float(a)) for k, a in p["partials"]]
    envp = p["env"]

    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr

    f1 = freq
    f2 = freq + detune_hz

    sig = np.zeros(n, dtype=np.float32)
    for k, amp in partials:
        sig += amp * np.sin(2 * math.pi * (k * f1) * t).astype(np.float32)
        sig += (amp * 0.8) * np.sin(2 * math.pi * (k * f2) * t).astype(np.float32)

    sig = _normalize(sig)

    env = env_adsr(
        sr, seconds,
        float(envp["attack_s"]),
        float(envp["decay_s"]),
        float(envp["sustain_level"]),
        float(envp["release_s"]),
    )
    sig *= env

    sig = soft_saturate(sig, float(p.get("saturation_drive", 0.0)))
    sig = _normalize(sig) * volume
    return sig.astype(np.float32)


def synth_organ80s(sr: int, freq: float, p: dict) -> np.ndarray:
    seconds = float(p["seconds"])
    volume = float(p["volume"])
    detune_hz = float(p["detune_hz"])
    vib_rate = float(p["vib_rate_hz"])
    vib_depth = float(p["vib_depth"])
    partials = [(int(k), float(a)) for k, a in p["partials"]]

    envp = p["env"]
    clickp = p["key_click"]
    drive = float(p.get("saturation_drive", 1.6))

    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr

    lfo = np.sin(2 * math.pi * vib_rate * t).astype(np.float32)
    f1 = freq * (1.0 + vib_depth * lfo)

    lfo2 = np.sin(2 * math.pi * (vib_rate * 0.97) * t).astype(np.float32)
    f2 = (freq + detune_hz) * (1.0 + (vib_depth * 0.8) * lfo2)

    def add_partials(ff: np.ndarray) -> np.ndarray:
        s = np.zeros(n, dtype=np.float32)
        for k, amp in partials:
            s += amp * np.sin(2 * math.pi * (k * ff) * t).astype(np.float32)
        return s

    sig = 0.62 * add_partials(f1) + 0.38 * add_partials(f2)
    sig = soft_saturate(sig, drive)

    # key click
    click_len = int(sr * float(clickp["len_s"]))
    if click_len > 2:
        click = (np.random.uniform(-1, 1, click_len).astype(np.float32)) * float(clickp["level"])
        click[1:] = click[1:] - 0.9 * click[:-1]  # emphasize attack
        sig[:click_len] += click

    env = env_organ(sr, seconds, float(envp["attack_s"]), float(envp["release_s"]))
    sig *= env

    sig = _normalize(sig) * volume
    return sig.astype(np.float32)


# =========================
# Synth: Drums
# =========================
def synth_kick(sr: int, p: dict) -> np.ndarray:
    seconds = float(p["seconds"])
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr

    start_f = float(p["start_freq"])
    end_f = float(p["end_freq"])
    env_time = float(p["pitch_env_time"])
    curve = str(p.get("pitch_curve", "exp")).lower()

    # pitch envelope: f(t)
    if curve == "linear":
        f = np.linspace(start_f, end_f, n, dtype=np.float32)
    else:
        # exponential-ish drop
        k = max(env_time, 1e-3)
        f = end_f + (start_f - end_f) * np.exp(-t / k).astype(np.float32)

    # integrate phase
    phase = np.cumsum(2.0 * math.pi * f / sr).astype(np.float32)
    body = np.sin(phase).astype(np.float32)

    # amp env
    a = float(p["amp_env"]["attack_s"])
    d = float(p["amp_env"]["decay_s"])
    r = float(p["amp_env"]["release_s"])
    env = env_adsr(sr, seconds, a, d, 0.0, r)
    sig = body * env

    # click
    click_len = int(sr * float(p["click"]["len_s"]))
    if click_len > 2:
        click = (np.random.uniform(-1, 1, click_len).astype(np.float32)) * float(p["click"]["level"])
        click = onepole_highpass(click, sr, 3000.0)
        sig[:click_len] += click

    sig = soft_saturate(sig, float(p.get("drive", 0.0)))
    sig = _normalize(sig) * float(p["volume"])
    return sig.astype(np.float32)


def synth_snare(sr: int, p: dict) -> np.ndarray:
    seconds = float(p["seconds"])
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr

    tone_freq = float(p["tone_freq"])
    tone_level = float(p["tone_level"])
    noise_level = float(p["noise_level"])

    # tone
    tone = np.sin(2 * math.pi * tone_freq * t).astype(np.float32)

    # noise
    noise = np.random.uniform(-1, 1, n).astype(np.float32)

    # noise filter
    hp = float(p["noise_filter"]["highpass_hz"])
    lp = float(p["noise_filter"]["lowpass_hz"])
    noise = onepole_highpass(noise, sr, hp)
    noise = onepole_lowpass(noise, sr, lp)

    envp = p["env"]
    env = env_adsr(sr, seconds, float(envp["attack_s"]), float(envp["decay_s"]), 0.0, float(envp["release_s"]))

    sig = (tone_level * tone + noise_level * noise) * env
    sig = soft_saturate(sig, float(p.get("drive", 0.0)))
    sig = _normalize(sig) * float(p["volume"])
    return sig.astype(np.float32)


def synth_hihat(sr: int, p: dict) -> np.ndarray:
    seconds = float(p["seconds"])
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr

    noise = np.random.uniform(-1, 1, n).astype(np.float32) * float(p["noise_level"])

    # metallic partials (very simple)
    metal_level = float(p.get("metal_level", 0.0))
    partials = [float(x) for x in p.get("metal_partials", [])]
    metal = np.zeros(n, dtype=np.float32)
    if partials and metal_level > 0:
        base = 700.0  # arbitrary metallic base
        for r in partials:
            metal += np.sin(2 * math.pi * (base * r) * t).astype(np.float32)
        metal = _normalize(metal) * metal_level

    sig = noise + metal

    # filter
    hp = float(p["filter"]["highpass_hz"])
    lp = float(p["filter"]["lowpass_hz"])
    sig = onepole_highpass(sig, sr, hp)
    sig = onepole_lowpass(sig, sr, lp)

    envp = p["env"]
    env = env_adsr(sr, seconds, float(envp["attack_s"]), float(envp["decay_s"]), 0.0, float(envp["release_s"]))
    sig *= env

    sig = soft_saturate(sig, float(p.get("drive", 0.0)))
    sig = _normalize(sig) * float(p["volume"])
    return sig.astype(np.float32)


def to_sound_mono_int16(x: np.ndarray) -> pygame.mixer.Sound:
    audio = (x * 32767.0).astype(np.int16)
    return pygame.mixer.Sound(buffer=audio.tobytes())


# =========================
# Autoplay (original "happy-like" vibe)
# =========================
def make_happy_like_score(bpm: float) -> List[Tuple[float, Union[str, Tuple[str, ...]]]]:
    beat = 60.0 / bpm
    eighth = beat / 2
    sixteenth = beat / 4

    motif_a = [
        "E4","G4","A4","G4",  "E4","D4","E4",None,
        "G4","A4","C5","A4",  "G4","E4","D4",None,
    ]
    motif_b = [
        "E4","G4","A4","G4",  "E4","G4","A4",None,
        "G4","E4","D4","E4",  "D4","C4","C4",None,
    ]
    seq = motif_a + motif_b

    score = []
    t = 0.0
    for i, n in enumerate(seq):
        push = 0.0
        if i in (6, 18, 22, 27):
            push = -sixteenth * 0.6
        if n is not None:
            score.append((max(0.0, t + push), n))
        t += eighth
    return score


# =========================
# Main
# =========================
def main():
    cfg = load_config(CONFIG_PATH)

    sr = int(cfg["audio"]["sample_rate"])
    buf = int(cfg["audio"]["buffer"])
    channels = int(cfg["audio"]["channels"])
    master = float(cfg["audio"].get("master_volume", 1.0))

    pygame.init()
    pygame.mixer.pre_init(frequency=sr, size=-16, channels=channels, buffer=buf)
    pygame.mixer.init()

    screen = pygame.display.set_mode((920, 360))
    pygame.display.set_caption("Play Synth from Text Config (JSON)")

    font = pygame.font.SysFont(None, 24)

    notes = cfg["scale"]["notes"]
    keymap = cfg["scale"]["keymap"]  # 'a' -> 'C4'
    pygame_keymap = {
        pygame.K_a: keymap.get("a"), pygame.K_s: keymap.get("s"), pygame.K_d: keymap.get("d"), pygame.K_f: keymap.get("f"),
        pygame.K_g: keymap.get("g"), pygame.K_h: keymap.get("h"), pygame.K_j: keymap.get("j"), pygame.K_k: keymap.get("k"),
    }

    # Build instrument sounds from config
    piano_p = cfg["instruments"]["piano"]
    organ_p = cfg["instruments"]["organ80s"]
    drums_p = cfg["instruments"]["drums"]

    # current melodic timbre
    timbre = "organ80s"  # start with organ

    def build_melodic_sounds(which: str) -> Dict[str, pygame.mixer.Sound]:
        snds = {}
        for name, freq in notes.items():
            if which == "piano":
                wav = synth_piano(sr, float(freq), piano_p)
            else:
                wav = synth_organ80s(sr, float(freq), organ_p)
            wav *= master
            snds[name] = to_sound_mono_int16(wav)
        return snds

    melodic = build_melodic_sounds(timbre)

    # drums
    kick = to_sound_mono_int16(synth_kick(sr, drums_p["kick"]) * master)
    snare = to_sound_mono_int16(synth_snare(sr, drums_p["snare"]) * master)
    hh_c = to_sound_mono_int16(synth_hihat(sr, drums_p["hihat_closed"]) * master)
    hh_o = to_sound_mono_int16(synth_hihat(sr, drums_p["hihat_open"]) * master)

    # choke group for hi-hat
    hh_channel = pygame.mixer.Channel(1)  # dedicated channel

    # autoplay
    bpm = float(cfg["autoplay"]["bpm"])
    loop = bool(cfg["autoplay"]["loop"])
    score = make_happy_like_score(bpm)
    autoplay = False
    start_ms = 0
    next_idx = 0

    def start_autoplay():
        nonlocal autoplay, start_ms, next_idx
        autoplay = True
        start_ms = pygame.time.get_ticks()
        next_idx = 0

    def stop_autoplay():
        nonlocal autoplay
        autoplay = False

    # Help text
    help_lines = [
        f"Config: {CONFIG_PATH}  (F2: write default config)",
        "Scale: a s d f g h j k  = Do Re Mi Fa So La Si Do",
        "Drums: Z=Kick  X=Snare  C=HH(closed)  V=HH(open)",
        "SPACE=Autoplay (original happy-like vibe)  |  T=Toggle Timbre (Organ/Piano)",
        "ESC=Quit  |  R=Reload config (rebuild sounds)",
    ]

    clock = pygame.time.Clock()
    running = True

    while running:
        now_ms = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                # melodic keys
                if event.key in pygame_keymap and pygame_keymap[event.key]:
                    note_name = pygame_keymap[event.key]
                    if note_name in melodic:
                        melodic[note_name].play()

                # drums
                if event.key == pygame.K_z:
                    kick.play()
                if event.key == pygame.K_x:
                    snare.play()
                if event.key == pygame.K_c:
                    hh_channel.stop()
                    hh_channel.play(hh_c)
                if event.key == pygame.K_v:
                    hh_channel.stop()
                    hh_channel.play(hh_o)

                # autoplay toggle
                if event.key == pygame.K_SPACE:
                    if autoplay:
                        stop_autoplay()
                    else:
                        start_autoplay()

                # timbre toggle
                if event.key == pygame.K_t:
                    timbre = "piano" if timbre == "organ80s" else "organ80s"
                    melodic = build_melodic_sounds(timbre)

                # reload config
                if event.key == pygame.K_r:
                    cfg = load_config(CONFIG_PATH)
                    sr = int(cfg["audio"]["sample_rate"])
                    # 注意: sr/buffer/channels を変えるなら pygame.mixer 再初期化が必要。
                    # ここでは「音色パラメータ」を再読込する用途に限定。
                    notes = cfg["scale"]["notes"]
                    piano_p = cfg["instruments"]["piano"]
                    organ_p = cfg["instruments"]["organ80s"]
                    drums_p = cfg["instruments"]["drums"]
                    bpm = float(cfg["autoplay"]["bpm"])
                    loop = bool(cfg["autoplay"]["loop"])
                    score = make_happy_like_score(bpm)

                    melodic = build_melodic_sounds(timbre)

                    kick = to_sound_mono_int16(synth_kick(sr, drums_p["kick"]) * master)
                    snare = to_sound_mono_int16(synth_snare(sr, drums_p["snare"]) * master)
                    hh_c = to_sound_mono_int16(synth_hihat(sr, drums_p["hihat_closed"]) * master)
                    hh_o = to_sound_mono_int16(synth_hihat(sr, drums_p["hihat_open"]) * master)

                # write default config
                if event.key == pygame.K_F2:
                    write_default_config(CONFIG_PATH)

        # autoplay tick
        if autoplay:
            elapsed = (now_ms - start_ms) / 1000.0
            while next_idx < len(score) and elapsed >= score[next_idx][0]:
                _, note = score[next_idx]
                if note in melodic:
                    melodic[note].play()
                next_idx += 1
            if next_idx >= len(score):
                if loop:
                    start_autoplay()
                else:
                    autoplay = False

        # UI
        screen.fill((15, 15, 22))
        y = 18
        for line in help_lines:
            screen.blit(font.render(line, True, (230, 230, 230)), (18, y))
            y += 28

        screen.blit(font.render(f"Timbre: {timbre}   Autoplay: {'ON' if autoplay else 'OFF'}   BPM: {bpm}", True, (210, 210, 210)), (18, y + 6))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
