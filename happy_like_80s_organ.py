import math
import numpy as np
import pygame

# -----------------------------
# Audio / Engine settings
# -----------------------------
SAMPLE_RATE = 44100
BUFFER = 512

# manual note length (for keyboard play)
MANUAL_NOTE_SEC = 1.2

# 8 keys -> C major scale (C4..C5)
KEY_TO_NOTE = {
    pygame.K_a: ("C4", 261.6256),
    pygame.K_s: ("D4", 293.6648),
    pygame.K_d: ("E4", 329.6276),
    pygame.K_f: ("F4", 349.2282),
    pygame.K_g: ("G4", 391.9954),
    pygame.K_h: ("A4", 440.0000),
    pygame.K_j: ("B4", 493.8833),
    pygame.K_k: ("C5", 523.2511),
}

NOTE_FREQ = {name: freq for (name, freq) in [v for v in KEY_TO_NOTE.values()]}
NAME_TO_KEY = {"C4": pygame.K_a, "D4": pygame.K_s, "E4": pygame.K_d, "F4": pygame.K_f,
               "G4": pygame.K_g, "A4": pygame.K_h, "B4": pygame.K_j, "C5": pygame.K_k}

# -----------------------------
# Utility: envelopes
# -----------------------------
def env_organ(n: int, attack_s=0.006, release_s=0.09):
    """Organ-like: fast attack, then flat sustain. End has a short release fade."""
    a = int(SAMPLE_RATE * attack_s)
    r = int(SAMPLE_RATE * release_s)
    env = np.ones(n, dtype=np.float32)

    if a > 1:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)

    if r > 1 and r < n:
        env[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)

    return env

def env_pianoish(n: int, attack_s=0.008, decay_s=0.18, sustain_level=0.35, release_s=0.25):
    """簡易ピアノ風ADSR（前のまま）"""
    t = np.arange(n) / SAMPLE_RATE
    a, d = attack_s, decay_s
    env = np.zeros_like(t, dtype=np.float32)
    a_end = a
    d_end = a + d
    for i, ti in enumerate(t):
        if ti < a_end:
            env[i] = ti / max(a, 1e-6)
        elif ti < d_end:
            x = (ti - a) / max(d, 1e-6)
            env[i] = (1.0 - x) * 1.0 + x * sustain_level
        else:
            env[i] = sustain_level

    r_len = int(SAMPLE_RATE * release_s)
    if 0 < r_len < n:
        env[-r_len:] *= np.linspace(1.0, 0.0, r_len, dtype=np.float32)

    return env

# -----------------------------
# 80s Electronic Organ Synth
# -----------------------------
def organ_80s_sound(freq: float, seconds: float, volume=0.22) -> pygame.mixer.Sound:
    """
    80s電子オルガン風（加算合成 + vibrato + chorusっぽい揺れ + key click）
    - drawbar-like partials
    - subtle vibrato (LFO on phase)
    - slight chorus (two detuned voices)
    - key click (tiny noise at attack)
    """
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

    # --- LFO (vibrato / chorus) ---
    vib_rate = 5.8  # Hz
    vib_depth = 0.0045  # frequency modulation depth (as fraction)
    lfo = np.sin(2 * math.pi * vib_rate * t).astype(np.float32)

    # Two "voices" slightly detuned (chorus)
    detune_hz = 0.9
    f1 = freq * (1.0 + vib_depth * lfo)
    f2 = (freq + detune_hz) * (1.0 + (vib_depth * 0.8) * np.sin(2 * math.pi * (vib_rate * 0.97) * t).astype(np.float32))

    # --- Drawbar-ish harmonic recipe (not a real Hammond, just "that vibe") ---
    # partials: 1st, 2nd, 3rd, 4th, 5th, 6th, 8th
    partials = [
        (1, 1.00),
        (2, 0.55),
        (3, 0.40),
        (4, 0.25),
        (5, 0.18),
        (6, 0.12),
        (8, 0.10),
    ]

    def add_partials(f):
        sig = np.zeros_like(t, dtype=np.float32)
        for k, amp in partials:
            sig += amp * np.sin(2 * math.pi * (k * f) * t).astype(np.float32)
        return sig

    wave = 0.62 * add_partials(f1) + 0.38 * add_partials(f2)

    # soft saturation (80s organ/keyboard amp-ish)
    wave = np.tanh(1.6 * wave).astype(np.float32)

    # key click (short noise burst at attack)
    click_len = int(SAMPLE_RATE * 0.006)
    if click_len > 2:
        click = (np.random.uniform(-1, 1, click_len).astype(np.float32)) * 0.18
        # highpass-ish: differentiate to emphasize click
        click[1:] = click[1:] - 0.9 * click[:-1]
        wave[:click_len] += click

    # organ envelope: quick attack, mostly sustain
    wave *= env_organ(n, attack_s=0.006, release_s=0.11)

    # normalize & volume
    wave /= max(np.max(np.abs(wave)), 1e-6)
    wave *= volume

    audio = (wave * 32767.0).astype(np.int16)
    return pygame.mixer.Sound(buffer=audio.tobytes())

def piano_like_sound(freq: float, seconds: float, volume=0.18) -> pygame.mixer.Sound:
    """比較用：前のピアノ寄り（軽量）"""
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

    detune = 0.7
    f1, f2 = freq, freq + detune

    wave = (
        1.00 * np.sin(2 * math.pi * f1 * t) +
        0.55 * np.sin(2 * math.pi * 2 * f1 * t) +
        0.30 * np.sin(2 * math.pi * 3 * f1 * t) +
        0.18 * np.sin(2 * math.pi * 4 * f1 * t) +
        0.75 * np.sin(2 * math.pi * f2 * t)
    ).astype(np.float32)

    wave /= max(np.max(np.abs(wave)), 1e-6)
    wave *= env_pianoish(n)
    wave *= volume

    audio = (wave * 32767.0).astype(np.int16)
    return pygame.mixer.Sound(buffer=audio.tobytes())

# -----------------------------
# Autoplay: "Happy-like" original score
# -----------------------------
def make_happy_like_score(bpm: float):
    beat = 60.0 / bpm
    eighth = beat / 2
    sixteenth = beat / 4

    motif_a = [
        "E4","G4","A4","G4",  "E4","D4","E4","REST",
        "G4","A4","C5","A4",  "G4","E4","D4","REST",
    ]
    motif_b = [
        "E4","G4","A4","G4",  "E4","G4","A4","REST",
        "G4","E4","D4","E4",  "D4","C4","C4","REST",
    ]
    seq = motif_a + motif_b

    score = []
    t = 0.0
    for i, n in enumerate(seq):
        push = 0.0
        if i in (6, 18, 22, 27):
            push = -sixteenth * 0.6
        if n != "REST":
            score.append((max(0.0, t + push), n))
        t += eighth

    score.append((t, "REST"))
    return score, t

# -----------------------------
# Main
# -----------------------------
def main():
    pygame.init()
    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=BUFFER)
    pygame.mixer.init()

    screen = pygame.display.set_mode((860, 320))
    pygame.display.set_caption("80s Electronic Organ vibe: SPACE autoplay | a..k manual | O toggle timbre")

    font = pygame.font.SysFont(None, 26)

    BPM = 160.0
    score, loop_len = make_happy_like_score(BPM)

    # Timbre toggle
    timbre = "ORGAN"  # or "PIANO"

    # Pre-generate sounds per timbre
    def build_sounds(timbre_name: str):
        snds = {}
        for name, freq in NOTE_FREQ.items():
            if timbre_name == "ORGAN":
                snds[name] = organ_80s_sound(freq, MANUAL_NOTE_SEC)
            else:
                snds[name] = piano_like_sound(freq, MANUAL_NOTE_SEC)
        return snds

    sounds = build_sounds(timbre)

    autoplay = False
    looping = True
    start_ms = 0
    next_idx = 0

    def start():
        nonlocal autoplay, start_ms, next_idx
        autoplay = True
        start_ms = pygame.time.get_ticks()
        next_idx = 0

    def stop():
        nonlocal autoplay
        autoplay = False

    running = True
    clock = pygame.time.Clock()

    while running:
        now_ms = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                # manual play
                if event.key in KEY_TO_NOTE:
                    note_name, _ = KEY_TO_NOTE[event.key]
                    sounds[note_name].play()

                # autoplay toggle
                if event.key == pygame.K_SPACE:
                    if autoplay:
                        stop()
                    else:
                        start()

                # loop toggle
                if event.key == pygame.K_l:
                    looping = not looping

                # tempo adjust
                if event.key == pygame.K_UP:
                    BPM = min(220.0, BPM + 5.0)
                    score, loop_len = make_happy_like_score(BPM)
                    if autoplay:
                        start()
                if event.key == pygame.K_DOWN:
                    BPM = max(90.0, BPM - 5.0)
                    score, loop_len = make_happy_like_score(BPM)
                    if autoplay:
                        start()

                # timbre toggle
                if event.key == pygame.K_o:
                    timbre = "PIANO" if timbre == "ORGAN" else "ORGAN"
                    sounds = build_sounds(timbre)

        # autoplay tick
        if autoplay:
            elapsed = (now_ms - start_ms) / 1000.0
            while next_idx < len(score) and elapsed >= score[next_idx][0]:
                _, note = score[next_idx]
                if note != "REST":
                    sounds[note].play()
                next_idx += 1

            if next_idx >= len(score):
                if looping:
                    start()
                else:
                    autoplay = False

        # UI
        screen.fill((15, 15, 22))
        lines = [
            "Manual: a s d f g h j k = Do Re Mi Fa So La Si Do",
            "AutoPlay: SPACE start/stop | L loop | ↑↓ BPM +/- | O timbre toggle (ORGAN/PIANO)",
            f"BPM={BPM:.1f}  AutoPlay={'ON' if autoplay else 'OFF'}  Loop={'ON' if looping else 'OFF'}  Timbre={timbre}",
            "80s organ vibe: additive partials + vibrato/chorus + key click + soft saturation",
        ]
        y = 28
        for line in lines:
            surf = font.render(line, True, (230, 230, 230))
            screen.blit(surf, (20, y))
            y += 32

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()
