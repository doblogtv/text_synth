import math
import numpy as np
import pygame

# -----------------------------
# Audio settings
# -----------------------------
SAMPLE_RATE = 44100
VOLUME = 0.18
DURATION = 1.2
ATTACK = 0.008
DECAY = 0.18
SUSTAIN_LEVEL = 0.35
RELEASE = 0.25

# 8 keys -> C major scale (C4..C5)
KEY_TO_NOTE = {
    pygame.K_a: ("C4 (Do)", 261.6256),
    pygame.K_s: ("D4 (Re)", 293.6648),
    pygame.K_d: ("E4 (Mi)", 329.6276),
    pygame.K_f: ("F4 (Fa)", 349.2282),
    pygame.K_g: ("G4 (So)", 391.9954),
    pygame.K_h: ("A4 (La)", 440.0000),
    pygame.K_j: ("B4 (Si)", 493.8833),
    pygame.K_k: ("C5 (Do)", 523.2511),
}

NAME_TO_KEY = {"C4": pygame.K_a, "D4": pygame.K_s, "E4": pygame.K_d, "F4": pygame.K_f,
               "G4": pygame.K_g, "A4": pygame.K_h, "B4": pygame.K_j, "C5": pygame.K_k}

NOTE_FREQ = {"C4": 261.6256, "D4": 293.6648, "E4": 329.6276, "F4": 349.2282,
             "G4": 391.9954, "A4": 440.0000, "B4": 493.8833, "C5": 523.2511}

def adsr_envelope(n_samples: int) -> np.ndarray:
    t = np.arange(n_samples) / SAMPLE_RATE
    a, d = ATTACK, DECAY
    env = np.zeros_like(t, dtype=np.float32)
    a_end = a
    d_end = a + d

    for i, ti in enumerate(t):
        if ti < a_end:
            env[i] = ti / max(a, 1e-6)
        elif ti < d_end:
            x = (ti - a) / max(d, 1e-6)
            env[i] = (1.0 - x) * 1.0 + x * SUSTAIN_LEVEL
        else:
            env[i] = SUSTAIN_LEVEL
    return env

def piano_like_wave(freq: float, seconds: float) -> pygame.mixer.Sound:
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n) / SAMPLE_RATE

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
    wave *= adsr_envelope(n)

    r_len = int(SAMPLE_RATE * RELEASE)
    if 0 < r_len < n:
        fade = np.linspace(1.0, 0.0, r_len, dtype=np.float32)
        wave[-r_len:] *= fade

    wave *= VOLUME
    audio = (wave * 32767.0).astype(np.int16)
    return pygame.mixer.Sound(buffer=audio.tobytes())

# -----------------------------
# Score utils
# Each event: (time_sec_from_start, note_name or "REST")
# -----------------------------
def make_happy_like_score(bpm: float):
    """
    “Happy風”の雰囲気:
      - 明るいCメジャー
      - 2小節単位のコール&レスポンスっぽいモチーフ
      - 8分中心 + たまにシンコペ
      - 4小節ループ（完全オリジナルのメロディ）
    """
    beat = 60.0 / bpm
    eighth = beat / 2
    sixteenth = beat / 4

    # 4 bars, 4/4. Notes are within C4..C5 only.
    # Motif A (bar 1-2): bouncy climb, little syncopation
    motif_a = [
        "E4","G4","A4","G4",  "E4","D4","E4","REST",
        "G4","A4","C5","A4",  "G4","E4","D4","REST",
    ]
    # Motif B (bar 3-4): answer phrase, ends on C to feel resolved
    motif_b = [
        "E4","G4","A4","G4",  "E4","G4","A4","REST",
        "G4","E4","D4","E4",  "D4","C4","C4","REST",
    ]

    # timing pattern: mostly 8ths, with a couple 16th pushes (syncopation)
    # We'll schedule 16 steps per bar (16ths) but place notes sparsely.
    # Here: each token in motif is an 8th slot, but we add a few ahead-of-beat pushes.
    seq = motif_a + motif_b  # 32 eighth-notes = 4 bars

    score = []
    t = 0.0
    for i, n in enumerate(seq):
        # Add a couple "push" notes slightly early to create groove (not copying any song)
        push = 0.0
        if i in (6, 18, 22, 27):  # arbitrary spots
            push = -sixteenth * 0.6

        if n != "REST":
            score.append((max(0.0, t + push), n))
        t += eighth

    # Tiny pickup before looping feel (optional)
    score.append((t, "REST"))
    return score, t  # return loop length too

def main():
    pygame.init()
    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=512)
    pygame.mixer.init()

    screen = pygame.display.set_mode((820, 300))
    pygame.display.set_caption("Keyboard Piano + 'Happy-like' Original AutoPlay (SPACE)")

    sounds = {name: piano_like_wave(freq, DURATION) for name, freq in NOTE_FREQ.items()}

    font = pygame.font.SysFont(None, 26)

    BPM = 160.0
    score, loop_len = make_happy_like_score(BPM)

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
                    for name, k in NAME_TO_KEY.items():
                        if k == event.key:
                            sounds[name].play()
                            break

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

        # autoplay tick
        if autoplay:
            elapsed = (now_ms - start_ms) / 1000.0

            # fire events
            while next_idx < len(score) and elapsed >= score[next_idx][0]:
                _, note = score[next_idx]
                if note != "REST":
                    sounds[note].play()
                next_idx += 1

            # loop or stop
            if next_idx >= len(score):
                if looping:
                    start()  # restart cleanly
                else:
                    autoplay = False

        # UI
        screen.fill((15, 15, 22))
        lines = [
            "Manual: a s d f g h j k = Do Re Mi Fa So La Si Do",
            "AutoPlay: SPACE start/stop   |   L: loop on/off   |   ↑↓: BPM +/-",
            f"BPM={BPM:.1f}   AutoPlay={'ON' if autoplay else 'OFF'}   Loop={'ON' if looping else 'OFF'}",
            "This is an original 'happy-like' groove (major, bouncy, syncopated) — not any copyrighted melody.",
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
