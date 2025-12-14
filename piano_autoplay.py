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

NAME_TO_KEY = {
    "C4": pygame.K_a,
    "D4": pygame.K_s,
    "E4": pygame.K_d,
    "F4": pygame.K_f,
    "G4": pygame.K_g,
    "A4": pygame.K_h,
    "B4": pygame.K_j,
    "C5": pygame.K_k,
}

NOTE_FREQ = {
    "C4": 261.6256,
    "D4": 293.6648,
    "E4": 329.6276,
    "F4": 349.2282,
    "G4": 391.9954,
    "A4": 440.0000,
    "B4": 493.8833,
    "C5": 523.2511,
}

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

    env = adsr_envelope(n)
    wave *= env

    r_len = int(SAMPLE_RATE * RELEASE)
    if 0 < r_len < n:
        fade = np.linspace(1.0, 0.0, r_len, dtype=np.float32)
        wave[-r_len:] *= fade

    wave *= VOLUME
    audio = (wave * 32767.0).astype(np.int16)
    return pygame.mixer.Sound(buffer=audio.tobytes())

# -----------------------------
# Auto-play: score format
# Each event: (time_sec_from_start, note_name or "REST")
# Example below is just a demo, NOT any copyrighted melody.
# -----------------------------
def build_demo_score(bpm: float):
    beat = 60.0 / bpm
    # 8th notes demo: C D E G | G E D C
    seq = ["C4","D4","E4","G4","G4","E4","D4","C4"]
    score = []
    t = 0.0
    for n in seq:
        score.append((t, n))
        t += beat / 2
    # small rest
    score.append((t, "REST"))
    return score

def main():
    pygame.init()
    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=512)
    pygame.mixer.init()

    screen = pygame.display.set_mode((760, 260))
    pygame.display.set_caption("Keyboard Piano + AutoPlay (Space to start/stop)")

    # Pre-generate sounds
    sounds = {name: piano_like_wave(freq, DURATION) for name, freq in NOTE_FREQ.items()}

    font = pygame.font.SysFont(None, 26)

    # Autoplay state
    BPM = 160.0
    score = build_demo_score(BPM)
    playing = False
    start_ms = 0
    next_idx = 0

    def start_autoplay():
        nonlocal playing, start_ms, next_idx
        playing = True
        start_ms = pygame.time.get_ticks()
        next_idx = 0

    def stop_autoplay():
        nonlocal playing
        playing = False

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

                # manual play (a..k)
                if event.key in KEY_TO_NOTE:
                    _, freq = KEY_TO_NOTE[event.key]
                    # find closest name by mapping (since we used fixed set)
                    # just play based on key->note name
                    for name, k in NAME_TO_KEY.items():
                        if k == event.key:
                            sounds[name].play()
                            break

                # autoplay toggle
                if event.key == pygame.K_SPACE:
                    if playing:
                        stop_autoplay()
                    else:
                        start_autoplay()

        # Autoplay tick
        if playing:
            elapsed = (now_ms - start_ms) / 1000.0
            while next_idx < len(score) and elapsed >= score[next_idx][0]:
                _, note = score[next_idx]
                if note != "REST":
                    sounds[note].play()
                next_idx += 1
            if next_idx >= len(score):
                playing = False

        # UI
        screen.fill((15, 15, 22))
        lines = [
            "Manual: a s d f g h j k = Do Re Mi Fa So La Si Do",
            "AutoPlay: SPACE to start/stop (demo score). ESC to quit.",
            f"BPM={BPM:.1f}  Autoplay={'ON' if playing else 'OFF'}",
            "To play a real song: load your own MIDI/notes and convert to (time_sec, note).",
        ]
        y = 30
        for line in lines:
            surf = font.render(line, True, (230, 230, 230))
            screen.blit(surf, (20, y))
            y += 32

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()
