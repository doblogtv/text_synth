import math
import numpy as np
import pygame

# -----------------------------
# 設定
# -----------------------------
SAMPLE_RATE = 44100
VOLUME = 0.18          # 全体音量（大きすぎると割れるので控えめ）
DURATION = 1.2         # 1音の最大長（秒）
ATTACK = 0.008         # 立ち上がり（秒）
DECAY = 0.18           # 減衰（秒）
SUSTAIN_LEVEL = 0.35   # サスティンレベル
RELEASE = 0.25         # 離した後の余韻（秒）

# キー → 周波数（C4 から C5）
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

def adsr_envelope(n_samples: int) -> np.ndarray:
    """簡易ADSR。長さ n_samples のエンベロープを返す。"""
    t = np.arange(n_samples) / SAMPLE_RATE

    a = ATTACK
    d = DECAY
    r = RELEASE

    env = np.zeros_like(t, dtype=np.float32)

    # Attack
    a_end = a
    # Decay
    d_end = a + d

    for i, ti in enumerate(t):
        if ti < a_end:
            env[i] = ti / max(a, 1e-6)
        elif ti < d_end:
            # 1.0 -> sustain
            x = (ti - a) / max(d, 1e-6)
            env[i] = (1.0 - x) * 1.0 + x * SUSTAIN_LEVEL
        else:
            env[i] = SUSTAIN_LEVEL

    return env

def piano_like_wave(freq: float, seconds: float) -> pygame.mixer.Sound:
    """
    ピアノっぽさを出すために
    - 基音 + 倍音少し
    - ほんの少しデチューン（揺れ）
    - エンベロープで減衰
    を合成。
    """
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n) / SAMPLE_RATE

    # ほんの少しデチューン（2本の弦っぽさ）
    detune = 0.7  # Hz程度の微小差
    f1 = freq
    f2 = freq + detune

    # 倍音（ピアノは倍音強め）
    # 係数は適当に「それっぽい」値
    wave = (
        1.00 * np.sin(2 * math.pi * f1 * t) +
        0.55 * np.sin(2 * math.pi * 2 * f1 * t) +
        0.30 * np.sin(2 * math.pi * 3 * f1 * t) +
        0.18 * np.sin(2 * math.pi * 4 * f1 * t) +
        0.75 * np.sin(2 * math.pi * f2 * t)  # デチューン側
    ).astype(np.float32)

    # クリップ防止の正規化
    wave /= max(np.max(np.abs(wave)), 1e-6)

    # ADSR（減衰中心）
    env = adsr_envelope(n)
    wave *= env

    # さらに「離した後の余韻」を最終部分に入れる（簡易release）
    # （本当はキーアップで個別に処理したいが、簡単版として固定で少しだけ）
    r_len = int(SAMPLE_RATE * RELEASE)
    if r_len > 0 and r_len < n:
        fade = np.linspace(1.0, 0.0, r_len, dtype=np.float32)
        wave[-r_len:] *= fade

    # 音量
    wave *= VOLUME

    # pygame用 int16 に変換（モノラル）
    audio = (wave * 32767.0).astype(np.int16)
    return pygame.mixer.Sound(buffer=audio.tobytes())

def main():
    pygame.init()
    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=512)
    pygame.mixer.init()

    # 画面（キー入力を取るだけ）
    screen = pygame.display.set_mode((640, 240))
    pygame.display.set_caption("Keyboard Piano: a s d f g h j k = Do Re Mi Fa So La Si Do")

    # 音を事前生成（押すたび生成でもいいけど、ここでは軽くする）
    sounds = {}
    for k, (name, freq) in KEY_TO_NOTE.items():
        sounds[k] = (name, piano_like_wave(freq, DURATION))

    font = pygame.font.SysFont(None, 28)
    info_lines = [
        "Press: a s d f g h j k  (Do Re Mi Fa So La Si Do)",
        "ESC or close window to quit.",
    ]

    running = True
    clock = pygame.time.Clock()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                if event.key in sounds:
                    name, snd = sounds[event.key]
                    # 同じ音が重なっても鳴るように毎回 play()
                    snd.play()

        # 表示
        screen.fill((15, 15, 20))
        y = 40
        for line in info_lines:
            surf = font.render(line, True, (230, 230, 230))
            screen.blit(surf, (20, y))
            y += 34

        # 鍵盤対応
        mapping = "a=C4  s=D4  d=E4  f=F4  g=G4  h=A4  j=B4  k=C5"
        surf = font.render(mapping, True, (200, 200, 200))
        screen.blit(surf, (20, 150))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()
