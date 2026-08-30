"""Rendu vidéo Pac-Man IA (9:16) — identité arcade néon, lisible en Short.

Labyrinthe bleu électrique, gommes chaudes, héros jaune à bouche animée, quatre
fantômes colorés (bleus quand effrayés). HUD score type borne d'arcade + cartes
graphiques (présentation des fantômes, courbe d'apprentissage, carton de fin).
Toutes les cartes sont des OVERLAYS sur le jeu assombri (règle playbook).

    python render.py --smoke        # agent glouton scripté : valide le rendu
    python render.py --random       # agent aléatoire : test brut de l'environnement
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile

import numpy as np
import pygame
import pygame.gfxdraw as gfx

import env as E

import sys as _sys
_sys.path.insert(0, os.path.expanduser("~/Projets/videos/tiktok-ia-playbook"))
from studio import overlays as O, scene          # moteur d'habillage partagé

W_PX, H_PX, FPS = 1080, 1920, 30

# --- géométrie de la grille ---
CELL = 54
GRID_W, GRID_H = E.W * CELL, E.H * CELL
X0 = (W_PX - GRID_W) // 2
Y0 = 360                                          # place au scorebug en haut

# --- palette arcade ---
BG = (4, 4, 12)
WALL = (28, 44, 214)                              # bleu Pac-Man
WALL_HI = (90, 120, 255)
DOORC = (240, 160, 200)
PELLET = (255, 224, 168)
POWERC = (255, 236, 200)
PAC = (255, 224, 40)
FRIGHT = (40, 70, 230)
FRIGHT_END = (236, 236, 255)
LINE = (228, 238, 232)
GOLD = (250, 210, 70)
PANEL = (10, 12, 22)

IMPACT = "/System/Library/Fonts/Supplemental/Impact.ttf"
ARIALB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
PRESS = "/System/Library/Fonts/Menlo.ttc"         # mono « arcade »


def make_fonts():
    imp = lambda s: pygame.font.Font(IMPACT, s)
    ari = lambda s: pygame.font.Font(ARIALB, s)
    mon = lambda s: pygame.font.Font(PRESS, s)
    return {"score": mon(58), "cap": ari(50), "name": ari(30), "huge": imp(170),
            "title": imp(120), "title_vs": imp(72), "small": ari(38), "tiny": ari(28),
            "stat": imp(64), "label": ari(34), "chip": ari(26), "mono": mon(34)}


def to_screen(r, c):
    # int() pour accepter des positions fractionnaires (interpolation fluide)
    return int(X0 + c * CELL + CELL // 2), int(Y0 + r * CELL + CELL // 2)


_round_rect = O.round_rect
_text_shadow = O.text_shadow


# ---------------------------------------------------------------- labyrinthe
def draw_maze(surf, st):
    surf.fill(BG)
    # murs : tuiles bleues arrondies avec liseré clair
    for r in range(E.H):
        for c in range(E.W):
            if E.WALLS[r, c]:
                x, y = X0 + c * CELL, Y0 + r * CELL
                _round_rect(surf, (x + 5, y + 5, CELL - 10, CELL - 10), WALL, radius=10)
                _round_rect(surf, (x + 5, y + 5, CELL - 10, CELL - 10), WALL_HI, radius=10, width=3)
            elif E.DOOR[r, c]:
                x, y = X0 + c * CELL, Y0 + r * CELL
                pygame.draw.rect(surf, DOORC, (x + 6, y + CELL // 2 - 4, CELL - 12, 8), border_radius=4)
    # gommes
    for (r, c) in st["pellets"]:
        cx, cy = to_screen(r, c)
        gfx.filled_circle(surf, cx, cy, 5, PELLET)
        gfx.aacircle(surf, cx, cy, 5, PELLET)
    # super-gommes pulsées
    pr = 9 + int(3 * (0.5 + 0.5 * math.sin(st["steps"] * 0.4)))
    for (r, c) in st["powers"]:
        cx, cy = to_screen(r, c)
        glow = pygame.Surface((pr * 4, pr * 4), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*POWERC, 60), (pr * 2, pr * 2), pr * 2)
        surf.blit(glow, (cx - pr * 2, cy - pr * 2))
        gfx.filled_circle(surf, cx, cy, pr, POWERC)
        gfx.aacircle(surf, cx, cy, pr, POWERC)
    scene.cinematic(surf)


# ---------------------------------------------------------------- Pac-Man
_BASE_ANGLE = {E.RIGHT: 0, E.UP: 90, E.LEFT: 180, E.DOWN: 270}


def _pac_shape(surf, cx, cy, r, base, half, eye=True, glow=True):
    """Dessine Pac-Man : disque jaune + bouche (secteur découpé) orientée."""
    if r <= 1:
        return
    if glow:
        g = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
        pygame.draw.circle(g, (*PAC, 45), (r * 2, r * 2), r * 2)
        surf.blit(g, (cx - r * 2, cy - r * 2))
    gfx.filled_circle(surf, cx, cy, r, PAC)
    gfx.aacircle(surf, cx, cy, r, PAC)
    if half > 1:
        pts = [(cx, cy)]
        for a in np.linspace(base - half, base + half, 16):
            rad = math.radians(a)
            pts.append((cx + (r + 2) * math.cos(rad), cy - (r + 2) * math.sin(rad)))
        pygame.draw.polygon(surf, BG, pts)
    if eye:
        er = max(2, r // 7)
        ang = math.radians(base + 62)
        ex, ey = cx + r * 0.35 * math.cos(ang), cy - r * 0.45
        gfx.filled_circle(surf, int(ex), int(ey), er, BG)


def draw_pacman(surf, cell, direction, phase):
    cx, cy = to_screen(*cell)
    r = CELL // 2 - 4
    base = _BASE_ANGLE[direction]
    half = 8 + 30 * (0.5 + 0.5 * math.sin(phase))     # ouverture animée
    _pac_shape(surf, cx, cy, r, base, half)


def draw_pacman_death(surf, cell, direction, t):
    """Animation de mort fidèle à l'arcade : la bouche s'ouvre en grand
    puis Pac-Man rétrécit jusqu'à disparaître (t de 0 à 1). Pas de texte."""
    cx, cy = to_screen(*cell)
    r0 = CELL // 2 - 4
    base = _BASE_ANGLE[direction]
    if t < 0.45:                                      # la bouche s'ouvre à fond
        half = 8 + (172 - 8) * (t / 0.45)
        r = r0
    else:                                             # puis le disque se réduit
        half = 174
        r = int(r0 * (1 - (t - 0.45) / 0.55))
    _pac_shape(surf, cx, cy, r, base, half, eye=False)


def draw_score_popup(surf, fonts, cell, text, color, frac, stack=0):
    """Petit score qui s'envole et s'estompe (fantôme mangé), façon arcade.
    stack : décalage vertical quand plusieurs scores tombent au même endroit
    (combo), pour qu'ils s'empilent au lieu de se chevaucher.
    Renvoie le rect occupé pour détecter les chevauchements voisins."""
    cx, cy = to_screen(*cell)
    a = max(0, int(255 * (1 - frac)))
    dy = int(-30 * frac) - stack * 30
    t = fonts["chip"].render(text, True, color)
    t.set_alpha(a)
    x, y = cx - t.get_width() // 2, cy - 18 + dy
    surf.blit(t, (x, y))
    return pygame.Rect(x, y, t.get_width(), t.get_height())


# ---------------------------------------------------------------- fantômes
def draw_ghost(surf, cell, color, direction, frightened=0):
    cx, cy = to_screen(*cell)
    r = CELL // 2 - 5
    body = color
    if frightened:
        body = FRIGHT_END if frightened < 6 and (frightened // 2) % 2 == 0 else FRIGHT
    surf_g = pygame.Surface((r * 2 + 2, r * 2 + 4), pygame.SRCALPHA)
    ox, oy = r + 1, r + 1
    pygame.draw.circle(surf_g, body, (ox, oy), r)                  # tête ronde
    pygame.draw.rect(surf_g, body, (ox - r, oy, r * 2, r))         # corps
    # bas ondulé (3 vagues)
    foot = r * 2 // 3
    for k in range(3):
        fx = ox - r + k * foot + foot // 2
        pygame.draw.circle(surf_g, body, (int(fx), oy + r), foot // 2)
    surf.blit(surf_g, (cx - ox, cy - oy - 2))
    # yeux
    if frightened:
        for ex in (-r // 2, r // 2):                               # yeux + bouche zigzag
            gfx.filled_circle(surf, cx + ex, cy - 2, 4, (240, 240, 255))
        ys = cy + r // 2
        pts = [(cx - r // 2, ys), (cx - r // 6, ys - 5), (cx + r // 6, ys),
               (cx + r // 2, ys - 5)]
        pygame.draw.lines(surf, (240, 240, 255), False, pts, 2)
    else:
        dr, dc = E.DIRS[direction]
        for ex in (-r // 2, r // 2):
            gfx.filled_circle(surf, cx + ex, cy - 2, 7, (245, 245, 255))
            gfx.filled_circle(surf, cx + ex + dc * 3, cy - 2 + dr * 3, 4, (30, 30, 120))


# ---------------------------------------------------------------- scorebug
def draw_scorebug(surf, fonts, score, label=None, lives=None):
    bw, bh = 620, 92
    bx, by = W_PX // 2 - bw // 2, 240
    panel = pygame.Surface((bw, bh), pygame.SRCALPHA)
    _round_rect(panel, (0, 0, bw, bh), (*PANEL, 235), radius=16)
    _round_rect(panel, (0, 0, bw, bh), (*GOLD, 120), radius=16, width=2)
    surf.blit(panel, (bx, by))
    s = fonts["small"].render("SCORE", True, (170, 185, 200))
    surf.blit(s, (bx + 28, by + bh // 2 - s.get_height() // 2))
    v = fonts["score"].render(f"{score:>6d}", True, LINE)
    surf.blit(v, (bx + bw - v.get_width() - 26, by + bh // 2 - v.get_height() // 2))
    if label:
        t = fonts["chip"].render(label, True, (12, 14, 20))
        pw = t.get_width() + 26
        _round_rect(surf, (W_PX // 2 - pw // 2, by + bh + 8, pw, 36), GOLD, radius=9)
        surf.blit(t, (W_PX // 2 - pw // 2 + 13, by + bh + 14))


def draw_subtitle(surf, fonts, text, accent=GOLD):
    if not text:
        return
    font = fonts["cap"]
    maxw = W_PX - 200
    lines, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        if not cur or font.size(cand)[0] <= maxw:
            cur = cand
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    lines = lines[:2]
    rends = [font.render(l, True, LINE) for l in lines]
    bw = max(r.get_width() for r in rends) + 80
    lh = rends[0].get_height() + 4
    bh = lh * len(rends) + 26
    bx, by = W_PX // 2 - bw // 2, H_PX - 150 - bh
    bar = pygame.Surface((bw, bh), pygame.SRCALPHA)
    _round_rect(bar, (0, 0, bw, bh), (*PANEL, 238), radius=14)
    pygame.draw.rect(bar, accent, (0, 0, 12, bh),
                     border_top_left_radius=14, border_bottom_left_radius=14)
    surf.blit(bar, (bx, by))
    y = by + 13
    for r in rends:
        surf.blit(r, (W_PX // 2 - r.get_width() // 2, y)); y += lh


# ---------------------------------------------------------------- scène complète
def draw(surf, st, fonts, caption="", score=None, label=None, phase=0,
         flash=None, banner=None, popups=None, pac_death=None, hud=None):
    draw_maze(surf, st)
    gdir = st.get("ghost_dir", [E.UP] * 4)
    for i, g in enumerate(st["ghosts"]):
        if st["ghost_respawn"][i] > 0 and st["ghost_respawn"][i] % 2 == 0:
            continue                                # clignote pendant le respawn
        fr = st["fright"] if st["fright"] > 0 else 0
        draw_ghost(surf, g, E.GHOST_COLORS[i], gdir[i], fr)
    if pac_death is not None:                       # animation de mort (sans texte)
        draw_pacman_death(surf, st["pac"], st["pac_dir"], pac_death)
    else:
        draw_pacman(surf, st["pac"], st["pac_dir"], phase)
    _placed = []                                    # scores volants (fantôme mangé)
    for p in (popups or []):                        # empilés si chevauchement (combo)
        stack = 0
        while True:                                 # monte tant que ça déborde sur un voisin
            cx, cy = to_screen(*p["cell"])
            probe = pygame.Rect(cx - 40, cy - 18 - int(30 * p["frac"]) - stack * 30, 80, 26)
            if not any(probe.colliderect(r.inflate(8, 6)) for r in _placed):
                break
            stack += 1
        _placed.append(draw_score_popup(surf, fonts, p["cell"], p["text"],
                                        p["color"], p["frac"], stack))
    if score is not None:
        draw_scorebug(surf, fonts, score, label)
    if flash:                                       # (conservé pour le smoke test)
        fl = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA); fl.fill(flash); surf.blit(fl, (0, 0))
    if banner:
        O.banner(surf, fonts["huge"], banner[0], banner[1], GOLD)
    if hud:                                         # données d'apprentissage en direct
        draw_hud(surf, fonts, **hud)
    draw_subtitle(surf, fonts, caption)


# ============================================================ CARTES GRAPHIQUES
def _veil(surf, alpha=170):
    O.veil(surf, alpha=alpha)


def _kicker(surf, fonts, x, y, text, color):
    t = fonts["chip"].render(text, True, (10, 12, 16))
    pw = t.get_width() + 28
    _round_rect(surf, (x, y, pw, 40), color, radius=8)
    surf.blit(t, (x + 14, y + 6))
    return pw


# ---------------------------------------------------------------- HUD apprentissage
def _fmt(n):
    """123456 -> '123 456' (séparateur fin de milliers)."""
    return f"{int(n):,}".replace(",", " ")


def _fit(font, text, color, maxw):
    """Rend un texte, réduit s'il dépasse maxw (évite qu'un titre touche les bords)."""
    t = font.render(text, True, color)
    if t.get_width() > maxw:
        s = maxw / t.get_width()
        t = pygame.transform.smoothscale(
            t, (int(t.get_width() * s), int(t.get_height() * s)))
    return t


def _spark(surf, curve, rect, upto=1.0, width=4, dot_r=6, ghost=False):
    """Mini courbe d'apprentissage qui se remplit de gauche à droite (upto∈[0,1]).
    ghost=True : trace en plus toute la trajectoire en estompé (on voit où elle
    va, et le cadre n'a pas l'air à moitié vide tant que upto < 1)."""
    if not curve or len(curve) < 2:
        return
    x, y, w, h = rect
    full = np.asarray(curve, float)
    lo, hi = float(np.min(full)), float(np.max(full)) + 1e-6
    allpts = []
    for i in range(len(full)):
        px = x + w * i / (len(full) - 1)
        py = y + h - h * (full[i] - lo) / (hi - lo)
        allpts.append((int(px), int(py)))
    if ghost and len(allpts) >= 2:                  # trajectoire complète, estompée
        gs = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        pygame.draw.lines(gs, (*PAC, 55), False, allpts, max(2, width - 2))
        surf.blit(gs, (0, 0))
    n = max(2, int(round(len(full) * max(0.0, min(1.0, upto)))))
    pts = allpts[:n]
    if len(pts) >= 2:
        pygame.draw.lines(surf, PAC, False, pts, width)
        gfx.filled_circle(surf, pts[-1][0], pts[-1][1], dot_r, GOLD)
        gfx.aacircle(surf, pts[-1][0], pts[-1][1], dot_r, GOLD)


def draw_hud(surf, fonts, parties, score, curve, upto=1.0, mode="small",
             palier=None, note=None):
    """Données d'apprentissage à l'écran. mode='small' = coin permanent ;
    mode='big' = panneau de la section paliers (courbe + compteurs + légende)."""
    if mode == "big":
        _veil(surf, alpha=90)
        px, py, pw, ph = 60, 1095, W_PX - 120, 396
        _round_rect(surf, (px, py, pw, ph), (*PANEL, 244), radius=20)
        _round_rect(surf, (px, py, pw, ph), (*GOLD, 110), radius=20, width=2)
        _kicker(surf, fonts, px + 26, py + 22, "L'IA APPREND EN DIRECT", GOLD)
        if palier:
            pt = fonts["label"].render(f"PALIER {palier[0]}/{palier[1]}", True, LINE)
            surf.blit(pt, (px + pw - pt.get_width() - 26, py + 26))
        bx, by, bw, bh = px + 28, py + 80, 432, 250
        _round_rect(surf, (bx, by, bw, bh), (*BG, 180), radius=12)
        _round_rect(surf, (bx, by, bw, bh), (*GOLD, 70), radius=12, width=1)
        _spark(surf, curve, (bx + 20, by + 20, bw - 40, bh - 40), upto, width=5,
               dot_r=8, ghost=True)
        if note:
            nt = fonts["small"].render(f"« {note} »", True, GOLD)
            surf.blit(nt, (bx, by + bh + 12))
        rx = bx + bw + 34
        v1 = fonts["stat"].render(_fmt(parties), True, LINE)
        surf.blit(v1, (rx, py + 86))
        surf.blit(fonts["small"].render("PARTIES JOUÉES", True, (175, 195, 210)),
                  (rx, py + 86 + v1.get_height() + 4))
        v2 = fonts["stat"].render(_fmt(score), True, PAC)
        surf.blit(v2, (rx, py + 208))
        surf.blit(fonts["small"].render("SCORE MOYEN", True, (175, 195, 210)),
                  (rx, py + 208 + v2.get_height() + 4))
        return

    # --- HUD compact permanent (coin gauche, sous la zone des labels) ---
    px, py, pw, ph = 34, 560, 320, 176
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    _round_rect(panel, (0, 0, pw, ph), (*PANEL, 214), radius=16)
    _round_rect(panel, (0, 0, pw, ph), (*GOLD, 95), radius=16, width=2)
    surf.blit(panel, (px, py))
    _spark(surf, curve, (px + 18, py + 16, pw - 36, 72), upto, width=3, dot_r=5)
    a = fonts["mono"].render(_fmt(parties), True, LINE)
    surf.blit(a, (px + 18, py + 100))
    surf.blit(fonts["tiny"].render("parties", True, (160, 180, 200)),
              (px + 18, py + 100 + a.get_height() - 2))
    b = fonts["mono"].render(_fmt(score), True, PAC)
    surf.blit(b, (px + pw - 18 - b.get_width(), py + 100))
    surf.blit(fonts["tiny"].render("score", True, (160, 180, 200)),
              (px + pw - 18 - fonts["tiny"].size("score")[0], py + 100 + b.get_height() - 2))


# ------------------------------------------------- décision du modèle (DQN)
_ARROW_ROWS = [(E.UP, "haut"), (E.LEFT, "gauche"),
               (E.RIGHT, "droite"), (E.DOWN, "bas")]


def _arrow(surf, cx, cy, act, color, size=13):
    """Petit triangle plein pointant dans la direction `act`."""
    dr, dc = E.DIRS[act]
    vx, vy, hx, hy = dc, dr, -dr, dc            # axe + perpendiculaire (y vers le bas)
    tip = (cx + vx * size, cy + vy * size)
    b1 = (cx - vx * size + hx * size * 0.72, cy - vy * size + hy * size * 0.72)
    b2 = (cx - vx * size - hx * size * 0.72, cy - vy * size - hy * size * 0.72)
    pygame.draw.polygon(surf, color, [tip, b1, b2])


def draw_decision(surf, fonts, q, chosen, n_in=27):
    """Panneau « dans la tête de l'IA » : barre par direction (Q-valeur),
    la direction choisie (argmax) est mise en avant. Montre le choix du modèle."""
    q = np.asarray(q, float)
    lo, hi = float(q.min()), float(q.max()) + 1e-6
    pw, ph = 374, 300
    px, py = W_PX - 34 - pw, 560
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    _round_rect(panel, (0, 0, pw, ph), (*PANEL, 224), radius=16)
    _round_rect(panel, (0, 0, pw, ph), (*GOLD, 95), radius=16, width=2)
    surf.blit(panel, (px, py))
    surf.blit(fonts["chip"].render("DANS LA TÊTE DE L'IA", True, GOLD), (px + 18, py + 14))
    surf.blit(fonts["tiny"].render("réseau de neurones · DQN", True, (170, 185, 200)),
              (px + 18, py + 46))
    y0, rh = py + 90, 44
    bx = px + 70
    bw_full = pw - (bx - px) - 24
    for i, (act, _name) in enumerate(_ARROW_ROWS):
        yy = y0 + i * rh
        sel = (act == chosen)
        col = PAC if sel else (120, 135, 150)
        _arrow(surf, px + 40, yy + 14, act, col, size=12)
        frac = (q[act] - lo) / (hi - lo)
        _round_rect(surf, (bx, yy + 4, bw_full, 22), (*BG, 200), radius=7)
        _round_rect(surf, (bx, yy + 4, max(6, int(bw_full * frac)), 22), col, radius=7)
        if sel:
            ch = fonts["tiny"].render("choix", True, (12, 14, 20))
            cw = ch.get_width() + 16
            _round_rect(surf, (bx + bw_full - cw, yy - 2, cw, 26), PAC, radius=7)
            surf.blit(ch, (bx + bw_full - cw + 8, yy + 1))
    surf.blit(fonts["tiny"].render(f"{n_in} capteurs  →  4 directions", True, (150, 165, 180)),
              (px + 18, py + ph - 34))


def draw_choice_arrow(surf, pac_cell, chosen):
    """Chevron lumineux devant Pac-Man, dans la direction choisie par le modèle."""
    cx, cy = to_screen(*pac_cell)
    dr, dc = E.DIRS[chosen]
    ax, ay = cx + dc * 44, cy + dr * 44
    glow = pygame.Surface((48, 48), pygame.SRCALPHA)
    pygame.draw.circle(glow, (*GOLD, 70), (24, 24), 22)
    surf.blit(glow, (ax - 24, ay - 24))
    _arrow(surf, ax, ay, chosen, GOLD, size=13)


def draw_hook_overlay(surf, fonts, big, sub, kicker, pulse=1.0):
    """Hook outcome-first : grand chiffre/mot sur le jeu (ex. score record)."""
    _veil(surf, alpha=160)
    cx = W_PX // 2
    k = fonts["label"].render(kicker, True, GOLD)
    surf.blit(k, (cx - k.get_width() // 2, int(0.20 * H_PX)))
    base = fonts["huge"].render(str(big), True, PAC)
    sc = 1.0 + 0.12 * max(0.0, min(1.0, pulse))
    z = pygame.transform.smoothscale(base, (int(base.get_width() * sc), int(base.get_height() * sc)))
    zy = int(0.30 * H_PX)
    surf.blit(z, (cx - z.get_width() // 2, zy))
    s = _fit(fonts["title_vs"], sub, LINE, int(W_PX * 0.92))
    surf.blit(s, (cx - s.get_width() // 2, zy + z.get_height() + 6))


def draw_roster_card(surf, fonts, reveal=1.0):
    """ACTE 1 — les 4 fantômes et leur vraie personnalité (révélation en cascade)."""
    _veil(surf, alpha=180)
    reveal = max(0.0, min(1.0, reveal))
    cx = W_PX // 2
    _kicker(surf, fonts, cx - 195, 300, "LES GARDIENS DU LABYRINTHE", GOLD)
    h = _fit(fonts["title_vs"], "QUATRE FANTÔMES, QUATRE TACTIQUES", LINE,
             int(W_PX * 0.92))
    surf.blit(h, (cx - h.get_width() // 2, 360))
    rows = [("BLINKY", "il fonce droit sur toi", 0.0),
            ("PINKY", "il te tend une embuscade", 0.25),
            ("INKY", "il te prend à revers", 0.5),
            ("CLYDE", "il attaque puis se défile", 0.75)]
    for i, (nom, desc, t0) in enumerate(rows):
        rp = max(0.0, min(1.0, (reveal - t0) / 0.3))
        if rp <= 0.02:
            continue
        y = 480 + i * 150
        a = int(255 * rp)
        row = pygame.Surface((760, 120), pygame.SRCALPHA)
        _round_rect(row, (0, 0, 760, 120), (*PANEL, 240), radius=16)
        _round_rect(row, (0, 0, 760, 120), (*E.GHOST_COLORS[i], 200), radius=16, width=3)
        row.set_alpha(a)
        surf.blit(row, (cx - 380, y))
        # pastille fantôme miniature
        gx, gy = cx - 300, y + 60
        gfx.filled_circle(surf, gx, gy, 32, E.GHOST_COLORS[i])
        gfx.aacircle(surf, gx, gy, 32, (255, 255, 255))
        for ex in (-12, 12):
            gfx.filled_circle(surf, gx + ex, gy - 4, 9, (245, 245, 255))
            gfx.filled_circle(surf, gx + ex, gy - 4, 4, (30, 30, 120))
        nm = fonts["name"].render(nom, True, E.GHOST_COLORS[i])
        surf.blit(nm, (cx - 230, y + 28))
        ds = fonts["small"].render(desc, True, (210, 220, 230))
        surf.blit(ds, (cx - 230, y + 64))


def draw_curve_card(surf, fonts, curve, x_label="entraînement", prog=1.0):
    """PIVOT data — courbe d'apprentissage (score moyen qui grimpe)."""
    _veil(surf, alpha=175)
    prog = max(0.0, min(1.0, prog))
    cx = W_PX // 2
    _kicker(surf, fonts, cx - 150, 360, "L'IA APPREND", GOLD)
    h = fonts["title_vs"].render("ELLE RETIENT TOUT", True, LINE)
    surf.blit(h, (cx - h.get_width() // 2, 420))
    gx, gy, gw, gh = cx - 380, 560, 760, 560
    _round_rect(surf, (gx, gy, gw, gh), (*PANEL, 235), radius=18)
    _round_rect(surf, (gx, gy, gw, gh), (*GOLD, 90), radius=18, width=2)
    if len(curve) >= 2:
        cur = np.asarray(curve, float)
        n_show = max(2, int(len(cur) * prog))
        cur = cur[:n_show]
        lo, hi = float(np.min(curve)), float(np.max(curve)) + 1e-6
        pts = []
        for i, v in enumerate(cur):
            px = gx + 30 + (gw - 60) * i / (len(curve) - 1)
            py = gy + gh - 40 - (gh - 80) * (v - lo) / (hi - lo)
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.lines(surf, PAC, False, pts, 5)
            gfx.filled_circle(surf, int(pts[-1][0]), int(pts[-1][1]), 8, GOLD)
        last = fonts["stat"].render(f"{int(cur[-1])}", True, GOLD)
        surf.blit(last, (gx + gw - last.get_width() - 30, gy + 24))
    xl = fonts["small"].render(x_label, True, (175, 195, 210))
    surf.blit(xl, (cx - xl.get_width() // 2, gy + gh + 18))


def draw_label_overlay(surf, fonts, kicker, line, accent=GOLD):
    """Bandeau de contexte centré (ex. « ELLE FONCE DANS LES FANTÔMES »).
    Placé en haut de l'écran pour ne pas chevaucher le sous-titre burné du bas."""
    cx = W_PX // 2
    k = fonts["label"].render(kicker, True, accent)
    surf.blit(k, (cx - k.get_width() // 2, int(0.215 * H_PX)))
    t = fonts["title_vs"].render(line, True, LINE)
    if t.get_width() > W_PX - 80:
        t = pygame.font.Font(IMPACT, 56).render(line, True, LINE)
    y = int(0.25 * H_PX)
    pw, ph = t.get_width() + 56, t.get_height() + 28
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    _round_rect(panel, (0, 0, pw, ph), (*PANEL, 235), radius=14)
    _round_rect(panel, (0, 0, pw, ph), (*accent, 170), radius=14, width=2)
    surf.blit(panel, (cx - pw // 2, y))
    surf.blit(t, (cx - t.get_width() // 2, y + 14))


def draw_end_card(surf, fonts, best_score, parties, ghosts_eaten, prog=1.0):
    surf.fill(BG)
    scene.cinematic(surf)
    prog = max(0.0, min(1.0, prog))
    cx = W_PX // 2
    _kicker(surf, fonts, cx - 120, 230, "PAC-MAN MAÎTRISÉ", GOLD)
    bw, bh, by = 760, 220, 310
    _round_rect(surf, (cx - bw // 2, by, bw, bh), (*PANEL, 255), radius=20)
    _round_rect(surf, (cx - bw // 2, by, bw, bh), (*GOLD, 110), radius=20, width=2)
    sc = fonts["huge"].render(str(best_score), True, PAC)
    surf.blit(sc, (cx - sc.get_width() // 2, by + bh // 2 - sc.get_height() // 2))
    lab = fonts["small"].render("le meilleur score de l'IA", True, (210, 220, 230))
    surf.blit(lab, (cx - lab.get_width() // 2, by + bh + 20))
    if prog > 0.4:
        rows = [("PARTIES POUR APPRENDRE", _fmt(parties)),
                ("FANTÔMES DÉVORÉS", f"{ghosts_eaten}")]
        yy = 640
        for label, val in rows:
            l = fonts["small"].render(label, True, (175, 195, 210))
            surf.blit(l, (cx - l.get_width() // 2, yy))
            v = fonts["stat"].render(val, True, LINE)
            surf.blit(v, (cx - v.get_width() // 2, yy + 46)); yy += 150
    if prog > 0.7:
        q = _fit(fonts["title_vs"], "DE NULLE À REDOUTABLE", GOLD, int(W_PX * 0.92))
        surf.blit(q, (cx - q.get_width() // 2, 1010))
        q2 = fonts["small"].render("quel jeu lui donner ensuite ? dis-le en commentaire", True, LINE)
        surf.blit(q2, (cx - q2.get_width() // 2, 1110))


# ============================================================ agent glouton (smoke)
def greedy_action(env):
    """Heuristique : aller vers la gomme la plus proche, fuir un fantôme adjacent."""
    pr, pc = env.pac
    danger = set()
    for i, g in enumerate(env.ghosts):
        if env.fright == 0 and env.ghost_respawn[i] == 0:
            if abs(g[0] - pr) + abs(g[1] - pc) <= 2:
                danger.add((g[0], g[1]))
    targets = env.pellets | env.powers
    if not targets:
        return env.action_space.sample()
    arr = np.array(list(targets))
    tgt = arr[np.abs(arr - np.array([pr, pc])).sum(1).argmin()]
    best, best_score = None, -1e9
    for a, (dr, dc) in E.DIRS.items():
        nb = (pr + dr, pc + dc)
        if not E._open(nb):
            continue
        s = -(abs(nb[0] - tgt[0]) + abs(nb[1] - tgt[1]))
        if nb in danger:
            s -= 50
        for i, g in enumerate(env.ghosts):
            if env.fright == 0 and env.ghost_respawn[i] == 0:
                s -= max(0, 4 - (abs(nb[0] - g[0]) + abs(nb[1] - g[1]))) * 6
        if s > best_score:
            best_score, best = s, a
    return best if best is not None else env.action_space.sample()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "runs", "smoke.mp4"))
    args = ap.parse_args()

    pygame.init()
    surf = pygame.Surface((W_PX, H_PX))
    fonts = make_fonts()
    env = E.PacmanEnv(seed=7)

    with tempfile.TemporaryDirectory() as tmp:
        n = 0

        def save():
            nonlocal n
            pygame.image.save(surf, os.path.join(tmp, f"{n:05d}.png")); n += 1

        for ep in range(args.episodes):
            obs, _ = env.reset(seed=20 + ep); done = False
            while not done:
                a = env.action_space.sample() if args.random else greedy_action(env)
                obs, r, term, trunc, info = env.step(a)
                st = env.state(); st["ghost_dir"] = list(env.ghost_dir)
                cap = "SMOKE TEST · PAC-MAN IA"
                ban = None; fl = None
                if "eat_ghost" in info["events"]:
                    ban = ("MIAM", GOLD); fl = (*GOLD, 90)
                if info.get("win"):
                    ban = ("NIVEAU !", PAC); fl = (255, 255, 255, 150)
                if info.get("death"):
                    ban = ("PERDU", (222, 52, 46)); fl = (255, 60, 60, 120)
                draw(surf, st, fonts, cap, score=st["score"], label=f"ÉPISODE {ep+1}",
                     phase=n * 0.6, flash=fl, banner=ban)
                save()
                if info.get("death") or info.get("win"):
                    for f in range(12):
                        draw(surf, st, fonts, cap, score=st["score"], label=f"ÉPISODE {ep+1}",
                             phase=n * 0.6, banner=ban)
                        save()
                done = term or trunc
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"),
                        "-vf", "scale=in_range=full:out_range=tv,format=yuv420p",
                        "-c:v", "libx264", "-crf", "20", "-preset", "slow",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        "-movflags", "+faststart", out], check=True)
        print(f"Saved {out}  ({n} frames ≈ {n / FPS:.0f}s)")


if __name__ == "__main__":
    main()
