"""Monte la vidéo finale Pac-Man IA — structure échec -> maîtrise (Short 9:16).

  HOOK    l'IA finale dévore le niveau (outcome-first : gros score sur le jeu live)
  BUILD   « je reconstruis Pac-Man » : carte des quatre fantômes et leurs tactiques
  FAIL    modèle « début » : elle fonce dans les fantômes et meurt (l'échec)
  LEARN   pivot data : la courbe du score qui grimpe (carte)
  MASTER  modèle final : super-gomme puis chasse aux fantômes (le payoff émergent)
  CTA     carton de fin (vrais chiffres) + boucle de rewatch

Toutes les cartes sont des OVERLAYS sur le jeu assombri (règle playbook).

    python build.py        # -> runs/final_{tiktok,youtube_shorts}.mp4
"""
from __future__ import annotations

import json
import math
import os
import tempfile

import numpy as np
import pygame
import torch
from stable_baselines3 import DQN

import sys as _sys
_sys.path.insert(0, os.path.expanduser("~/Projets/tiktok-ia-playbook"))
import studio
from studio import music

import env as E
import render as R

RUNS = os.path.join(os.path.dirname(__file__), "runs")
VOICE = os.path.join(RUNS, "voice")
FPS, W, H = R.FPS, R.W_PX, R.H_PX

ORDER = ["hook", "build", "fail", "learn", "master", "mind", "cta"]

CAPTIONS = {
    "hook":  ["Regarde cette IA dévorer Pac-Man", "Personne ne lui a rien appris"],
    "build": ["Avaler toutes les pastilles", "Quatre fantômes la pourchassent",
              "Chacun sa tactique"],
    "fail":  ["Au début, l'IA est nulle", "Elle fonce dans les fantômes",
              "Et meurt en deux secondes"],
    "learn": ["Elle rejoue des milliers de parties", "Chaque mort lui apprend un piège"],
    "master":["Peu à peu, elle domine", "Super-gomme avalée",
              "Elle dévore les fantômes"],
    "mind":  ["Regarde comment elle réfléchit", "Elle note les quatre directions",
              "Puis fonce vers la meilleure"],
    "cta":   ["D'élève maladroite à reine du labyrinthe", "Quel jeu lui donner ensuite ?"],
}


def qvalues(model, obs):
    """Q-valeurs du réseau DQN pour l'observation courante (une par action)."""
    obs_t, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        q = model.q_net(obs_t)
    return q.detach().cpu().numpy()[0]


def lerp_state(prev, cur, t, tp_pac):
    """État intermédiaire (positions fractionnaires) pour un mouvement fluide.
    tp_pac : True si Pac-Man a fait un saut de tunnel (on ne l'interpole pas)."""
    if prev is None:
        return cur
    s = dict(cur)
    if tp_pac:
        s["pac"] = cur["pac"]
    else:
        s["pac"] = (prev["pac"][0] + (cur["pac"][0] - prev["pac"][0]) * t,
                    prev["pac"][1] + (cur["pac"][1] - prev["pac"][1]) * t)
    gs = []
    for pg, cg in zip(prev["ghosts"], cur["ghosts"]):
        if abs(pg[0] - cg[0]) > 1 or abs(pg[1] - cg[1]) > 1:
            gs.append(tuple(cg))
        else:
            gs.append((pg[0] + (cg[0] - pg[0]) * t, pg[1] + (cg[1] - pg[1]) * t))
    s["ghosts"] = gs
    return s


def cur_sub(phrases, start, span, now):
    weights = [max(1, len(p.split())) for p in phrases]
    tw = sum(weights)
    frac = (now - start) / max(1, span)
    acc = 0.0
    for p, w in zip(phrases, weights):
        acc += w / tw
        if frac < acc:
            return p
    return phrases[-1]


class Stream:
    """Gameplay continu d'un modèle : enchaîne des épisodes sur une liste de seeds."""

    def __init__(self, model, seeds, seed0=300):
        self.model = model
        self.seeds, self.si, self.seed = list(seeds) if seeds else None, 0, seed0
        self.env = E.PacmanEnv(seed=7)
        self.score = 0
        self.ghosts_eaten = 0
        self.done = True
        self.last_info = {}

    def _reset(self):
        if self.seeds:
            s = self.seeds[self.si % len(self.seeds)]; self.si += 1
        else:
            s = self.seed; self.seed += 1
        self.obs, _ = self.env.reset(seed=s)
        self.done = False

    def step(self):
        if self.done:
            self._reset()
        a, _ = self.model.predict(self.obs, deterministic=True)
        self.obs, _, term, trunc, info = self.env.step(int(a))
        self.score = self.env.score
        if "eat_ghost" in info.get("events", []):
            self.ghosts_eaten += 1
        self.done = term or trunc
        self.last_info = info
        return self.env.state(), info


def evaluate(model, seeds):
    """Renvoie pour chaque seed (seed, score, won, ghosts_eaten, steps, pellets_eaten)."""
    out = []
    e = E.PacmanEnv(seed=7)
    for s in seeds:
        obs, _ = e.reset(seed=s); done = False; ge = 0; steps = 0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = e.step(int(a)); steps += 1
            if "eat_ghost" in info.get("events", []):
                ge += 1
            done = term or trunc
        eaten = E.N_PELLETS0 - (len(e.pellets) + len(e.powers))
        out.append((s, e.score, bool(info.get("win")), ge, steps, eaten))
    return out


def main():
    final = DQN.load(os.path.join(RUNS, "dqn_pacman"), device="cpu")
    early = DQN.load(os.path.join(RUNS, "dqn_early"), device="cpu")
    curve_meta = json.load(open(os.path.join(RUNS, "curve.json")))
    curve = curve_meta["curve"]
    total_steps = max(1, int(curve_meta.get("steps", 800_000)))

    # paliers d'évolution (nulle -> maîtrise) pour le montage « on la voit apprendre »
    stages_meta = json.load(open(os.path.join(RUNS, "stages.json")))["stages"]
    stage_models = [DQN.load(os.path.join(RUNS, f"stage_{s['i']}"), device="cpu")
                    for s in stages_meta]
    stage_upto = [min(1.0, s["steps"] / total_steps) for s in stages_meta]
    fin_parties, fin_score = stages_meta[-1]["episodes"], stages_meta[-1]["score"]
    hud_final = dict(parties=fin_parties, score=fin_score, curve=curve, upto=1.0)
    hud_early = dict(parties=stages_meta[0]["episodes"], score=stages_meta[0]["score"],
                     curve=curve, upto=stage_upto[0])

    pygame.init()
    surf = pygame.Surface((W, H))
    fonts = R.make_fonts()
    m = studio.Montage(VOICE, size=(W, H), fps=FPS)
    sfx_events = []

    print("scouting…")
    scout = evaluate(final, range(400, 520))
    scout.sort(key=lambda x: x[1], reverse=True)
    best_seed, best_score = scout[0][0], scout[0][1]
    chase_seed = max(scout, key=lambda x: x[3])[0]          # plus de fantômes mangés
    cleared_pct = min(100, round(100 * max(s[5] for s in scout) / E.N_PELLETS0))
    total_ghosts = max(s[3] for s in scout)
    deaths = evaluate(early, range(400, 460))
    deaths.sort(key=lambda x: x[4])                          # morts les plus rapides
    fail_seeds = [d[0] for d in deaths[:6]]
    print(f"best {best_score} (seed {best_seed}) · chase seed {chase_seed} "
          f"· cleared {cleared_pct}% · ghosts {total_ghosts}")

    cap = lambda beat, start, span: cur_sub(CAPTIONS[beat], start, span, m.n)

    def play(model, seeds, target, beat, score=True, label=None,
             overlay=None, banners=True, seed0=300, hud=None, slow=1):
        """Rendu d'un beat. Retours fidèles au jeu : pas de gros bandeau ni de
        masquage des légendes. Fantôme mangé -> son + score volant. Mort -> son +
        animation de disparition de Pac-Man. Niveau fini -> son.

        slow : nombre d'images rendues par pas de jeu (interpolation fluide).
        slow=1 = vitesse réelle ; slow=2 = moitié de vitesse (on regarde jouer)."""
        stream = Stream(model, seeds, seed0=seed0)
        start = m.n; span = max(1, target - start)
        popups = []                                  # [cell, texte, couleur, age, ttl]
        prev = None

        def pop_list():
            return [{"cell": p[0], "text": p[1], "color": p[2],
                     "frac": min(1.0, p[3] / p[4])} for p in popups]

        def tick_popups():
            for p in popups:
                p[3] += 1
            popups[:] = [p for p in popups if p[3] < p[4]]

        while m.n < target:
            st, info = stream.step()
            st["ghost_dir"] = list(stream.env.ghost_dir)
            ev = info.get("events", [])
            sc = stream.score if score else None
            if banners and "eat_ghost" in ev:               # son + « +200 » qui s'envole
                pts = 200 * max(1, stream.env.ghost_chain)
                popups.append([tuple(st["pac"]), f"+{pts}", (130, 224, 255), 0, int(0.6 * FPS)])
                sfx_events.append((m.n / FPS, "ding"))
            tp = prev is not None and (abs(st["pac"][0] - prev["pac"][0]) > 1
                                       or abs(st["pac"][1] - prev["pac"][1]) > 1)
            for k in range(slow):                            # sous-images interpolées
                if m.n >= target:
                    break
                si = lerp_state(prev, st, (k + 1) / slow, tp) if slow > 1 else st
                R.draw(surf, si, fonts, cap(beat, start, span), score=sc, label=label,
                       phase=m.n * 0.6, popups=pop_list(), hud=hud)
                if overlay:
                    overlay((m.n - start) / span)
                m.save(surf)
            tick_popups()
            prev = st

            if banners and info.get("death"):               # animation de mort (~0,7 s)
                sfx_events.append((m.n / FPS, "pop"))
                dur = int(0.7 * FPS)
                for f in range(dur):
                    if m.n >= target:
                        break
                    R.draw(surf, st, fonts, cap(beat, start, span), score=sc, label=label,
                           popups=pop_list(), pac_death=f / dur, hud=hud)
                    if overlay:
                        overlay((m.n - start) / span)
                    m.save(surf); tick_popups()
                prev = None                                 # pas d'interpolation au respawn
            elif banners and info.get("win"):               # niveau fini : juste le son
                sfx_events.append((m.n / FPS, "whistle"))
        return stream

    def evolution(target, beat):
        """Montage par paliers : on REJOUE chaque checkpoint (nulle -> maîtrise),
        avec le grand HUD dont la courbe se remplit et les compteurs défilent.
        On voit le gameplay s'améliorer pour de vrai, palier après palier."""
        start = m.n
        span = max(1, target - start)
        n = len(stage_models)
        sfx_events.append((m.n / FPS, "whoosh"))
        for si, (mdl, meta_s) in enumerate(zip(stage_models, stages_meta)):
            seg_end = start + int(span * (si + 1) / n)
            stream = Stream(mdl, [best_seed + 10 + si], seed0=500 + si * 7)
            hud = dict(parties=meta_s["episodes"], score=meta_s["score"], curve=curve,
                       upto=stage_upto[si], mode="big", palier=(si + 1, n),
                       note=meta_s["note"])
            while m.n < seg_end and m.n < target:
                st, info = stream.step()
                st["ghost_dir"] = list(stream.env.ghost_dir)
                R.draw(surf, st, fonts, cap(beat, start, span), score=stream.score, hud=hud)
                m.save(surf)
                if info.get("death"):                       # mort discrète (son + anim)
                    sfx_events.append((m.n / FPS, "pop"))
                    dur = int(0.5 * FPS)
                    for f in range(dur):
                        if m.n >= seg_end or m.n >= target:
                            break
                        R.draw(surf, st, fonts, cap(beat, start, span),
                               score=stream.score, hud=hud, pac_death=f / dur)
                        m.save(surf)

    def mind(target, beat):
        """Segment « dans la tête de l'IA » : une vraie partie, RALENTIE et fluide
        (interpolation, pas d'accélération), avec le panneau de décision du modèle
        (Q-valeur par direction + le choix). On prend le temps de la regarder jouer."""
        start = m.n
        span = max(1, target - start)
        sfx_events.append((m.n / FPS, "whoosh"))
        stream = Stream(final, [best_seed], seed0=700)
        stream._reset()
        n_in = stream.env.observation_space.shape[0]
        prev = None
        K = 4                                            # 4 images par pas de jeu (~1/4 vitesse)
        while m.n < target:
            q = qvalues(final, stream.obs)
            chosen = int(np.argmax(q))
            st, info = stream.step()
            st["ghost_dir"] = list(stream.env.ghost_dir)
            tp = prev is not None and (abs(st["pac"][0] - prev["pac"][0]) > 1
                                       or abs(st["pac"][1] - prev["pac"][1]) > 1)
            for k in range(K):
                if m.n >= target:
                    break
                si = lerp_state(prev, st, (k + 1) / K, tp)
                R.draw(surf, si, fonts, cap(beat, start, span), score=stream.score,
                       hud=hud_final, phase=m.n * 0.6)
                R.draw_decision(surf, fonts, q, chosen, n_in=n_in)
                R.draw_choice_arrow(surf, si["pac"], chosen)
                m.save(surf)
            prev = st
            if info.get("death"):                        # rare ici : mort discrète puis on repart
                sfx_events.append((m.n / FPS, "pop"))
                dur = int(0.5 * FPS)
                for f in range(dur):
                    if m.n >= target:
                        break
                    R.draw(surf, st, fonts, cap(beat, start, span), score=stream.score,
                           hud=hud_final, pac_death=f / dur)
                    m.save(surf)
                prev = None

    # ---- 1) HOOK outcome-first : gros score sur le jeu live ----
    hook_t = m.seg("hook")
    hook_until = min(hook_t, int(1.6 * FPS))
    play(final, [best_seed], hook_until, "hook", score=True, banners=False, slow=2,
         overlay=lambda f: R.draw_hook_overlay(
             surf, fonts, best_score, "ELLE A MAÎTRISÉ PAC-MAN SEULE",
             "PERSONNE NE LUI A APPRIS",
             pulse=min(1.0, (m.n) / (0.5 * FPS))))
    play(final, [best_seed], hook_t, "hook", score=True, banners=True, hud=hud_final, slow=2)

    # ---- 2) BUILD : carte des quatre fantômes ----
    sfx_events.append((m.n / FPS, "whoosh"))
    play(final, [best_seed + 1], m.n + m.seg("build"), "build", score=False,
         overlay=lambda f: R.draw_roster_card(surf, fonts, reveal=min(1.0, f / 0.7)))

    # ---- 3) FAIL : le modèle « début » meurt vite ----
    sfx_events.append((m.n / FPS, "whoosh"))
    play(early, fail_seeds, m.n + m.seg("fail"), "fail", score=True, label=None,
         hud=hud_early,
         overlay=lambda f: R.draw_label_overlay(
             surf, fonts, "L'IA DÉBUTANTE", "ELLE FONCE DROIT SUR EUX",
             accent=(222, 52, 46)) if f < 0.6 else None)

    # ---- 4) LEARN : montage par paliers, on la voit apprendre (HUD + courbe) ----
    evolution(m.n + m.seg("learn"), "learn")

    # ---- 5) MASTER : super-gomme + chasse aux fantômes (payoff) ----
    sfx_events.append((m.n / FPS, "whoosh"))
    play(final, [chase_seed, best_seed], m.n + m.seg("master"), "master",
         score=True, label="APRÈS DES MILLIERS DE PARTIES", hud=hud_final)

    # ---- 6) MIND : on la regarde jouer, ralenti + choix du modèle ----
    mind(m.n + m.seg("mind"), "mind")

    # ---- 7) CTA : carton de fin + boucle de rewatch ----
    cta_t = m.n + m.seg("cta"); c_start = m.n; c_span = max(1, cta_t - c_start)
    loop_frames = int(0.9 * FPS)
    zc = Stream(final, [best_seed], seed0=420)
    while m.n < cta_t:
        if cta_t - m.n <= loop_frames:                      # bookend = hook qui reboucle
            st, _ = zc.step(); st["ghost_dir"] = list(zc.env.ghost_dir)
            R.draw(surf, st, fonts, "", score=zc.score, hud=hud_final)
            R.draw_hook_overlay(surf, fonts, best_score, "QUEL JEU ENSUITE ?",
                                "DE NULLE À REDOUTABLE",
                                pulse=0.5 + 0.4 * math.sin(m.n * 0.4))
        else:
            prog = min(1.0, (m.n - c_start) / (c_span * 0.75))
            R.draw_end_card(surf, fonts, best_score, fin_parties, total_ghosts, prog=prog)
        m.save(surf)

    print(f"{m.n} frames ≈ {m.n / FPS:.0f}s")

    # ---- audio (voix + musique duckée + sfx) + export multi-plateforme ----
    audio = m.assemble_audio(ORDER, music_make=music.make, sfx=sfx_events)
    meta = dict(
        title="J'ai appris à une IA à jouer Pac-Man. Voici le résultat.",
        description=(
            "J'ai entraîné une intelligence artificielle à jouer Pac-Man, en partant de zéro. "
            "Au début elle est catastrophique : elle fonce droit dans les fantômes et meurt en "
            "deux secondes. Mais elle rejoue des milliers de parties et, mort après mort, elle "
            "retient chaque piège des quatre fantômes. Petit à petit elle domine le labyrinthe, "
            "gobe les super-gommes et dévore les fantômes à son tour. D'élève maladroite à reine "
            "du labyrinthe. Quel jeu devrait-elle apprendre ensuite ? Dis-le en commentaire."),
        hashtags=["pacman", "IA", "intelligenceartificielle", "machinelearning",
                  "reinforcementlearning", "gaming", "retrogaming", "codingtiktok",
                  "jeuvideo", "arcade"],
        hook="Cette intelligence artificielle a appris Pac-Man toute seule, et maintenant elle dévore tout.",
    )
    outs = m.export(["tiktok", "youtube_shorts"], audio, RUNS, name="final", metadata=meta)
    print(f"OK -> {list(outs.values())}")


if __name__ == "__main__":
    main()
