"""Entraînement DQN de l'IA joueuse de Pac-Man, avec checkpoints d'évolution.

On enregistre :
  - runs/stage_0.zip … stage_4.zip : 5 paliers (nulle -> maîtrise) pour le
    montage « on voit l'IA apprendre »,
  - runs/dqn_early.zip  : alias du palier 0 (footage « elle meurt bêtement »),
  - runs/dqn_pacman.zip : alias du palier final (footage « elle maîtrise »),
  - runs/curve.json     : courbe du score moyen au fil de l'entraînement,
  - runs/stages.json    : pour chaque palier {steps, episodes, score, note}.

    python train.py --steps 800000        # ~5-15 min CPU
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import env as E

RUNS = os.path.join(os.path.dirname(__file__), "runs")

# Fractions de l'entraînement où l'on fige un palier. Espacement « log-ish » :
# l'apprentissage est rapide au début, donc on échantillonne tôt pour bien voir
# le passage nulle -> correcte, puis on espace.
STAGE_FRACS = [0.01, 0.06, 0.18, 0.45, 1.0]


def eval_score(model, n=12, seed0=9000):
    """Score moyen de l'agent (politique gloutonne / déterministe)."""
    scores = []
    e = E.PacmanEnv(seed=seed0)
    for k in range(n):
        obs, _ = e.reset(seed=seed0 + k); done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = e.step(int(a))
            done = term or trunc
        scores.append(info.get("score", e.score))
    return float(np.mean(scores))


def note_for(score: float) -> str:
    """Légende honnête d'un palier, dérivée du score moyen réel."""
    if score < 300:
        return "elle meurt en quelques secondes"
    if score < 1200:
        return "elle commence à survivre"
    if score < 3500:
        return "elle esquive déjà les fantômes"
    return "elle domine le labyrinthe"


class Trainer(BaseCallback):
    """Compte les parties (épisodes), évalue régulièrement (courbe) et fige les
    paliers aux pas cibles."""

    def __init__(self, total_steps, every, stage_steps):
        super().__init__()
        self.every, self.last = every, 0
        self.curve = []
        self.episodes = 0
        self.stage_steps = sorted(stage_steps)
        self.stage_i = 0
        self.stages = []

    def _on_step(self):
        dones = self.locals.get("dones")
        if dones is not None:
            self.episodes += int(np.sum(dones))

        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            s = eval_score(self.model, n=8)
            self.curve.append(s)
            print(f"  [{self.num_timesteps:>7d}] score moyen {s:6.0f}  "
                  f"({self.episodes} parties)")

        while self.stage_i < len(self.stage_steps) and \
                self.num_timesteps >= self.stage_steps[self.stage_i]:
            self._save_stage(self.stage_i)
            self.stage_i += 1
        return True

    def _save_stage(self, i):
        s = eval_score(self.model, n=12)
        path = os.path.join(RUNS, f"stage_{i}.zip")
        self.model.save(path[:-4])
        rec = dict(i=i, steps=int(self.num_timesteps), episodes=int(self.episodes),
                   score=round(s, 1), note=note_for(s))
        self.stages.append(rec)
        print(f"  ★ palier {i} figé : {rec['episodes']} parties, "
              f"score {rec['score']:.0f} — « {rec['note']} »")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)

    env = E.PacmanEnv(seed=args.seed)
    model = DQN(
        "MlpPolicy", env, verbose=0, seed=args.seed, device="cpu",
        learning_rate=1e-3, buffer_size=120_000, learning_starts=5_000,
        batch_size=128, gamma=0.99, train_freq=4, gradient_steps=1,
        target_update_interval=2_000, exploration_fraction=0.25,
        exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[256, 256]),
    )

    stage_steps = [max(1, int(args.steps * f)) for f in STAGE_FRACS]
    cb = Trainer(args.steps, every=max(10_000, args.steps // 40), stage_steps=stage_steps)
    model.learn(total_timesteps=args.steps, progress_bar=False, callback=cb)
    model.save(os.path.join(RUNS, "dqn_pacman"))

    # alias rétro-compatibles : early = 1er palier, final = dernier palier
    n_stage = len(cb.stages)
    if n_stage:
        DQN.load(os.path.join(RUNS, f"stage_0"), device="cpu").save(
            os.path.join(RUNS, "dqn_early"))

    final = eval_score(model, n=20)
    json.dump({"curve": cb.curve, "final": final, "steps": args.steps,
               "episodes": cb.episodes},
              open(os.path.join(RUNS, "curve.json"), "w"))
    json.dump({"stages": cb.stages, "total_episodes": int(cb.episodes)},
              open(os.path.join(RUNS, "stages.json"), "w"))
    print(f"FINAL : score moyen {final:.0f} · {cb.episodes} parties · "
          f"{n_stage} paliers · courbe {len(cb.curve)} points -> {RUNS}/")


if __name__ == "__main__":
    main()
