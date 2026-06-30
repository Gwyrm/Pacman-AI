# Pac-Man AI — une IA apprend à jouer Pac-Man

Un agent **DQN** (Deep Q-Network) apprend Pac-Man **en partant de zéro**.
Au début il fonce droit dans les fantômes et meurt en deux secondes ; après des
milliers de parties, il domine le labyrinthe, gobe les super-gommes et dévore
les fantômes à son tour. Le tout filmé pour une vidéo verticale (TikTok /
YouTube Shorts) de la série **« IA × jeu vidéo »**.

![poster](runs/poster.png)

## Ce qu'il y a dedans

- **`env.py`** — un Pac-Man maison (Gymnasium) : labyrinthe, pastilles,
  super-gommes, et **quatre fantômes aux personnalités classiques** (poursuite,
  embuscade, patrouille, aléatoire). Observation = 27 capteurs, 4 actions.
- **`train.py`** — entraîne le DQN (Stable-Baselines3) et sauvegarde **5
  checkpoints** (`stage_0..4`) pour montrer la courbe d'apprentissage en direct,
  plus `stages.json` / `curve.json`.
- **`render.py`** — rendu pygame du jeu + habillage : HUD score, mini-courbe
  d'apprentissage, panneau **« dans la tête de l'IA »** (valeurs Q des 4
  directions, choix surligné) et flèche de décision.
- **`build.py`** — monte la vidéo finale (hook → échec → apprentissage par
  paliers → maîtrise → décision du modèle → CTA) avec la lib partagée
  [`studio`](https://github.com/Gwyrm/tiktok-ia-playbook).
- **`voiceover.py`** — script de la voix off (Coqui XTTS-v2).

## Lancer

```bash
pip install -r requirements.txt

python train.py          # entraîne + écrit les checkpoints dans runs/
python build.py          # monte runs/final_tiktok.mp4 et runs/final_youtube_shorts.mp4
```

`build.py` et `voiceover.py` ont besoin de la lib `studio` (montage) et de Coqui
XTTS-v2 (voix). Les artefacts (`runs/`) sont régénérables et non versionnés.

## Publication

Titres, descriptions et créneaux de publication par plateforme :
voir [`PUBLISHING.md`](PUBLISHING.md).

---

Série « IA × jeu vidéo » : aussi
[Football-AI](https://github.com/Gwyrm/Football-AI) ·
[Penalty-AI](https://github.com/Gwyrm/Penalty-AI) ·
[Flappy-NEAT](https://github.com/Gwyrm/Flappy-NEAT).
