"""Environnement Pac-Man pour entraînement DQN — épisode IA × jeu vidéo.

On reconstruit un Pac-Man fidèle (labyrinthe, gommes, super-gommes, 4 fantômes
avec leurs vraies PERSONNALITÉS d'origine) puis on entraîne une intelligence
artificielle à le jouer (le héros jaune). Le récit de la vidéo = échec -> maîtrise.

API Gymnasium (reset/step) avec observation vectorielle (features) pour MlpPolicy :
  - position de Pac-Man, murs adjacents,
  - direction + distance de la gomme la plus proche,
  - position relative / état (effrayé) des 4 fantômes,
  - minuteur de super-gomme, fraction de gommes restantes.

Les 4 fantômes reproduisent les comportements classiques :
  Blinky (rouge)  : poursuite directe (vise la case de Pac-Man).
  Pinky  (rose)   : embuscade (vise 4 cases devant Pac-Man).
  Inky   (cyan)   : flanc (vecteur Blinky -> 2 cases devant Pac-Man, doublé).
  Clyde  (orange) : timide (poursuit de loin, fuit dans son coin de près).

    python env.py            # auto-test : agent aléatoire + validation du labyrinthe
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --- labyrinthe (19 colonnes × 21 lignes) -------------------------------------
# '#' mur · '.' gomme · 'o' super-gomme · ' ' couloir vide · '-' porte (fantômes)
# 'P' départ Pac-Man · 'G' maison des fantômes
MAZE = [
    "###################",
    "#........#........#",
    "#.##.###.#.###.##.#",
    "#o" + "." * 15 + "o#",
    "#.##.#.#####.#.##.#",
    "#....#...#...#....#",
    "####.###.#.###.####",
    "####.#.......#.####",
    "####.#.##-##.#.####",
    "#......#GGG#......#",
    "####.#.#####.#.####",
    "####.#.......#.####",
    "####.#.#####.#.####",
    "#........#........#",
    "#.##.###.#.###.##.#",
    "#o.#.....P.....#.o#",
    "##.#.#.#####.#.#.##",
    "#....#...#...#....#",
    "#.######.#.######.#",
    "#.................#",
    "###################",
]

H = len(MAZE)
W = len(MAZE[0])
MAXD = float(W + H)

# actions discrètes
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DIRS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

MAX_STEPS = 600
FRIGHT_STEPS = 28           # durée d'effroi après une super-gomme
GHOST_RESPAWN = 6           # immobilisation d'un fantôme mangé

# récompenses
R_STEP = -0.01
R_PELLET = 1.0
R_POWER = 2.0
R_GHOST = 5.0
R_WIN = 25.0
R_DEATH = -12.0

GHOST_NAMES = ("Blinky", "Pinky", "Inky", "Clyde")
GHOST_COLORS = ((222, 52, 46), (244, 150, 200), (80, 210, 224), (244, 168, 70))
# coins de "scatter" (dispersion) de chaque fantôme
SCATTER = {0: (1, W - 2), 1: (1, 1), 2: (H - 2, W - 2), 3: (H - 2, 1)}


def _parse():
    walls = np.zeros((H, W), bool)
    door = np.zeros((H, W), bool)
    pellets, powers, house = set(), set(), []
    pac0 = None
    for r, row in enumerate(MAZE):
        assert len(row) == W, f"ligne {r} a {len(row)} colonnes (attendu {W})"
        for c, ch in enumerate(row):
            if ch == "#":
                walls[r, c] = True
            elif ch == "-":
                door[r, c] = True
            elif ch == ".":
                pellets.add((r, c))
            elif ch == "o":
                powers.add((r, c))
            elif ch == "P":
                pac0 = (r, c)
            elif ch == "G":
                house.append((r, c))
    assert pac0 is not None, "pas de départ Pac-Man 'P'"
    assert len(house) >= 3, "maison des fantômes incomplète"
    return walls, door, pellets, powers, house, pac0


WALLS, DOOR, PELLETS0, POWERS0, HOUSE, PAC0 = _parse()
# Blinky démarre au-dessus de la porte ; les 3 autres dans la maison.
DOOR_CELL = next(iter(zip(*np.where(DOOR))))
BLINKY0 = (DOOR_CELL[0] - 1, DOOR_CELL[1])
GHOST0 = [BLINKY0, HOUSE[0], HOUSE[1], HOUSE[2]]
N_PELLETS0 = len(PELLETS0) + len(POWERS0)


def _validate():
    """Vérifie que toutes les gommes sont atteignables depuis Pac-Man (BFS)."""
    seen = {PAC0}
    stack = [PAC0]
    while stack:
        r, c = stack.pop()
        for dr, dc in DIRS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not WALLS[nr, nc] and not DOOR[nr, nc] \
                    and (nr, nc) not in seen:
                seen.add((nr, nc)); stack.append((nr, nc))
    unreachable = (PELLETS0 | POWERS0) - seen
    assert not unreachable, f"gommes isolées : {sorted(unreachable)[:5]}"


_validate()


def _open(cell, ghost=False):
    r, c = cell
    if not (0 <= r < H and 0 <= c < W):
        return False
    if WALLS[r, c]:
        return False
    if DOOR[r, c]:
        return ghost            # la porte ne s'ouvre que pour les fantômes
    return True


class PacmanEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=0):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        # 2 (pac) + 4 (murs) + 3 (gomme proche) + 16 (4 fantômes) + 1 (effroi) + 1 (gommes)
        self.observation_space = spaces.Box(-1.0, 1.0, (27,), np.float32)
        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # ---- cycle de vie -------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.pac = list(PAC0)
        self.pac_dir = LEFT
        self.ghosts = [list(g) for g in GHOST0]
        self.ghost_dir = [UP, UP, UP, UP]
        self.ghost_respawn = [0, 0, 0, 0]
        self.pellets = set(PELLETS0)
        self.powers = set(POWERS0)
        self.fright = 0
        self.ghost_chain = 0            # multiplicateur de score en chaîne
        self.steps = 0
        self.score = 0
        return self._obs(), {}

    def step(self, action):
        self.steps += 1
        info = {"events": []}
        reward = R_STEP

        # --- déplacement de Pac-Man ---
        dr, dc = DIRS[int(action)]
        nxt = (self.pac[0] + dr, self.pac[1] + dc)
        if _open(nxt):
            self.pac = [nxt[0], nxt[1]]
            self.pac_dir = int(action)
        pac_t = tuple(self.pac)

        # gomme / super-gomme
        if pac_t in self.pellets:
            self.pellets.discard(pac_t); reward += R_PELLET; self.score += 10
            info["events"].append("pellet")
        elif pac_t in self.powers:
            self.powers.discard(pac_t); reward += R_POWER; self.score += 50
            self.fright = FRIGHT_STEPS; self.ghost_chain = 0
            info["events"].append("power")

        # collision après le coup de Pac-Man
        reward, done = self._collisions(reward, info)
        if done:
            return self._finish(reward, info, terminated=True)

        # --- déplacement des fantômes ---
        self._move_ghosts()
        if self.fright > 0:
            self.fright -= 1

        # collision après le coup des fantômes
        reward, done = self._collisions(reward, info)
        if done:
            return self._finish(reward, info, terminated=True)

        # victoire : plus aucune gomme
        if not self.pellets and not self.powers:
            reward += R_WIN
            info["events"].append("win"); info["win"] = True
            return self._finish(reward, info, terminated=True)

        truncated = self.steps >= MAX_STEPS
        return self._obs(), reward, False, truncated, info

    def _finish(self, reward, info, terminated=False):
        info["score"] = self.score
        return self._obs(), reward, terminated, False, info

    # ---- collisions ---------------------------------------------------------
    def _collisions(self, reward, info):
        pac_t = tuple(self.pac)
        for i, g in enumerate(self.ghosts):
            if self.ghost_respawn[i] > 0:
                continue
            if tuple(g) == pac_t:
                if self.fright > 0:                 # Pac-Man mange le fantôme
                    self.ghost_chain += 1
                    reward += R_GHOST * self.ghost_chain
                    self.score += 200 * self.ghost_chain
                    self.ghosts[i] = list(GHOST0[i])
                    self.ghost_respawn[i] = GHOST_RESPAWN
                    info["events"].append("eat_ghost")
                else:                               # Pac-Man est attrapé
                    reward += R_DEATH
                    info["events"].append("death"); info["death"] = True
                    return reward, True
        return reward, False

    # ---- IA des fantômes (comportements classiques) -------------------------
    def _ghost_target(self, i):
        pr, pc = self.pac
        if i == 0:                                  # Blinky : poursuite directe
            return (pr, pc)
        dr, dc = DIRS[self.pac_dir]
        if i == 1:                                  # Pinky : 4 cases devant
            return (pr + 4 * dr, pc + 4 * dc)
        if i == 2:                                  # Inky : vecteur Blinky -> devant, doublé
            ar, ac = pr + 2 * dr, pc + 2 * dc
            br, bc = self.ghosts[0]
            return (ar + (ar - br), ac + (ac - bc))
        # Clyde : poursuit de loin, file dans son coin de près
        if abs(pr - self.ghosts[3][0]) + abs(pc - self.ghosts[3][1]) > 6:
            return (pr, pc)
        return SCATTER[3]

    def _move_ghosts(self):
        slow = self.fright > 0 and (self.steps % 2 == 0)   # effrayés = plus lents
        for i, g in enumerate(self.ghosts):
            if self.ghost_respawn[i] > 0:
                self.ghost_respawn[i] -= 1
                continue
            if slow:
                continue
            opts = []
            for a, (dr, dc) in DIRS.items():
                if a == _opposite(self.ghost_dir[i]):
                    continue                        # interdiction de demi-tour
                nb = (g[0] + dr, g[1] + dc)
                if _open(nb, ghost=True):
                    opts.append((a, nb))
            if not opts:                            # cul-de-sac : demi-tour autorisé
                a = _opposite(self.ghost_dir[i])
                dr, dc = DIRS[a]; nb = (g[0] + dr, g[1] + dc)
                if _open(nb, ghost=True):
                    opts = [(a, nb)]
                else:
                    continue
            if self.fright > 0:                     # effrayé : fuite ~ aléatoire
                a, nb = opts[self._rng.integers(len(opts))]
            else:                                   # vise la case cible (Manhattan)
                tr, tc = self._ghost_target(i)
                a, nb = min(opts, key=lambda o: (o[1][0] - tr) ** 2 + (o[1][1] - tc) ** 2)
            self.ghosts[i] = [nb[0], nb[1]]
            self.ghost_dir[i] = a

    # ---- observation --------------------------------------------------------
    def _nearest_pellet(self):
        pac = np.array(self.pac)
        targets = self.pellets | self.powers
        if not targets:
            return 0.0, 0.0, 0.0
        arr = np.array(list(targets))
        d = np.abs(arr - pac).sum(1)
        j = int(d.argmin())
        delta = arr[j] - pac
        dist = float(d[j])
        norm = np.linalg.norm(delta) + 1e-6
        return delta[0] / norm, delta[1] / norm, dist / MAXD

    def _obs(self):
        pr, pc = self.pac
        o = [pr / H, pc / W]
        for a in (UP, DOWN, LEFT, RIGHT):
            dr, dc = DIRS[a]
            o.append(0.0 if _open((pr + dr, pc + dc)) else 1.0)
        ndy, ndx, ndist = self._nearest_pellet()
        o += [ndy, ndx, ndist]
        for i, g in enumerate(self.ghosts):
            o += [(g[0] - pr) / H, (g[1] - pc) / W,
                  1.0 if self.fright > 0 else 0.0,
                  (abs(g[0] - pr) + abs(g[1] - pc)) / MAXD]
        o.append(self.fright / FRIGHT_STEPS)
        o.append((len(self.pellets) + len(self.powers)) / N_PELLETS0)
        return np.asarray(o, np.float32)

    # ---- état pour le rendu -------------------------------------------------
    def state(self):
        return {
            "pac": tuple(self.pac), "pac_dir": self.pac_dir,
            "ghosts": [tuple(g) for g in self.ghosts],
            "ghost_dir": list(self.ghost_dir),
            "ghost_respawn": list(self.ghost_respawn),
            "pellets": set(self.pellets), "powers": set(self.powers),
            "fright": self.fright, "score": self.score, "steps": self.steps,
        }


def _opposite(a):
    return {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}[a]


# ---- auto-test ---------------------------------------------------------------
if __name__ == "__main__":
    print(f"labyrinthe {W}×{H} · {N_PELLETS0} gommes · "
          f"fantômes {[GHOST0]} · Pac {PAC0}")
    env = PacmanEnv(seed=0)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (27,), obs.shape
    deaths = wins = total = 0
    for ep in range(200):
        env.reset(seed=ep); done = False
        while not done:
            o, r, term, trunc, info = env.step(env.action_space.sample())
            if info.get("death"):
                deaths += 1
            if info.get("win"):
                wins += 1
            done = term or trunc
        total += 1
    print(f"auto-test OK · {total} épisodes aléatoires · morts {deaths} · victoires {wins}")
