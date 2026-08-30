"""Voix off Pac-Man IA — angle classique : « une IA apprend à jouer Pac-Man ».

Récit échec -> maîtrise centré sur l'IA joueuse, cohérent avec l'identité de
chaîne (« je code des IA, je les regarde apprendre »). On nomme clairement
« Pac-Man » et « les fantômes » (pas de « proie / chasseurs » abstrait, pas
d'inversion du point de vue) : au début l'IA est nulle et fonce dans les
fantômes, puis après des milliers de parties elle maîtrise le labyrinthe et
dévore les fantômes après une super-gomme. CTA ouvert : quel jeu ensuite ?

Règles studio (studio/README.md) : phrases <=12 mots, chiffres en toutes lettres,
pas d'em-dash, on dit « intelligence artificielle » (jamais le sigle « IA ») dans
la voix, pas de monosyllabe isolé. ANTI LETTRES MUETTES : mots finissant sur une
voyelle / un son prononcé (partie, embuscade, piège, fantômes, secondes, domine,
labyrinthe). cf [[reference_tiktok_playbook]].

Génération :
    COQUI_TOS_AGREED=1 ~/Projets/videos/AI-Dream/.venv/bin/python \
        ~/Projets/videos/tiktok-ia-playbook/studio/tts.py --config voiceover.py --out runs/voice --force
"""

SEGMENTS = [
    ("hook",
     "Regarde cette intelligence artificielle dévorer Pac-Man. "
     "Personne ne lui a rien appris."),

    ("build",
     "Le but est simple, avaler toutes les pastilles. "
     "Quatre fantômes la pourchassent, chacun avec sa tactique."),

    ("fail",
     "Au début, l'intelligence artificielle est catastrophique. "
     "Elle fonce dans les fantômes et meurt en deux secondes."),

    ("learn",
     "Mais elle rejoue des milliers de parties. "
     "Chaque mort lui apprend un nouveau piège."),

    ("master",
     "Et peu à peu, elle domine la partie. "
     "Elle gobe une super-gomme et dévore les fantômes."),

    ("mind",
     "Regarde comment elle réfléchit. "
     "À chaque instant, elle note les quatre directions. "
     "Puis elle fonce vers la meilleure."),

    ("cta",
     "D'élève maladroite à reine du labyrinthe. "
     "Quel jeu devrait-elle apprendre ensuite ?"),
]
