# Ce que ce fork doit à l'amont

`Correctors-lang/cui-llama.rn` est un fork de **`Vali-98/cui-llama.rn`**,
sous **licence MIT**, « Copyright (c) 2023 Jhen-Jie Hong » (voir `LICENSE`,
qui n'est pas modifié et ne doit pas l'être).

Ce fichier dit **ce que nous avons repris d'eux et qui en est l'auteur**,
parce que la façon dont nous l'avons repris — `git apply --3way` sur des
fichiers choisis plutôt qu'un `cherry-pick` — perd la paternité du commit.
Le code ci-dessous n'est pas de nous.

## Repris le 2026-12-03, branche `alimentation-amont`

| Amont | Auteur | Date | Ce que ça fait |
|---|---|---|---|
| `725c2dd7` | Jhen-Jie Hong \<iainst0409@gmail.com\> | 2026-09-10 | Les messages d'abandon de ggml partent au journal de la plateforme et à `android_set_abort_message()`. |
| `de41ad43` | Jhen-Jie Hong \<iainst0409@gmail.com\> | 2026-09-23 | Écriture hors bornes sur `logit_bias`, et probabilités de complétion périmées. |
| `08db609f` | Jhen-Jie Hong \<developer@jhen.me\> | 2026-10-05 | La réutilisation du préfixe SWA dans `loadPrompt` est gardée et jalonnée (#410). |
| `66d22d59` | Jhen-Jie Hong | 2026-10-22 | `scripts/patches/llama.cpp/ggml-opencl-gqa-img-shuffle.patch` — les noyaux image KQ GQA restent justes sur Adreno E031.38 (#419). Nos chemins sont réécrits pour l'arbre aplati ; le contenu est le leur. |

Est de NOUS, dans ce même lot : la réécriture des chemins du patch pour
`patch -p0 -d ./cpp`, et le choix de ce qu'on ne reprend pas.

## Pourquoi nous ne suivons pas leur tête

Leur branche `main` est sur **llama.cpp v0.8.0** (28 octobre) ; nous sommes
sur la **v1.0.0** (13 novembre). Leurs commits « sync llama.cpp to bXXXXX »
nous feraient donc reculer, et leur `cpp/` régénéré défferait la montée.
Mesuré le 2026-12-03 : sur les 887 commits dont ils nous devancent,
**513 ne touchent que des chemins que nous ne compilons pas** (example/,
ios/, src/, docs/, tests/, .github/, vendor/, third_party/, chatterui/).

La méthode, à refaire telle quelle : tester chaque patch amont par
`git apply --check` contre NOTRE épingle avant de le reprendre, et reprendre
les correctifs de code par `git apply --3way` sur les seuls fichiers que le
CMake compile — `rn-llama`, `rn-completion`, `rn-tts`, `rn-slot`,
`rn-slot-manager`.
