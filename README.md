# SpOC 3: Interferometric Mission (Golomb arrays)

Raporti: [results/REPORT.md](results/REPORT.md)
Vektorët finalë (JSON/TXT, saktësi e plotë): [results/final/](results/final/)

| Niveli | Rezultati zyrtar (ESA) | Qeliza |
|---|---|---|
| Beginner | -0.142857142857143 (maksimumi) | 63/441 |
| Intermediate (DRO, 40 satelitë) | -1.9137418203450327 | 3217/1681 |
| Advanced (Halo, 40 satelitë) | -1.5806067816775728 | 2657/1681 |

Vlerësuesit zyrtarë: `results/esa_evaluation.py`, `results/official_dro_40.py`,
`results/official_halo_40.py`. Mjedisi: `environment.yml` (heyoka 3.2.0, pygmo 2.19.7,
numpy 1.26.4; numba 0.68.1 shtohet me `pip install numba`).
