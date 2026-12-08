# Raport përfundimtar i projektit

## 1. Problemi dhe funksioni objektiv

Problemi GRAIL për vendosjen e satelitëve në formacion u trajtua në tri nivele: Beginner, DRO dhe Halo. Për N satelitë, vektori i vendimit ka 6N koordinata fillestare (tri pozita dhe tri shpejtësi për secilin satelit); për secilin kandidat llogariten tri matje orbitale. Në matjet pasuese përdoret faktori i zgjerimit 1.23. Në çdo epokë projektohen pozitat në rrafshet XY, XZ dhe YZ; faktori i mbushjes është shuma e qelizave jo-zero të autokorrelacionit, e normalizuar me madhësinë e rrjetës. Objektivi është negativi i minimumit të mbushjes ndër tri matjet. Kufiri teorik i madhësisë së mbushjes është 63/441 për Beginner dhe 3·1561/1681 = 2.7858 për 40 satelitë.

## 2. Niveli Beginner

Në provën me pesë seed-e për algoritëm, SGA arriti 63/441 në të pesë seed-et. SADE, DE1220 dhe DE arritën 51/441; PSO arriti rreth 0.111, ndërsa ABC dhe GWO ishin më të dobët. CMA-ES nuk përfundoi punën e plotë: konfigurimet e provuara u ndalën pa përparim të mjaftueshëm. Vektori u verifikua me `results/esa_evaluation.py`. Zgjidhmja e zgjedhur (`best_x_robust.npy`) ruajti rezultatin më mirë nën zhurmë të vogël se katër vektorët e tjerë të SGA; në provën e raportuar, ruajti rezultatin në 70 nga 100 perturbime me zhurmë relative 10⁻⁷. Kjo ndjeshmëri tregon se ndryshimet e vogla të koordinatave mund të ndryshojnë caktimin e qelizave.

## 3. Plateau-ja dhe analiza e orbitës

Mostrat uniforme të rastësishme dhanë objektiv zero në provën fillestare, sepse në matjen e mesme shpesh nuk kishte satelitë brenda rrjetës. Analiza e matricës së monodromisë për orbitën e Beginner gjeti një çift vlerash vetjake pranë njësisë (1 ± 1.0114·10⁻⁵i) dhe një drejtim pothuajse periodik, afërsisht [0, 0.219933, 0, 0.975515, 0, 0] në renditjen [x,y,z,vx,vy,vz]. Kjo dha motivimin për seeding pranë nënhapësirës pothuajse neutrale. Krahasimi i 200 mostrave raportoi 0/5 të mbijetuar mesatarisht për mostrat uniforme, ndërsa mostrat e ndërtuara nga drejtimi pothuajse neutral mbetën brenda rrjetës në të tri kohët.

## 4. DRO dhe Halo

Për kërkimin me 40 satelitë u përdor llogaritja inkrementale e okupimit dhe qelizave të vonesës, e përpiluar me Numba. Në testin e raportuar, rruga e përpiluar ishte rreth 1,163 herë më e shpejtë se përditësuesi Python/NumPy. Pool-et u ndërtuan fillimisht nga mostra të pranueshme dhe më pas u përmirësuan me PCA; pool-i i përshtatur me PCA u bë burimi kryesor i kërkimit. Pool-i shumë-klasterësh dha shumë kandidatë të vlefshëm, por kërkimi paralel dështoi nga mungesa e memories. Pool-i lokal me perturbime dha medianë më të dobët se baseline-i.

Kërkimet e përsëritura mbi të njëjtin pool, rifitimi elitar dhe ringrohja nuk përmirësuan në mënyrë të qëndrueshme rezultatin. Lëvizjet e vazhdueshme në SA e çuan DRO nga 3,195 në 3,217 qeliza në seed 72; kjo zgjidhje u verifikua me kodin zyrtar. Rezultatet e pesë seed-eve në atë ekzekutim ishin: -1.904223676383, -1.901844140393, -1.913741820345, -1.898274836407 dhe -1.908982748364. Mediana ishte -1.904223676383. Halo përfundoi me zgjidhjen më të mirë -1.580606781678; epoka më e dobët ishte epoka 2 (t = një periudhë), me 2,657 qeliza. Numërimet sipas epokave ishin 2,691, 2,657 dhe 2,661.

## 5. Rezultatet përfundimtare

Vektorët JSON dhe TXT u ringarkuan dhe u vlerësuan me skriptat zyrtare më 8 dhjetor 2026. Të dy formatet dhanë të njëjtin rezultat (diferenca absolute 0). Numërimi i qelizave është rrumbullakimi i madhësisë së rezultatit shumëzuar me 441 për Beginner dhe 1,681 për nivelet me 40 satelitë.

| Niveli | Rezultati zyrtar | Qeliza në epokën më të dobët | Vektori |
|---|---:|---:|---|
| Beginner | -0.14285714285714285 | 63 / 441 | `results/final/beginner_best.json` |
| DRO | -1.9137418203450327 | 3,217 / 1,681 | `results/final/dro_best.json` |
| Halo | -1.5806067816775728 | 2,657 / 1,681 | `results/final/halo_best.json` |

Sipas pragjeve të përafërta nga pamjet e leaderboard-it, Halo kalon pragun e raportuar për treshen e parë (-1.57), ndërsa DRO nuk e arrin pragun -1.92. Pozicionet/rangjet e sakta nuk u verifikuan drejtpërdrejt në platformë; prandaj këto krahasime janë orientuese. Rang i verifikuar për Beginner nuk është i disponueshëm.

## 6. Çfarë nuk funksionoi dhe kufizimet

Më shumë kohë mbi të njëjtin pool çoi në plateau; rifitimi elitar, ringrohja dhe lëvizjet me shumë satelitë nuk dhanë fitim të qëndrueshëm. Pool-i lokal perturbues ishte më i dobët se baseline-i. Kërkimi mbi pool-in shumë-klasterësh nuk përfundoi për shkak të mungesës së memories. Skripti `search_halo_v2.py` nuk kaloi verifikimet që e kualifikonin për përdorim kundrejt skriptit të validuar. DRO mbeti nën pragun e treshes së parë. Nuk u verifikua nëse platforma pranon ende dorëzime.

## 7. Riprodhueshmëria

Mjedisi i raportuar përdor heyoka 3.2.0, pygmo 2.19.7, NumPy 1.26.4 dhe Numba 0.68.1. Vektorët finalë dhe kopjet TXT ruhen në `results/final/`; renditja e komponentëve shpjegohet në `results/final/README.md`. Skriptat kryesore të vlerësimit janë `results/esa_evaluation.py`, `results/official_dro_40.py` dhe `results/official_halo_40.py`; skriptat kryesore të kërkimit përfshijnë `results/search_dro40_numba.py`, `results/search_dro40_cont.py` dhe `results/search_halo40.py`.
