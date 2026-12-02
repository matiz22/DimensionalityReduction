# Dimensionality Reduction

[+🇬🇧 English](README.md) | [🇵🇱 Polski](README.pl.md)

Eksploracyjne badanie **redukcji wymiarowości (PCA, Kernel PCA, Factor Analysis)** zastosowanej do zbioru [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (UCI ML Repository, id 17). Notebook mierzy, jak redukcja 30 cech ciągłych wpływa na **dokładność klasyfikacji** oraz **czas treningu** modelu bazowego regresji logistycznej.

## Co zawiera projekt

Cały projekt znajduje się w [`breast_cancer.ipynb`](breast_cancer.ipynb), podzielonym na następujące etapy:

1. **Wczytanie danych** → pobranie zbioru przez `ucimlrepo.fetch_ucirepo(id=17)` i zapis do plików pickle w `data/`; kolejne uruchomienia działają offline.
2. **EDA** → statystyki cech, wykresy rozkładów, rozkład zmiennej celu (`Diagnosis`: B/M) i pełna mapa korelacji (pary radius/perimeter/area skorelowane na ~0,99).
3. **Model bazowy** → pipeline `StandardScaler → LogisticRegression`, podział trening/test 70/30 (`RANDOM_STATE = 42`), 5-krotna walidacja krzyżowa, czas treningu i raport klasyfikacji.
4. **Analiza komponentów PCA** → wykres osypiska i skumulowana wariancja wyjaśniona (90% → 7 komponentów, 95% → 10, 99% → 17).
5. **Eksperymenty PCA** → stałe liczby komponentów (2, 5, 10) i progi wariancji (90%, 95%, 99%): dokładność trening/test, średnia CV ± odchylenie i czas treningu, plus wykres rozrzutu dla 2 komponentów.
6. **Kernel PCA** → porównanie dwóch jąder na siatce: RBF (`n_components` 2/5/10 × `gamma` 0,001/0,01/0,1) i Polynomial (stopnie 2/3).
7. **Factor Analysis** → 2/5/10 czynników, z interpretacją ładunków (Czynnik 1 = wielkość jądra komórki, Czynnik 2 = złożoność kształtu).
8. **Porównanie końcowe** → jedna tabela rankingowa wszystkich metod wg dokładności testu, wykresy porównawcze i analiza kompromisu (trade-off).

## Dane

| | |
|---|---|
| Źródło | UCI ML Repository, id 17 |
| Rozmiar | 569 próbek × 30 cech |
| Cechy | ciągłe pomiary jąder komórek z obrazów cyfrowych: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension` — każde w 3 wariantach (średnia / błąd standardowy / wartość największa, sufiksy `1`/`2`/`3`) |
| Zmienna celu | `Diagnosis`: `B` = łagodny (357 próbek), `M` = złośliwy (212 próbek) |

Przy pierwszym uruchomieniu notebook pobiera zbiór z UCI (przez `ucimlrepo`) i zapisuje go do `data/breast_cancer_X.pkl`, `data/breast_cancer_y.pkl` oraz pliku z metadanymi. Katalog `data/` jest ignorowany przez gita.

## Wymagania

- Python **>= 3.14**
- Menedżer pakietów [uv](https://docs.astral.sh/uv/)
- Zależności (zarządzane w [`pyproject.toml`](pyproject.toml)): `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `ucimlrepo`, `ipykernel`, `notebook`

## Pierwsze kroki

```bash
# 1. Utworzenie środowiska wirtualnego i instalacja zależności
uv sync

# 2. Uruchomienie Jupyter
uv run jupyter notebook

# 3. Otwarcie breast_cancer.ipynb i wykonanie wszystkich komórek
```

## Wyniki

Liczby z wykonanego przebiegu notebooka:

**Model bazowy (wszystkie 30 cech)**

| Metryka | Wartość |
|---|---|
| Dokładność test | **98,25%** |
| Dokładność trening | 98,74% |
| 5-krotna CV | 0,9748 ± 0,0277 |
| Czas treningu | ~0,005 s |

**Eksperymenty PCA (pipeline z LogisticRegression)**

| n_components | Dokł. test | CV | Czas |
|---|---|---|---|
| 2 | 0,9766 | 0,9422 ± 0,0200 | 0,005 s |
| 5 | 0,9883 | 0,9648 ± 0,0188 | 0,004 s |
| 10 | **0,9942** | 0,9648 ± 0,0332 | 0,004 s |
| 7 (90% war.) | 0,9883 | 0,9648 ± 0,0485 | 0,004 s |
| 10 (95% war.) | **0,9942** | 0,9648 ± 0,0332 | 0,004 s |
| 17 (99% war.) | 0,9883 | 0,9748 ± 0,0277 | 0,005 s |

**Pozostałe metody redukcji (najlepsze konfiguracje)**

| Metoda | Najlepsza konfiguracja | Dokł. test | Czas |
|---|---|---|---|
| Kernel PCA (RBF) | n=5, gamma=0,01 | 0,9591 | ~0,03 s |
| Kernel PCA (Poly) | n=5, deg=2, gamma=0,01 | 0,9591 | ~0,04 s |
| Factor Analysis | n=5 | 0,9708 | ~0,7 s |

**Główne wnioski**

- **PCA z 10 komponentami bije model bazowy na pełnym zbiorze cech** (99,42% vs 98,25% dokładności test), redukując przestrzeń cech 30 → 10 i trenując ~1,6× szybciej.
- Klasy są już dobrze rozdzielone na wykresie PCA z 2 komponentami, ale 2 komponenty powodują spadek dokładności (97,66%) — optymalny zakres to 5–10 komponentów.
- Ponieważ cechy wielkości (`radius`, `perimeter`, `area`) są niemal idealnie skorelowane (~0,99), rzeczywista wymiarowość danych jest dużo niższa niż 30 — dlatego PCA tak dobrze tu kompresuje.
- Metody nieliniowe (Kernel PCA) i Factor Analysis **wypadają gorzej niż liniowe PCA** na tym zbiorze, a trenują 10–300× wolniej.

## Struktura projektu

```
DimensionalityReduction/
+-- breast_cancer.ipynb            # cała analiza (wykonana, z wynikami)
+-- pyproject.toml                 # metadane projektu uv + zależności
+-- uv.lock                        # plik blokady
+-- data/                          # ignorowany cache pickle tworzony przy pierwszym uruchomieniu
```

## Autor

[matiz22](https://github.com/matiz22)