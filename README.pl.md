# Dimensionality Reduction

[🇬🇧 English](README.md) | [🇵🇱 Polski](README.pl.md)

Eksploracyjne badanie **redukcji wymiarowości (PCA i Kernel PCA)** zastosowanej do zbioru danych [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc-diabetes-health-indicators) (UCI ML Repository, id 891). Notebook mierzy, jak zmniejszenie liczby cech wpływa na **dokładność klasyfikacji** oraz **czas treningu** modelu bazowego regresji logistycznej.

## Co zawiera projekt

Cały projekt znajduje się w [`main.ipynb`](main.ipynb), podzielonym na następujące etapy:

1. **Wczytanie danych** — pobranie zbioru przez `ucimlrepo.fetch_ucirepo(id=891)` i zapisanie go do plików CSV (patrz [Dane](#dane)); kolejne uruchomienia działają offline.
2. **EDA** — tabela opisów zmiennych, wykresy rozkładów losowych cech (słupkowy dla binarnych, histogram dla ciągłych) oraz pełna mapa korelacji.
3. **Eksploracja zmiennej celu** — rozkład klas `Diabetes_binary` i korelacje cech z celem.
4. **Model bazowy** — pipeline `StandardScaler → LogisticRegression(class_weight="balanced")`, podział trening/test 70/30 (`RANDOM_STATE = 42`), 5-krotna walidacja krzyżowa, czas treningu, macierze pomyłek (surowa i znormalizowana).
5. **Analiza PCA** — wykres osypiska (scree plot) i skumulowana wariancja wyjaśniona z progami `n_90`, `n_95`, `n_99`.
6. **Eksperymenty PCA** — siatka po `n_components = [2, 5, 10, n_90, n_95, n_99]`: dokładność test/trening, średnia CV ± odchylenie, czas treningu i `overfit_gap`, podsumowane w tabeli porównawczej; dodatkowo wykres rozrzutu dla 2 komponentów z kolorem wg klasy.
7. **Kernel PCA (RBF)** — siatka po `n_components = [2, 5, 10]` × `gamma = [0.001, 0.01, 0.1]`, z tymi samymi metrykami w `kpca_results_df`.

Pamięć jest zwalniana między uruchomieniami przez `gc.collect()`.

## Dane

| Plik | Zawartość |
|---|---|
| `cdc_diabetes_X.csv` | 253 680 próbek × 21 cech zdrowotnych (binarne/porządkowe: `HighBP`, `HighChol`, `BMI`, `Smoker`, `Age`, `Income`, …) |
| `cdc_diabetes_y.csv` | binarna zmienna celu `Diabetes_binary` (0 = brak cukrzycy, 1 = stan przedcukrzycowy/cukrzyca) |
| `cdc_diabetes_variables.csv` | metadane zmiennych z UCI (nazwa, rola, typ, opis) |

Pliki CSV są generowane automatycznie przy pierwszym uruchomieniu notebooka (są ignorowane przez gita, ~34 MB łącznie), więc nie trzeba ich ręcznie zatwierdzać. Jeśli ich brakuje, notebook pobierze zbiór ponownie z UCI.

## Wymagania

- Python **>= 3.14**
- Menedżer pakietów [uv](https://docs.astral.sh/uv/)
- Zależności (zarządzane w [`pyproject.toml`](pyproject.toml)): `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `ucimlrepo`, `ipykernel`, `notebook`

## Pierwsze kroki

```bash
# 1. Utworzenie środowiska wirtualnego i instalacja zależności
uv sync

# 2. Uruchomienie Jupyter
uv run jupyter notebook

# 3. Otwarcie main.ipynb i wykonanie wszystkich komórek od góry do dołu
```

Przy pierwszym uruchomieniu notebook pobiera zbiór danych z UCI i zapisuje go do plików CSV wymienionych wyżej.

## Wyniki

Liczby z wykonanego przebiegu notebooka:

**Model bazowy (wszystkie 21 cech)**

| Metryka | Wartość |
|---|---|
| Dokładność test | **73,10%** |
| Dokładność trening | 73,20% (overfit gap 0,10%) |
| 5-krotna CV | 0,7319 ± 0,0013 |
| Czas treningu | ~0,11 s |

**PCA — wariancja wyjaśniona**

Wariancja jest rozłożona niemal równomiernie na 21 komponentów (pierwszy komponent wyjaśnia tylko ~16,7%), co jest typowe dla zbioru złożonego głównie z cech binarnych/porządkowych. Aby uchwycić:

- 90% wariancji → **17 komponentów**
- 95% wariancji → **19 komponentów**
- 99% wariancji → **wszystkie 21 komponentów**

**Eksperymenty PCA (pipeline z LogisticRegression)**

| n_components | Dokł. trening | Dokł. test | CV | Czas |
|---|---|---|---|---|
| 2 | 0,7312 | **0,7319** | 0,7311 ± 0,0019 | 0,07 s |
| bazowy (21) | 0,7320 | 0,7310 | 0,7319 ± 0,0013 | 0,11 s |

**Główne wnioski**

- Dokładność jest praktycznie **płaska na poziomie ~73%** niezależnie od wymiarowości: redukcja z 21 do zaledwie **2 komponentów nie powoduje spadku dokładności test**, a skraca czas treningu o ~35%.
- Model liniowy saturuje się na poziomie ~73% na tym zbiorze, więc kompresja cech opłaca się tylko w szybkości, nie w jakości.
- Ponieważ wariancja nie jest skoncentrowana w kilku komponentach, PCA działa tutaj raczej jako narzędzie *wizualizacji/usuwania szumu* niż jako silna kompresja (90% wariancji wciąż wymaga 17 z 21 komponentów).

> **Uwaga:** w zatwierdzonym przebiegu pętla eksperymentów PCA zatrzymała się po `n_components=2` z powodu `NameError` (`del pipeline` odnosi się do zmiennej, która została przemianowana na `pipeline_pca`), a siatka Kernel PCA w ostatniej sekcji nie została wykonana. Uruchom ponownie notebook (po poprawieniu linii `del`), aby uzyskać pełne tabele `results_df` i `kpca_results_df`.
## Struktura projektu

```
DimensionalityReduction/
├── main.ipynb                     # cała analiza (38 komórek, z wynikami)
├── pyproject.toml                 # metadane projektu uv + zależności
├── uv.lock                        # plik blokady
├── cdc_diabetes_X.csv             # cechy (253 680 × 21)
├── cdc_diabetes_y.csv             # zmienna celu
└── cdc_diabetes_variables.csv     # metadane zmiennych
```

## Autor

[matiz22](https://github.com/matiz22)
