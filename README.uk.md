# ensemble-da

Модельно-незалежний ансамблевий аналіз Калмана: фільтр і згладжувач із локалізацією коваріацій за
відстанню — для будь-якої прогнозної моделі, що може видати ансамбль.

Пакет отримує прогнозний ансамбль, спостереження, оператор спостережень і похибки спостережень та
повертає ансамбль аналізу з діагностикою. Прогнозну модель пакет не реалізує: послідовний цикл
«аналіз–прогноз» приймає модель як функцію.

> English version: [README.md](README.md)

---

## Задача аналізу

Для кожного члена ансамблю m аналіз мінімізує

$$J(x) = (x - x^f_m)^\top B^{-1} (x - x^f_m) + (H x - y_m)^\top R^{-1} (H x - y_m),$$

мінімізатор якого

$$X^a = X^f + B H^\top (H B H^\top + R)^{-1} (Y - H X^f).$$

- **Фонова коваріація.** $B = \rho \circ C$, де $C$ — вибіркова коваріація прогнозного ансамблю
  $X^f$ (n × M), а $\rho$ — коефіцієнти локалізації (добуток Шура). Без локалізації $B = C$ має ранг
  не більше M − 1; оновлення при цьому коректно визначене.
- **Розв'язувач.** Один розклад Холецького матриці $H B H^\top + R$ розміру p × p (простір
  спостережень) замість системи n × n (простір стану): розклад коштує O(p³), а не O(n³); побудова
  $C$ і $\rho$ — O(n²M) часу та O(n²) пам'яті. Відносна точність приросту — близько машинного
  епсилона × cond($H B H^\top + R$): достатня з локалізацією, гірша для нелокалізованої $B$ із дуже
  малим $R$ (див. `benchmarks/verify_reference.py`).
- **Локалізація.** $\rho_{ij} = e^{-d_h(i,j)/L_h}\, e^{-d_v(i,j)/L_v}\, e^{-|t_i - t_j|/L_t}$ за
  координатами компонентів стану (евклідова або ортодромічна горизонтальна відстань, вертикальна
  відстань, час). Окремі компоненти можна повністю відв'язати від інших.
- **Похибки спостережень.** $R$ — довільна симетрична додатно визначена матриця; допоміжна функція
  будує $R = \mathrm{diag}(\sigma_\text{вим}^2 + \sigma_\text{репр}^2)$ з окремих похибок вимірювань
  і репрезентативності.
- **Стохастичний EnKF.** Кожен член асимілює $y_m = y + \varepsilon_m$, $\varepsilon_m \sim N(0, R)$
  (можна вимкнути).
- **Логнормальні величини.** З `transform='log'` додатні стани й спостереження аналізуються в
  логарифмах (тоді $R$ — коваріація $\ln y$, напр. $\sigma = \ln \mathrm{GSD}$) і повертаються
  додатними. Матричний $H$ тоді діє на $\ln x$ (зважене геометричне середнє).
- **Вікна згладжувача.** Аналіз у момент $t_K$ може використовувати спостереження сусідніх моментів
  $t_1 \dots t_K$. Стан вікна складається зі спостережуваних компонентів попередніх моментів і
  повного стану в $t_K$; коваріації між моментами беруться з ансамблю. Такий скорочений стан дає
  в $t_K$ точно той самий аналіз, що й повний багаточасовий стан. Вікна приймають індекси
  спостережуваних компонентів (оператор вибору). У послідовному згладжувачі вікна перекриваються,
  тож кожне спостереження входить у кілька аналізів, а похибки фону й спостережень вважаються
  незалежними.

## Входи та виходи

| | Об'єкт | Розмір |
|---|---|---|
| вхід | прогнозний ансамбль $X^f$ | (n, M), M ≥ 2 |
| вхід | спостереження $y$ | (p,) |
| вхід | оператор спостережень $H$ | (p,) індекси спостережуваних компонентів або матриця (p, n) |
| вхід | коваріація похибок спостережень $R$ | (p, p) |
| вхід | локалізація $\rho$ (необов'язково) | `Localization` (координати компонентів) або матриця (n, n) |
| вихід | ансамбль аналізу $X^a$ | (n, M) — початкові стани для наступного прогнозу |
| вихід | діагностика | RMS нев'язок до й після аналізу, розкид прогнозу й аналізу, розміри |

## Встановлення

```bash
pip install .                 # лише numpy і scipy
pip install ".[test,plot]"    # + pytest, matplotlib для рисунка прикладу
pip install ".[bench]"        # + threadpoolctl, який записує бенчмарк
```

Python 3.11–3.13.

## Мінімальний приклад

```python
import numpy as np
from ensemble_da import assimilate, Localization, observation_covariance

rng = np.random.default_rng(0)
n, M = 100, 20
x = np.linspace(0, 1, n)
Xf = np.cumsum(rng.standard_normal((n, M)), axis=0) / 10      # прогнозний ансамбль будь-якої моделі
H = np.arange(0, n, 5)                                         # спостережувані компоненти
y = rng.standard_normal(H.size)                                # спостереження
R = observation_covariance(measurement_std=0.1, representativeness_std=0.05, n_obs=H.size)
loc = Localization(horizontal=x[:, None], horizontal_radius=0.1)

result = assimilate(Xf, y, H, R, localization=loc, rng=1)
result.analysis        # (n, M) ансамбль аналізу
result.diagnostics     # {'innovation_rms': ..., 'residual_rms': ..., ...}
```

## Послідовний цикл із зовнішньою моделлю

```python
from ensemble_da import Observations, run_sequential

def forecast(ensemble, t_from, t_to):          # ваша модель: просуває кожного члена ансамблю
    ...
    return ensemble_at_t_to

observations = {t: Observations(values, indices, R) for t, values in ...}
out = run_sequential(forecast, initial_ensemble, times, observations,
                     lag=0.25, localization=Localization(...), rng=1)
out.forecasts[t], out.filtered[t], out.smoothed[t], out.diagnostics[t]
```

`run_sequential` — послідовний фільтр (`lag=0`) і згладжувач із фіксованим запізненням (`lag > 0`,
`inf` — усе минуле). Кожна група спостережень асимілюється один раз, у свій момент: вона оновлює
поточний стан і всі попередні стани в межах `lag` одним набором збурених спостережень і одним
розкладом Холецького. Прогноз завжди стартує з відфільтрованого стану, тому `forecasts` — справжні
прогнози, а `smoothed` — ретроспективні оцінки. Без спостережень (`{}`) — вільний прогін.
Стан у момент s оновлюють спостереження моменту t, якщо t − s ≤ `lag`; порівняння виконується з
переданими значеннями без допуску (`lag=0` — фільтр за будь-яких моментів; десятковим `lag` дайте
запас, наприклад `0.3 + 1e-9`).

`run_cycle` — успадкована схема симетричних вікон, збережена для відтворення попередніх результатів;
для нової роботи використовуйте `run_sequential`. Режими `noda`, `filter` і `smoother` (кожен момент
аналізується за спостереженнями в межах ± `window`, наступний прогноз стартує з цього аналізу).
Перекривні вікна використовують спостереження повторно, а прогноз після віконного аналізу вже бачив
спостереження моменту, до якого він доходить; аналізуються всі моменти, крім останнього. `plan_cycle`
повертає план без виконання.

## Ансамбль з одного прогнозу

Для моделі, що не формує ансамбль, пакет будує його за явно заданою моделлю похибок; статистику
похибок з одного прогнозу він не виводить.

```python
from ensemble_da import GaussianSampler, generate_ensemble, generate_trajectory

sampler = GaussianSampler.from_grid((ny, nx), std=0.35, spacing=(dy, dx), correlation_length=(5e3, 5e3))
Xf = generate_ensemble(forecast_state, 50, sampler=sampler, transform='log', rng=42)       # (n, 50)
X = generate_trajectory(forecast_states, times, 50, sampler=sampler, tau=0.5, transform='log', rng=42)
```

- **Генератори** будують $E = A\,\Xi$, $\Xi \sim N(0, I)$, з коваріацією $A A^\top$: `from_std`
  (незалежні похибки), `from_covariance` (будь-яка симетрична додатно напіввизначена матриця),
  `from_factor` (низькорангові чи багатовимірні моделі), `from_coordinates` і `from_grid` (гауссова
  кореляція $\exp(-\sum_a (d_a/L_a)^2)$). Сітка генерується вісь за віссю ($C = C_1 \otimes \dots \otimes C_d$),
  кожна вісь відтворює свою кореляцію з точністю до машинного епсилона на елемент (плюс округлення),
  одним із двох методів, додатно напіввизначених за побудовою: FFT-корінь періодизованого ядра
  (періодичні осі — на самому колі, відкриті — на вкладенні з n − 1 + 6.06 L/h точок) або, для відкритих
  осей із довгою кореляцією, аналітичний низькоранговий фактор (ряд Тейлора ядра) — той, якому потрібно
  менше білого шуму. Нічого не підганяється під вибірку.
- **Логнормальні стани**: `transform='log'` дає $x_m = c\,e^{e_m}$, де $c$ — медіана, або
  $c\,e^{e_m - \sigma^2/2}$, де $c$ — середнє (`log_center='mean'`); коваріація задається для $\log x$.
- **Кілька дат**: `generate_trajectory` робить збурення процесом AR(1),
  $\mathrm{cov}(e(t_i), e(t_j)) = e^{-|t_i - t_j|/\tau} B$; `ar1_step` — точний перехід для похибок
  моделі чи параметрів у розширеному стані прогнозу.
- **Часово корельовані похибки моделі** входять в аналізований стан: z = [x; q], прогноз просуває q
  через `ar1_step` від його аналізованого значення, тож спостереження x коригують і q (див.
  twin-експеримент). Компоненті без просторової позиції не можна дати множник 1 щодо локалізованого
  поля (матриця локалізації стане невизначеною): такі стани аналізуйте без локалізації або задайте
  координати всім компонентам.
- Ансамблі навколо фіксованих полів описують апріорну модель похибок, а не динаміку моделі. Довжини
  кореляції моделі похибок і радіуси локалізації задаються незалежно.

## Командний рядок

```bash
ensemble-da assimilate case.npz -o result [--transform log] [--no-perturb] [--seed 1]
ensemble-da assimilate-window window.npz -o result [--transform log] [--no-perturb] [--seed 1]
ensemble-da sample prior.npz -o ensemble --members 50 [--transform log] [--log-center mean] [--seed 42]
ensemble-da sample-trajectory prior_times.npz -o trajectory --members 50 --tau 0.5 [--seed 42]
```

- `assimilate`: `forecast`, `observations`, `observation_covariance`, `observation_indices` (або
  `observation_operator`) і, за потреби, `localization`.
- `assimilate-window`: `forecasts` (T, n, M), `times`, `target_index`, `observations` і
  `observation_indices` усіх моментів з `offsets` (T + 1), `covariance_blocks` (блоки R кожного
  моменту, розгорнуті в порядку C), за потреби поля `Localization` (`horizontal`, `vertical`,
  `horizontal_radius`, `vertical_radius`, `time_radius`, `metric`, `decoupled`).
- `sample`: `state` (n,); `sample-trajectory`: `states` (T, n) і `times`. Рівно одна модель похибок:
  `std`; `covariance`; `factor`; `coordinates` + `std` + `correlation_length`; або `shape` + `spacing` +
  `std` + `correlation_length` (+ `periodic`). `sample` записує `forecast`, готовий для `assimilate`.

Кожна команда записує `<output>.npz` і `<output>.json` (діагностику або параметри генерації з
seed; без `--seed` записується фактично взята ентропія; нескінченні значення та NaN записуються
рядками `"nan"`, `"inf"`, `"-inf"`). `target_index` має семантику індексу Python (`-1` — останній момент). Послідовний цикл потребує прогнозної
моделі й лишається в Python API.

## Відтворення експериментів

```bash
pytest -q                                      # тести, без зовнішніх даних
python examples/demo_transport_1d.py --seeds 40 --plot demo.png
python benchmarks/verify_reference.py          # порівняння з незалежним розв'язувачем
python benchmarks/benchmark_analysis.py        # заміри часу; див. benchmarks/README.md
python benchmarks/benchmark_sampling.py        # генерація ансамблів: час, пам'ять, точність
python benchmarks/convergence.py --plot        # статистична збіжність до точних еталонів
python benchmarks/scenarios.py --plot          # спарені порівняння сценаріїв twin-експерименту
```

- **Twin-експеримент** ([examples/demo_transport_1d.py](examples/demo_transport_1d.py)), повний
  цикл: логнормальний апріорний розподіл із гауссовою кореляцією на періодичній сітці
  (`GaussianSampler`) дає еталон і згенерований ансамбль (200 комірок, 100 членів); періодична
  одновимірна модель адвекції–дифузії прогнозує його з часово корельованою (AR(1)) похибкою
  швидкості в розширеному стані; 50 логнормальних спостережень кожного моменту асимілює
  `run_sequential` як фільтр і згладжувач із фіксованим запізненням. Звітує похибки відносно еталона
  для справжніх прогнозів, відфільтрованих і згладжених (ретроспективних) станів, а також для оцінки
  похибки швидкості; `--seeds N` підсумовує співвідношення за N seed. Іграшкова модель лежить в
  `examples/`, поза пакетом. Попередній експеримент із симетричними вікнами — коміт `123e762`.
- **Незалежний еталон** ([benchmarks/verify_reference.py](benchmarks/verify_reference.py)):
  робочий розв'язувач проти зважених найменших квадратів у просторі стану на 384 задачах фільтра й
  288 вікнах згладжувача (зведений стан вікна проти повного багатомоментного), зокрема з виродженими
  ансамблевими коваріаціями (падає при перевищенні допуску), плюс зріз обумовленості.
- **Бенчмарки** ([benchmarks/benchmark_analysis.py](benchmarks/benchmark_analysis.py)): заміри
  етапів розв'язувача в просторі спостережень проти двох розв'язувачів тієї самої задачі в просторі
  стану (Холецький і найменші квадрати) для кроків фільтра й вікон згладжувача, із записом
  середовища; [benchmarks/benchmark_sampling.py](benchmarks/benchmark_sampling.py) вимірює генерацію
  ансамблів (щільні фактори, FFT-сітки, траєкторії) з піковою пам'яттю й точністю; сирі результати в
  [benchmarks/results/](benchmarks/results/).
- **Збіжність** ([benchmarks/convergence.py](benchmarks/convergence.py)): згенеровані ансамблі проти
  точних очікувань E‖x̄ − μ‖² = tr B / M і E‖B̂ − B‖²_F = (‖B‖²_F + (tr B)²)/(M − 1) для сіткових,
  координатних і траєкторних генераторів (відношення ≈ 1 у межах 95-відсоткового інтервалу), а фільтр і
  згладжувач на лінійній гауссовій моделі — проти точних апостеріорних розподілів (похибки спадають як
  1/M; нахили −1.01 … −1.04). Умовна коваріація аналізу за фіксованого прогнозу,
  E[cov X^a | X^f] = (I − KH) B (I − KH)ᵀ + K R Kᵀ, перевіряється тестом (`tests/test_assimilate.py`).
- **Сценарії** ([benchmarks/scenarios.py](benchmarks/scenarios.py)): спарені порівняння на 40 seed
  у twin-експерименті з 95-відсотковими інтервалами геометричних середніх відношень і spread / RMSE:
  час кореляції похибки швидкості заданий правильно, як білий шум, закороткий, задовгий чи сталий;
  стала похибка, оцінена як стала чи як AR(1); локалізація з 20 членами.

## Структура пакета

| Модуль | Вміст |
|---|---|
| `assimilate.py` | `assimilate`, `assimilate_window`, `AssimilationResult` — публічний етап аналізу з необов'язковим log-перетворенням |
| `analysis.py` | `analysis_update` — оновлення Калмана у просторі спостережень (Холецький) |
| `covariance.py` | `estimate_covariance`, `Localization`, `great_circle_distance` |
| `observations.py` | `observation_covariance`, `perturbed_observations`, `Observations` |
| `state.py` | `build_window_state` — скорочений багаточасовий стан вікна згладжувача |
| `cycle.py` | `run_sequential`, `run_cycle`, `plan_cycle` — послідовні цикли з переданою функцією прогнозу |
| `sampling.py` | `GaussianSampler`, `generate_ensemble`, `generate_trajectory`, `ar1_step`, `gaussian_covariance` |
| `reference.py` | `reference_analysis` — незалежний розв'язувач у просторі стану для верифікації |
| `cli.py` | `ensemble-da assimilate` |

## Першоджерело

Пакет реалізує, незалежно від прогнозної моделі, метод аналізу зі статті

Kovalets I. V., Bezhenar R., Maderich V., Shrubkovsky O. (2026). Data assimilation for the POSEIDON-R
compartment model applied to the reconstruction of ¹³⁷Cs in the Black Sea following the Chornobyl
accident. *Computational Geosciences* 30(4), 74. https://doi.org/10.1007/s10596-026-10476-9

## Ліцензія

MIT — див. [LICENSE](LICENSE). Метадані для цитування: [CITATION.cff](CITATION.cff).
