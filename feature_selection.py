import os, json, time, random, warnings, gc, itertools
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LassoCV, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')


PARQUET_PATH = r"G:\Daniil_work\Б.ПИН.ИИ.24.16\Методы и Алгоритмы ML\data\delivery_eta.parquet"
OUTPUT_DIR   = r"G:\Daniil_work\Б.ПИН.ИИ.24.16\Методы и Алгоритмы ML\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_ROWS_SAMPLE = 500_000
TARGET        = 'delivery_eta_minutes'
RANDOM_STATE  = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

EVAL_SUBSAMPLE = 50_000
TEST_SIZE      = 0.2

# Сетки гиперпараметров селекторов
LASSO_GRID = {
    'n_alphas':  [50, 100],
    'cv':        [3, 5],
    'max_iter':  [1000, 2000],
}
BEAM_GRID = {
    'k':          [10, 15],
    'beam_width': [3, 5],
}
GA_GRID = {
    'popsize':        [20, 30],
    'generations':    [10, 15],
    'pmut_factor':    [1.0, 2.0],
    'crossover_rate': [0.9],
    'elitism':        [2],
}
# Сетки моделей-тестировщиков
RIDGE_GRID = {
    'alpha': [0.1, 1.0, 10.0],
}
GB_GRID = {
    'max_iter':         [100, 200],
    'max_depth':        [4, 6],
    'learning_rate':    [0.05, 0.1],
    'l2_regularization':[1.0, 5.0],
}
KNN_GRID = {
    'n_neighbors': [15, 25],
    'weights':     ['distance'],
    'p':           [1, 2],
}


def grid_combos(grid: Dict[str, list]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    return [dict(zip(keys, vals))
            for vals in itertools.product(*[grid[k] for k in keys])]


def read_rows_range(start: int, end: int) -> pd.DataFrame:
    pf = pq.ParquetFile(PARQUET_PATH)
    n_rg = pf.metadata.num_row_groups
    rg_sizes = [pf.metadata.row_group(i).num_rows for i in range(n_rg)]
    rg_starts = [0]
    for s in rg_sizes[:-1]:
        rg_starts.append(rg_starts[-1] + s)
    first_rg = 0
    while first_rg + 1 < n_rg and rg_starts[first_rg + 1] <= start:
        first_rg += 1
    last_rg = first_rg
    while last_rg + 1 < n_rg and rg_starts[last_rg + 1] < end:
        last_rg += 1
    pieces = []
    for rg_idx in range(first_rg, last_rg + 1):
        table = pf.read_row_group(rg_idx)
        n = table.num_rows
        local_start = rg_starts[rg_idx]
        s = max(0, start - local_start)
        e = min(n, end - local_start)
        if s > 0 or e < n:
            table = table.slice(s, e - s)
        pieces.append(table)
    return pa.concat_tables(pieces).to_pandas()


def read_clean_sample(n_rows: int) -> pd.DataFrame:
    """Читает первые n_rows строк; удаляет строки с target==0; дочитывает
    следующие строки, пока выборка не достигнет n_rows."""
    print(f'Чтение начальных {n_rows} строк ...')
    df = read_rows_range(0, n_rows)
    n_zero = int((df[TARGET] == 0).sum())
    print(f'  Строк с {TARGET}==0: {n_zero} ({n_zero/len(df)*100:.2f}%)')

    total_dropped = n_zero
    cursor = n_rows
    pf_meta = pq.ParquetFile(PARQUET_PATH).metadata
    while n_zero > 0 and len(df[df[TARGET] != 0]) < n_rows:
        df = df[df[TARGET] != 0].reset_index(drop=True)
        need = n_rows - len(df)
        if need <= 0:
            break
        if cursor >= pf_meta.num_rows:
            print('  Достигнут конец parquet, добор остановлен.')
            break
        chunk = read_rows_range(cursor, cursor + need + 1000)
        chunk_zero = int((chunk[TARGET] == 0).sum())
        total_dropped += chunk_zero
        print(f'  Добор: прочитано {len(chunk)} строк, из них {chunk_zero} с target==0')
        df = pd.concat([df, chunk], ignore_index=True)
        df = df[df[TARGET] != 0].reset_index(drop=True)
        n_zero = max(0, n_rows - len(df))
        cursor += need + 1000

    print(f'  Итоговая выборка: {len(df)} строк (всего удалено target==0: {total_dropped})')
    return df


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    df = df.copy()
    if 'timestamp' in df.columns:
        ts = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour']      = ts.dt.hour.fillna(-1).astype('float32')
        df['dayofweek'] = ts.dt.dayofweek.fillna(-1).astype('float32')
        df['is_weekend'] = (ts.dt.dayofweek >= 5).astype('int8').astype('float32')
        df = df.drop(columns=['timestamp'])
    miss = df.isna().mean()
    df = df.drop(columns=miss[miss > 0.70].index.tolist())
    y = df[TARGET].astype('float64')
    df = df.drop(columns=[TARGET])
    nunique = df.nunique()
    df = df.drop(columns=nunique[nunique <= 1].index.tolist())
    for c in df.columns:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    feature_cols = [c for c in df.columns
                    if pd.api.types.is_numeric_dtype(df[c])]
    X = df[feature_cols].astype('float32')
    return X, y, feature_cols


def make_eval_split(X: pd.DataFrame, y: pd.Series):
    if len(X) > EVAL_SUBSAMPLE:
        idx = np.random.RandomState(RANDOM_STATE).choice(
            len(X), EVAL_SUBSAMPLE, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def fit_score(X_tr, X_te, y_tr, y_te, cols: List[str]) -> Tuple[float, float]:
    """Ridge внутри селекторов (без log1p - для скорости)."""
    if not cols:
        return -np.inf, np.inf
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE))
    m.fit(X_tr[cols], y_tr)
    pred = m.predict(X_te[cols])
    return r2_score(y_te, pred), mean_squared_error(y_te, pred)


def fit_ridge(X_tr, X_te, y_tr, y_te, cols, alpha=1.0):
    """Ridge-тестировщик с log1p target (честное сравнение с GB/kNN)."""
    if not cols:
        return -np.inf, np.inf
    m = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=RANDOM_STATE))
    m.fit(X_tr[cols], np.log1p(y_tr))
    pred = np.expm1(m.predict(X_te[cols]))
    pred = np.clip(pred, 0, None)
    return r2_score(y_te, pred), mean_squared_error(y_te, pred)


def fit_gb(X_tr, X_te, y_tr, y_te, cols, params):
    if not cols:
        return -np.inf, np.inf
    m = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **params)
    m.fit(X_tr[cols], np.log1p(y_tr))
    pred = np.expm1(m.predict(X_te[cols]))
    pred = np.clip(pred, 0, None)
    return r2_score(y_te, pred), mean_squared_error(y_te, pred)


def fit_knn(X_tr, X_te, y_tr, y_te, cols, params):
    if not cols:
        return -np.inf, np.inf
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[cols])
    X_te_s = scaler.transform(X_te[cols])
    m = KNeighborsRegressor(n_jobs=-1, **params)
    m.fit(X_tr_s, np.log1p(y_tr))
    pred = np.expm1(m.predict(X_te_s))
    pred = np.clip(pred, 0, None)
    return r2_score(y_te, pred), mean_squared_error(y_te, pred)


# ---------- Метод 1: LASSO с grid search ----------
def lasso_select_grid(X_tr, X_te, y_tr, y_te, feature_cols) -> List[dict]:
    results = []
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    for hp in grid_combos(LASSO_GRID):
        t0 = time.time()
        lasso = LassoCV(n_jobs=-1, random_state=RANDOM_STATE, **hp)
        lasso.fit(X_tr_s, y_tr)
        elapsed = time.time() - t0
        coef = pd.Series(lasso.coef_, index=feature_cols)
        selected = coef[coef != 0].abs().sort_values(ascending=False).index.tolist()
        r2, mse = fit_score(X_tr, X_te, y_tr, y_te, selected) if selected else (-np.inf, np.inf)
        print(f'  LASSO hp={hp}: {len(selected)} признаков, alpha={lasso.alpha_:.4f}, '
              f'R2={r2:.4f}, {elapsed:.1f}с')
        results.append({
            'method': 'LASSO (L1)',
            'hp': hp,
            'alpha_chosen': float(lasso.alpha_),
            'selected': selected,
            'n_selected': len(selected),
            'ridge_r2': r2,
            'ridge_mse': mse,
            'time_sec': elapsed,
        })
    return results


# ---------- Метод 2: Beam Search с grid search ----------
def beam_search_once(X_tr, X_te, y_tr, y_te, feature_cols, k, beam_width):
    features = list(feature_cols)
    beam: List[Tuple[frozenset, float]] = [(frozenset(), -np.inf)]
    best_overall: Tuple[frozenset, float] = (frozenset(), -np.inf)
    for _ in range(k):
        candidates = []
        for state, _ in beam:
            for f in (f for f in features if f not in state):
                cols = list(state | {f})
                r2, _ = fit_score(X_tr, X_te, y_tr, y_te, cols)
                candidates.append((state | {f}, r2))
        if not candidates:
            break
        candidates.sort(key=lambda x: x[1], reverse=True)
        seen, new_beam = set(), []
        for state, r2 in candidates:
            key = frozenset(state)
            if key in seen:
                continue
            seen.add(key)
            new_beam.append((key, r2))
            if len(new_beam) >= beam_width:
                break
        beam = new_beam
        if beam[0][1] > best_overall[1]:
            best_overall = beam[0]
    return best_overall


def beam_search_grid(X_tr, X_te, y_tr, y_te, feature_cols) -> List[dict]:
    results = []
    for hp in grid_combos(BEAM_GRID):
        t0 = time.time()
        best_state, _ = beam_search_once(
            X_tr, X_te, y_tr, y_te, feature_cols,
            k=hp['k'], beam_width=hp['beam_width'])
        elapsed = time.time() - t0
        selected = list(best_state)
        r2, mse = fit_score(X_tr, X_te, y_tr, y_te, selected) if selected else (-np.inf, np.inf)
        print(f'  Beam hp={hp}: {len(selected)} признаков, R2={r2:.4f}, {elapsed:.1f}с')
        results.append({
            'method': 'Beam Search (BFS)',
            'hp': hp,
            'selected': selected,
            'n_selected': len(selected),
            'ridge_r2': r2,
            'ridge_mse': mse,
            'time_sec': elapsed,
        })
    return results


# ---------- Метод 3: Генетический алгоритм с grid search ----------
class Individual:
    __slots__ = ('chrom',)
    def __init__(self, chrom: np.ndarray):
        self.chrom = chrom
    def selected_features(self, feature_cols) -> List[str]:
        return [feature_cols[i] for i, b in enumerate(self.chrom) if b == 1]
    def n_features(self) -> int:
        return int(self.chrom.sum())


def random_individual(p, rng, min_feats=5, max_feats=40):
    n = rng.randint(min_feats, max_feats + 1)
    chrom = np.zeros(p, dtype=np.int8)
    chrom[rng.choice(p, size=n, replace=False)] = 1
    return Individual(chrom)


def tournament(pop, scores, k=3, rng=None):
    rng = rng or np.random
    c = rng.choice(len(pop), size=k, replace=False)
    best = c[0]
    for x in c[1:]:
        if scores[x] > scores[best]:
            best = x
    return pop[best]


def one_point_crossover(p1, p2, rng):
    p = len(p1.chrom)
    if p < 2:
        return p1, p2
    pt = rng.randint(1, p)
    return (Individual(np.concatenate([p1.chrom[:pt], p2.chrom[pt:]])),
            Individual(np.concatenate([p2.chrom[:pt], p1.chrom[pt:]])))


def mutate(ind, pmut, rng):
    chrom = ind.chrom.copy()
    flip = rng.random(len(chrom)) < pmut
    chrom[flip] = 1 - chrom[flip]
    if chrom.sum() == 0:
        chrom[rng.randint(len(chrom))] = 1
    return Individual(chrom)


def ga_once(X_tr, X_te, y_tr, y_te, feature_cols, hp):
    rng = np.random.RandomState(RANDOM_STATE)
    p = len(feature_cols)
    pop = [random_individual(p, rng) for _ in range(hp['popsize'])]
    best_ind, best_score = None, -np.inf
    pmut = hp['pmut_factor'] / p
    for _ in range(hp['generations']):
        scores = np.array([
            fit_score(X_tr, X_te, y_tr, y_te, ind.selected_features(feature_cols))[0]
            - 0.001 * ind.n_features()
            for ind in pop
        ])
        gen_best = int(np.argmax(scores))
        if scores[gen_best] > best_score:
            best_score = scores[gen_best]
            best_ind = pop[gen_best]
        elites_idx = np.argsort(scores)[-hp['elitism']:]
        new_pop = [pop[i] for i in elites_idx]
        while len(new_pop) < hp['popsize']:
            p1 = tournament(pop, scores, k=3, rng=rng)
            p2 = tournament(pop, scores, k=3, rng=rng)
            if rng.random() < hp['crossover_rate']:
                c1, c2 = one_point_crossover(p1, p2, rng)
            else:
                c1, c2 = p1, p2
            new_pop.append(mutate(c1, pmut, rng))
            if len(new_pop) < hp['popsize']:
                new_pop.append(mutate(c2, pmut, rng))
        pop = new_pop
    return best_ind


def ga_grid(X_tr, X_te, y_tr, y_te, feature_cols) -> List[dict]:
    results = []
    for hp in grid_combos(GA_GRID):
        t0 = time.time()
        best_ind = ga_once(X_tr, X_te, y_tr, y_te, feature_cols, hp)
        elapsed = time.time() - t0
        selected = best_ind.selected_features(feature_cols)
        r2, mse = fit_score(X_tr, X_te, y_tr, y_te, selected) if selected else (-np.inf, np.inf)
        print(f'  GA hp={hp}: {len(selected)} признаков, R2={r2:.4f}, {elapsed:.1f}с')
        results.append({
            'method': 'Genetic algorithm',
            'hp': hp,
            'selected': selected,
            'n_selected': len(selected),
            'ridge_r2': r2,
            'ridge_mse': mse,
            'time_sec': elapsed,
        })
    return results


# ---------- Grid search моделей-тестировщиков на фиксированном наборе ----------
def tester_grid_search(X_tr, X_te, y_tr, y_te, cols) -> List[dict]:
    rows = []
    for hp in grid_combos(RIDGE_GRID):
        t0 = time.time()
        r2, mse = fit_ridge(X_tr, X_te, y_tr, y_te, cols, alpha=hp['alpha'])
        elapsed = time.time() - t0
        rows.append({'tester': 'ridge', 'hp': hp, 'r2': r2, 'mse': mse, 'time': elapsed})
    for hp in grid_combos(GB_GRID):
        t0 = time.time()
        r2, mse = fit_gb(X_tr, X_te, y_tr, y_te, cols, hp)
        elapsed = time.time() - t0
        rows.append({'tester': 'gb', 'hp': hp, 'r2': r2, 'mse': mse, 'time': elapsed})
    for hp in grid_combos(KNN_GRID):
        t0 = time.time()
        r2, mse = fit_knn(X_tr, X_te, y_tr, y_te, cols, hp)
        elapsed = time.time() - t0
        rows.append({'tester': 'knn', 'hp': hp, 'r2': r2, 'mse': mse, 'time': elapsed})
    return rows


# ---------- main ----------
def main():
    print('=' * 70)
    print('Отбор признаков с перебором гиперпараметров (вариант 8)')
    print(f'Random state: {RANDOM_STATE}')
    print('=' * 70)

    # Чтение и очистка выборки (удаление target==0 с автодобором)
    df = read_clean_sample(N_ROWS_SAMPLE)

    # Сохранение очищенной выборки
    out_csv = os.path.join(OUTPUT_DIR, 'delivery_eta_clean_500k.csv')
    if not os.path.exists(out_csv):
        print(f'Сохранение очищенной выборки в {out_csv} ...')
        df.to_csv(out_csv, index=False, chunksize=50_000)
        print(f'  сохранено ({os.path.getsize(out_csv)/(1024*1024):.1f} МБ)')

    # Предобработка
    print('\nПредобработка ...')
    X, y, feature_cols = preprocess(df)
    print(f'  Размер X: {X.shape[0]} x {X.shape[1]}')
    print(f'  Целевая: min={y.min():.3f}, max={y.max():.3f}, '
          f'mean={y.mean():.3f}, median={y.median():.3f}, skew={y.skew():.3f}')
    del df; gc.collect()

    # Подвыборка для селекторов
    print('\nСоздание обучающей/тестовой выборки (подвыборка для селекторов) ...')
    X_tr, X_te, y_tr, y_te = make_eval_split(X, y)
    print(f'  Train: {len(X_tr)} строк, Test: {len(X_te)} строк')
    del X, y; gc.collect()

    # Фаза 1: Отбор признаков с grid search
    print('\n' + '=' * 70)
    print('ФАЗА 1: Отбор признаков с перебором гиперпараметров')
    print('=' * 70)

    print('\n--- Метод 1: LASSO (L1) ---')
    lasso_results = lasso_select_grid(X_tr, X_te, y_tr, y_te, feature_cols)

    print('\n--- Метод 2: Beam Search (BFS) ---')
    beam_results = beam_search_grid(X_tr, X_te, y_tr, y_te, feature_cols)

    print('\n--- Метод 3: Генетический алгоритм ---')
    ga_results = ga_grid(X_tr, X_te, y_tr, y_te, feature_cols)

    all_selector_results = lasso_results + beam_results + ga_results

    # Фаза 2: Модели-тестировщики с grid search на каждом отобранном наборе
    print('\n' + '=' * 70)
    print('ФАЗА 2: Модели-тестировщики с перебором гиперпараметров')
    print('=' * 70)

    full_rows = []
    for sr in all_selector_results:
        print(f"\n--- Тестировщики для '{sr['method']}' hp={sr['hp']} "
              f"({sr['n_selected']} признаков) ---")
        tester_rows = tester_grid_search(X_tr, X_te, y_tr, y_te, sr['selected'])
        for tr in tester_rows:
            print(f"  {tr['tester']:>6} hp={tr['hp']}: R2={tr['r2']:.4f}, "
                  f"MSE={tr['mse']:.4f}, {tr['time']:.1f}с")
            full_rows.append({
                'selector': sr['method'],
                'selector_hp': json.dumps(sr['hp'], ensure_ascii=False),
                'n_features': sr['n_selected'],
                'tester_model': tr['tester'],
                'tester_hp': json.dumps(tr['hp'], ensure_ascii=False),
                'r2_test': tr['r2'],
                'mse_test': tr['mse'],
                'rmse_test': float(np.sqrt(tr['mse'])),
                'time_sec': tr['time'],
                'selected_features': '; '.join(sr['selected'][:30]) +
                                     ('...' if len(sr['selected']) > 30 else ''),
            })

    # Сохранение полной таблицы
    full_df = pd.DataFrame(full_rows)
    full_csv = os.path.join(OUTPUT_DIR, 'grid_search_full.csv')
    full_df.to_csv(full_csv, index=False, encoding='utf-8-sig')
    print(f'\nПолная таблица сохранена в {full_csv}')

    # Сохранение лучших наборов признаков (по лучшему R² среди тестировщиков)
    print('\nСохранение лучших наборов признаков ...')
    for method in ['LASSO (L1)', 'Beam Search (BFS)', 'Genetic algorithm']:
        method_rows = [r for r in full_rows if r['selector'] == method]
        if not method_rows:
            continue
        best = max(method_rows, key=lambda r: r['r2_test'])
        # Найти исходный selector_result с этим hp
        sel = next(s for s in all_selector_results
                   if s['method'] == method
                   and json.dumps(s['hp'], ensure_ascii=False) == best['selector_hp'])
        safe = method.split(' ')[0].lower()
        path = os.path.join(OUTPUT_DIR, f'features_{safe}.csv')
        pd.DataFrame({'feature': sel['selected']}).to_csv(path, index=False)
        print(f'  {method}: лучший R2={best["r2_test"]:.4f} '
              f'({best["tester_model"]}), {best["n_features"]} признаков → {path}')

    # Финальная полная таблица сравнения
    print('\n' + '=' * 130)
    print('ПОЛНАЯ ТАБЛИЦА СРАВНЕНИЯ (все комбинации гиперпараметров)')
    print('=' * 130)
    print(f'{"Селектор":<22}{"#пр":>4}{"Модель":>8}'
          f'{"R2":>9}{"MSE":>10}{"RMSE":>9}{"время,с":>9}'
          f'  HP селектора / HP модели')
    print('-' * 130)
    for r in sorted(full_rows, key=lambda r: -r['r2_test']):
        print(f'{r["selector"]:<22}{r["n_features"]:>4}{r["tester_model"]:>8}'
              f'{r["r2_test"]:>9.4f}{r["mse_test"]:>10.4f}'
              f'{r["rmse_test"]:>9.4f}{r["time_sec"]:>9.1f}'
              f'  {r["selector_hp"]} / {r["tester_hp"]}')
    print('=' * 130)

    # Топ-10
    print('\n' + '=' * 90)
    print('ТОП-10 КОНФИГУРАЦИЙ ПО R²')
    print('=' * 90)
    print(f'{"#":<3}{"Селектор":<22}{"#пр":>4}{"Модель":>8}'
          f'{"R2":>9}{"RMSE":>9}{"время,с":>9}')
    print('-' * 90)
    for i, r in enumerate(sorted(full_rows, key=lambda r: -r['r2_test'])[:10], 1):
        print(f'{i:<3}{r["selector"]:<22}{r["n_features"]:>4}'
              f'{r["tester_model"]:>8}'
              f'{r["r2_test"]:>9.4f}{r["rmse_test"]:>9.4f}{r["time_sec"]:>9.1f}')
    print('=' * 90)

    # Лучшая комбинация для каждого селектора
    print('\n' + '=' * 90)
    print('ЛУЧШАЯ КОМБИНАЦИЯ (СЕЛЕКТОР × МОДЕЛЬ) ДЛЯ КАЖДОГО МЕТОДА ОТБОРА')
    print('=' * 90)
    for method in ['LASSO (L1)', 'Beam Search (BFS)', 'Genetic algorithm']:
        method_rows = [r for r in full_rows if r['selector'] == method]
        if not method_rows:
            continue
        best = max(method_rows, key=lambda r: r['r2_test'])
        print(f'\n{method}:')
        print(f'  HP селектора: {best["selector_hp"]}')
        print(f'  Кол-во признаков: {best["n_features"]}')
        print(f'  Лучшая модель: {best["tester_model"]}')
        print(f'  HP модели:    {best["tester_hp"]}')
        print(f'  R2:   {best["r2_test"]:.4f}')
        print(f'  MSE:  {best["mse_test"]:.4f}')
        print(f'  RMSE: {best["rmse_test"]:.4f}')
        print(f'  Время: {best["time_sec"]:.1f}с')
    print('=' * 90)

    # Сохранение JSON
    summary = {
        'random_state': RANDOM_STATE,
        'n_rows_sample': N_ROWS_SAMPLE,
        'eval_subsample': EVAL_SUBSAMPLE,
        'features_after_preprocess': len(feature_cols),
        'grids': {
            'LASSO': LASSO_GRID, 'BEAM': BEAM_GRID, 'GA': GA_GRID,
            'RIDGE': RIDGE_GRID, 'GB': GB_GRID, 'KNN': KNN_GRID,
        },
        'best_per_selector': {
            method: max(
                [r for r in full_rows if r['selector'] == method],
                key=lambda r: r['r2_test']
            )
            for method in ['LASSO (L1)', 'Beam Search (BFS)', 'Genetic algorithm']
        },
        'top_5_overall': sorted(full_rows, key=lambda r: -r['r2_test'])[:5],
        'all_experiments': full_rows,
    }
    summary_path = os.path.join(OUTPUT_DIR, 'grid_search_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f'\nСводка сохранена в {summary_path}')

    # Сводка по grid-ам
    print('\n' + '=' * 70)
    print('ИТОГИ ПЕРЕБОРА')
    print('=' * 70)
    n_lasso = len(grid_combos(LASSO_GRID))
    n_beam  = len(grid_combos(BEAM_GRID))
    n_ga    = len(grid_combos(GA_GRID))
    n_ridge = len(grid_combos(RIDGE_GRID))
    n_gb    = len(grid_combos(GB_GRID))
    n_knn   = len(grid_combos(KNN_GRID))
    n_sel = n_lasso + n_beam + n_ga
    n_test = n_ridge + n_gb + n_knn
    print(f'  LASSO: {n_lasso} конфигураций')
    print(f'  Beam:  {n_beam} конфигураций')
    print(f'  GA:    {n_ga} конфигураций')
    print(f'  Всего селекторов: {n_sel}')
    print(f'  Ridge тестировщиков: {n_ridge}')
    print(f'  GB тестировщиков:    {n_gb}')
    print(f'  kNN тестировщиков:   {n_knn}')
    print(f'  Всего тестировщиков на набор: {n_test}')
    print(f'  ВСЕГО ЭКСПЕРИМЕНТОВ: {n_sel * n_test}')
    print(f'  Фактически проведено: {len(full_rows)}')
    print('=' * 70)


if __name__ == '__main__':
    main()
