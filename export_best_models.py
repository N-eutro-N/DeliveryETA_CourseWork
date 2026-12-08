#!/usr/bin/env python3
"""
Выгрузка двух лучших моделей из grid_search_summary.json:
  - Модель 1: с лучшим R²
  - Модель 2: с лучшим MSE (среди отличающихся селекторов)

Для каждой модели:
  - переобучается селектор с HP из JSON (т.к. в JSON список признаков обрезан)
  - обучается тестировщик с HP из JSON
  - модель сохраняется в .pkl (joblib)
  - вычисляются средние значения всех признаков
  - формируется JSON с метаданными модели
"""

import os, json, time, random, warnings, gc, joblib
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

warnings.filterwarnings('ignore')


PARQUET_PATH = r"G:\Daniil_work\Б.ПИН.ИИ.24.16\Методы и Алгоритмы ML\data\delivery_eta.parquet"
OUTPUT_DIR   = r"G:\Daniil_work\Б.ПИН.ИИ.24.16\Методы и Алгоритмы ML\output"
GRID_JSON    = r"G:\Daniil_work\Б.ПИН.ИИ.24.16\Методы и Алгоритмы ML\output\grid_search_summary.json"

N_ROWS_SAMPLE  = 500_000
TARGET         = 'delivery_eta_minutes'
RANDOM_STATE   = 42
EVAL_SUBSAMPLE = 50_000
TEST_SIZE      = 0.2

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ---------- Чтение parquet ----------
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
    print(f'Чтение начальных {n_rows} строк ...')
    df = read_rows_range(0, n_rows)
    n_zero = int((df[TARGET] == 0).sum())
    print(f'  Строк с {TARGET}==0: {n_zero}')
    total_dropped = n_zero
    cursor = n_rows
    pf_meta = pq.ParquetFile(PARQUET_PATH).metadata
    while n_zero > 0 and len(df[df[TARGET] != 0]) < n_rows:
        df = df[df[TARGET] != 0].reset_index(drop=True)
        need = n_rows - len(df)
        if need <= 0 or cursor >= pf_meta.num_rows:
            break
        chunk = read_rows_range(cursor, cursor + need + 1000)
        chunk_zero = int((chunk[TARGET] == 0).sum())
        total_dropped += chunk_zero
        df = pd.concat([df, chunk], ignore_index=True)
        df = df[df[TARGET] != 0].reset_index(drop=True)
        n_zero = max(0, n_rows - len(df))
        cursor += need + 1000
    print(f'  Итоговая выборка: {len(df)} строк')
    return df


# ---------- Препроцессинг (как в feature_selection.py) ----------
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


# ---------- Beam Search (как в feature_selection.py) ----------
def beam_search_once(X_tr, X_te, y_tr, y_te, feature_cols, k, beam_width):
    def fit_score(cols):
        if not cols:
            return -np.inf
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE))
        m.fit(X_tr[cols], y_tr)
        pred = m.predict(X_te[cols])
        return r2_score(y_te, pred)

    features = list(feature_cols)
    beam: List[Tuple[frozenset, float]] = [(frozenset(), -np.inf)]
    best_overall: Tuple[frozenset, float] = (frozenset(), -np.inf)
    for _ in range(k):
        candidates = []
        for state, _ in beam:
            for f in (f for f in features if f not in state):
                cols = list(state | {f})
                r2 = fit_score(cols)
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
    return list(best_overall[0])


# ---------- Генетический алгоритм (как в feature_selection.py) ----------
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
    def fit_score(cols):
        if not cols:
            return -np.inf
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE))
        m.fit(X_tr[cols], y_tr)
        pred = m.predict(X_te[cols])
        return r2_score(y_te, pred)

    rng = np.random.RandomState(RANDOM_STATE)
    p = len(feature_cols)
    pop = [random_individual(p, rng) for _ in range(hp['popsize'])]
    best_ind, best_score = None, -np.inf
    pmut = hp['pmut_factor'] / p
    for _ in range(hp['generations']):
        scores = np.array([
            fit_score(ind.selected_features(feature_cols)) - 0.001 * ind.n_features()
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
    return best_ind.selected_features(feature_cols)


# ---------- Обучение тестировщиков ----------
def train_tester_model(tester: str, tester_hp: Dict, X_tr, y_tr):
    """Создаёт и обучает модель-тестировщик. Возвращает (model, scaler_or_None).
    Все модели используют log1p(target) и StandardScaler для consistency."""
    if tester == 'ridge':
        m = make_pipeline(StandardScaler(),
                          Ridge(random_state=RANDOM_STATE, **tester_hp))
        m.fit(X_tr, np.log1p(y_tr))
        return m, None
    elif tester == 'gb':
        m = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **tester_hp)
        m.fit(X_tr, np.log1p(y_tr))
        return m, None
    elif tester == 'knn':
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        m = KNeighborsRegressor(n_jobs=-1, **tester_hp)
        m.fit(X_tr_s, np.log1p(y_tr))
        return m, scaler
    raise ValueError(f'Unknown tester: {tester}')


def predict_tester(model, scaler, X, tester: str):
    if tester == 'ridge':
        pred = np.expm1(model.predict(X))
    elif tester == 'gb':
        pred = np.expm1(model.predict(X))
    elif tester == 'knn':
        pred = np.expm1(model.predict(scaler.transform(X)))
    else:
        raise ValueError(f'Unknown tester: {tester}')
    return np.clip(pred, 0, None)


# ---------- Получение полного списка признаков ----------
def refit_selector(selector_name: str, selector_hp: Dict,
                   X_tr, X_te, y_tr, y_te, feature_cols) -> List[str]:
    """Заново обучает селектор с указанными HP и возвращает полный список признаков.
    Нужно, т.к. в grid_search_summary.json список признаков обрезан (первые 30 + '...')."""
    print(f'  Переобучение селектора {selector_name} с HP={selector_hp} ...')
    t0 = time.time()
    if selector_name == 'LASSO (L1)':
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        lasso = LassoCV(n_jobs=-1, random_state=RANDOM_STATE, **selector_hp)
        lasso.fit(X_tr_s, y_tr)
        coef = pd.Series(lasso.coef_, index=feature_cols)
        selected = coef[coef != 0].abs().sort_values(ascending=False).index.tolist()
    elif selector_name == 'Beam Search (BFS)':
        selected = beam_search_once(
            X_tr, X_te, y_tr, y_te, feature_cols,
            k=selector_hp['k'], beam_width=selector_hp['beam_width'])
    elif selector_name == 'Genetic algorithm':
        selected = ga_once(X_tr, X_te, y_tr, y_te, feature_cols, selector_hp)
    else:
        raise ValueError(f'Unknown selector: {selector_name}')
    print(f'    Получено {len(selected)} признаков за {time.time()-t0:.1f}с')
    return selected


# ---------- main ----------
def main():
    print('=' * 70)
    print('Выгрузка двух лучших моделей')
    print('=' * 70)

    # 1. Чтение JSON с результатами grid search
    print(f'\nЧтение {GRID_JSON} ...')
    with open(GRID_JSON, 'r', encoding='utf-8') as f:
        grid_data = json.load(f)
    all_exp = grid_data['all_experiments']
    print(f'  Загружено {len(all_exp)} экспериментов')

    # 2. Поиск лучшей по R²
    best_r2 = max(all_exp, key=lambda x: x['r2_test'])
    print(f'\nЛучшая по R²:')
    print(f"  Selector: {best_r2['selector']}, HP: {best_r2['selector_hp']}")
    print(f"  Tester:   {best_r2['tester_model']}, HP: {best_r2['tester_hp']}")
    print(f"  R2={best_r2['r2_test']:.6f}, MSE={best_r2['mse_test']:.6f}")

    # 3. Поиск лучшей по MSE среди ОТЛИЧАЮЩИХСЯ селекторов
    # (если взять просто min(mse), это будет та же модель, что и max(r2))
    other_selectors_exp = [e for e in all_exp
                           if e['selector'] != best_r2['selector']]
    best_mse = min(other_selectors_exp, key=lambda x: x['mse_test'])
    print(f'\nЛучшая по MSE (среди других селекторов):')
    print(f"  Selector: {best_mse['selector']}, HP: {best_mse['selector_hp']}")
    print(f"  Tester:   {best_mse['tester_model']}, HP: {best_mse['tester_hp']}")
    print(f"  R2={best_mse['r2_test']:.6f}, MSE={best_mse['mse_test']:.6f}")

    # 4. Чтение и препроцессинг данных
    print('\nЧтение и подготовка данных ...')
    df = read_clean_sample(N_ROWS_SAMPLE)
    X, y, feature_cols = preprocess(df)
    print(f'  X: {X.shape[0]} x {X.shape[1]}')
    del df; gc.collect()

    X_tr, X_te, y_tr, y_te = make_eval_split(X, y)
    print(f'  Train: {len(X_tr)}, Test: {len(X_te)}')
    del X, y; gc.collect()

    # 5. Обучение и сохранение двух моделей
    models_info = []
    for label, exp in [('best_r2', best_r2), ('best_mse', best_mse)]:
        print(f'\n{"="*70}')
        print(f'Обучение модели "{label}"')
        print(f'{"="*70}')

        selector_name = exp['selector']
        selector_hp = json.loads(exp['selector_hp'])
        tester_name = exp['tester_model']
        tester_hp = json.loads(exp['tester_hp'])

        # 5.1. Получение полного списка признаков
        selected = refit_selector(selector_name, selector_hp,
                                   X_tr, X_te, y_tr, y_te, feature_cols)

        # 5.2. Обучение тестировщика на отобранных признаках
        print(f'  Обучение {tester_name} с HP={tester_hp} на {len(selected)} признаках ...')
        t0 = time.time()
        model, scaler = train_tester_model(tester_name, tester_hp,
                                            X_tr[selected], y_tr)
        train_time = time.time() - t0
        print(f'    Обучено за {train_time:.1f}с')

        # 5.3. Оценка на тесте
        pred = predict_tester(model, scaler, X_te[selected], tester_name)
        r2  = float(r2_score(y_te, pred))
        mse = float(mean_squared_error(y_te, pred))
        mae = float(mean_absolute_error(y_te, pred))
        rmse = float(np.sqrt(mse))
        print(f'  Результат: R2={r2:.6f}, MSE={mse:.6f}, RMSE={rmse:.6f}, MAE={mae:.6f}')

        # 5.4. Сохранение модели
        model_filename = f'model_{label}.pkl'
        model_path = os.path.join(OUTPUT_DIR, model_filename)
        # Сохраняем вместе со scaler и списком признаков
        save_obj = {
            'model': model,
            'scaler': scaler,
            'tester': tester_name,
            'tester_hp': tester_hp,
            'features': selected,
        }
        joblib.dump(save_obj, model_path)
        print(f'  Сохранено: {model_path} ({os.path.getsize(model_path)/1024:.1f} КБ)')

        # 5.5. Средние значения всех признаков (на ВСЕЙ выборке, не только train)
        # Перечитываем данные для вычисления средних по полному набору
        # (используем тот же препроцессинг, что и для обучения)
        # Уже нет df, но мы можем взять из X_tr+X_te
        all_X = pd.concat([X_tr, X_te], ignore_index=True)
        all_y = pd.concat([y_tr, y_te], ignore_index=True)

        # Средние значения признаков модели
        feature_stats = {}
        for f in selected:
            vals = all_X[f]
            feature_stats[f] = {
                'mean':   float(vals.mean()),
                'std':    float(vals.std()),
                'min':    float(vals.min()),
                'max':    float(vals.max()),
                'median': float(vals.median()),
            }

        # Целевая переменная (для справки)
        target_stats = {
            'mean':   float(all_y.mean()),
            'std':    float(all_y.std()),
            'min':    float(all_y.min()),
            'max':    float(all_y.max()),
            'median': float(all_y.median()),
        }

        models_info.append({
            'label': label,
            'criterion': 'best R²' if label == 'best_r2' else 'best MSE (among other selectors)',
            'selector': {
                'name': selector_name,
                'hyperparameters': selector_hp,
            },
            'tester': {
                'name': tester_name,
                'hyperparameters': tester_hp,
                'target_transform': 'log1p (np.log1p для обучения, np.expm1 для предсказания)',
            },
            'n_features': len(selected),
            'features': selected,
            'feature_statistics': feature_stats,
            'target_statistics': target_stats,
            'metrics_on_test': {
                'r2':   r2,
                'mse':  mse,
                'rmse': rmse,
                'mae':  mae,
            },
            'training_time_sec': train_time,
            'model_file': model_filename,
            'random_state': RANDOM_STATE,
            'eval_subsample': EVAL_SUBSAMPLE,
            'test_size': TEST_SIZE,
        })

    # 6. Сохранение общего JSON с метаданными обеих моделей
    output = {
        'description': 'Две лучшие модели по результатам grid_search_summary.json',
        'random_state': RANDOM_STATE,
        'target': TARGET,
        'n_rows_sample': N_ROWS_SAMPLE,
        'models': models_info,
    }
    json_path = os.path.join(OUTPUT_DIR, 'best_models_info.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f'\nМетаданные моделей сохранены: {json_path}')

    # 7. Краткий вывод
    print('\n' + '=' * 70)
    print('ИТОГ ВЫГРУЗКИ')
    print('=' * 70)
    for m in models_info:
        print(f'\n[{m["label"]}] — {m["criterion"]}')
        print(f'  Селектор:   {m["selector"]["name"]} (HP: {m["selector"]["hyperparameters"]})')
        print(f'  Тестировщик: {m["tester"]["name"]} (HP: {m["tester"]["hyperparameters"]})')
        print(f'  Признаков:  {m["n_features"]}')
        print(f'  R2={m["metrics_on_test"]["r2"]:.4f}, '
              f'MSE={m["metrics_on_test"]["mse"]:.4f}, '
              f'RMSE={m["metrics_on_test"]["rmse"]:.4f}')
        print(f'  Файл модели: {m["model_file"]}')
        print(f'  Топ-5 признаков по среднему:')
        sorted_feats = sorted(m['feature_statistics'].items(),
                              key=lambda x: -abs(x[1]['mean']))[:5]
        for fname, st in sorted_feats:
            print(f'    {fname}: mean={st["mean"]:.4f}, std={st["std"]:.4f}')
    print('=' * 70)


if __name__ == '__main__':
    main()
