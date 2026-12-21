"""Capa de decisión de la tesis: intervalos simultáneos y umbral práctico.

La tesis decide con una regla de tres vías (``tesis/capitulos/capitulo4.tex``,
``sec:metodologia-diseno``): para cada comparación se calcula el intervalo
$t$ pareado de la diferencia de medias con nivel ``1 - 0.05 / m``, donde la
familia reúne todas las comparaciones con prueba de hipótesis de un
experimento en las dos métricas primarias. El intervalo se clasifica en
cuatro categorías:

- ``A``: entero por encima de ``+0.01``; el primer sistema supera al segundo.
- ``B``: entero por debajo de ``-0.01``; el segundo sistema supera al primero.
- ``E``: entero dentro de ``(-0.01, +0.01)``; equivalencia práctica.
- ``?``: cruza un límite; no afirmamos ni diferencia ni equivalencia.

Este script **no repite ninguna recuperación, fusión ni reordenamiento**.
Reconstruye el error estándar exacto a partir del estadístico ``t`` (o del
intervalo del 95 %) que ya está archivado en ``results/evaluation/*.csv`` y
vuelve a formar el intervalo con el nivel corregido. Es la fuente de las
tablas confirmatorias de la tesis y del análisis de sensibilidad al umbral;
conserva además la prueba de permutación, que la tesis ya no reporta.

Salidas (en ``results/evaluation/``):

- ``decisiones.csv``: E1 (6 pares x 2 métricas; solo CombMNZ confirmatoria),
  E2 (15 pares x 2) y E3 (3 pares x 2), con ``decision`` y ``lectura``.
- ``clasificacion-tres-vias.csv``: las 38 comparaciones confirmatorias.
- ``sensibilidad-umbral.csv``: las 38 comparaciones para cada umbral de
  ``THRESHOLDS``.
- ``permutacion.csv``: 38 comparaciones confirmatorias con el valor $p$ de la
  prueba $t$ y el de la prueba de permutación al nivel ``0.05 / m``; se
  conserva en el repositorio, pero la tesis no la usa.
- ``e1_bm25.csv``: los 31 pares de añadir ``BM25`` con CombMNZ.
- ``conteos.csv``: conteos de ganancias (P3), pares de BM25 (P4) y el
  Recall@100 de ``BM25`` y ``splade-v3`` (P5).

Uso (desde ``ir-spanish/``)::

    python3 analysis/decisiones-confirmatorias.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import NormalDist

ALPHA = 0.05
THRESHOLD = 0.01
N_QUERIES = 170_055

# Familia = comparaciones con prueba de hipótesis de un experimento en las dos
# métricas primarias.
M = {"E1": 2, "E2": 30, "E3": 6}

# Márgenes del análisis de sensibilidad; 0.01 es el primario.
THRESHOLDS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)

LECTURA = {
    "A": "supera",
    "B": "es_superado",
    "E": "equivalente",
    "?": "indeterminado",
    "": "",
}

E1_ORDER = ("CombMNZ", "RBC", "RRF", "Condorcet", "BordaFuse", "ISR")
E2_ORDER = ("CombMNZ", "RBC", "RRF", "Condorcet", "BordaFuse", "ISR")

DISPLAY = {
    "CombMNZ": "CombMNZ",
    "RBC": "RBC",
    "RRF": "RRF",
    "Condorcet": "Condorcet",
    "BordaFuse": "BordaFuse",
    "ISR": "ISR",
}

E3_DISPLAY = {
    "bge-reranker-v2-m3": r"\cod{bge-reranker-v2-m3}",
    "jina-reranker-v3": r"\cod{jina-reranker-v3}",
    "jina-colbert-v2": r"\cod{jina-colbert-v2}",
}

MODEL_ORDER = ("bm25", "splade-v3", "qwen3-0.6b", "e5-large", "bge-m3", "jina-v5-small")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / "results" / "evaluation"

try:  # El servidor tiene scipy; el Mac puede no tenerlo.
    from scipy import stats

    def _quantile(level: float, df: int) -> float:
        return float(stats.t.ppf(level, df))

except Exception:  # pragma: no cover - depende del entorno
    _NORMAL = NormalDist()

    def _quantile(level: float, df: int) -> float:
        # Con df > 1e5 el cuantil t coincide con el normal en la precisión
        # que reportamos (4 o 5 decimales).
        return _NORMAL.inv_cdf(level)


def read_csv(name: str) -> list[dict[str, str]]:
    with open(RESULTS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fnum(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value is None or value == "":
        return None
    return float(value)


def standard_error(row: dict[str, str]) -> float:
    """Error estándar de la diferencia a partir del estadístico t o del IC 95 %."""
    diff = fnum(row, "diff")
    t_stat = fnum(row, "t_stat")
    if diff is not None and t_stat:
        return abs(diff / t_stat)
    low = fnum(row, "ci_low")
    high = fnum(row, "ci_high")
    n = int(float(row["n_queries"]))
    if diff is not None and low is not None and high is not None:
        return (high - low) / (2.0 * _quantile(0.975, n - 1))
    raise ValueError(f"No puedo reconstruir el error estándar de {row}")


def adjusted_interval(row: dict[str, str], m: int) -> tuple[float, float]:
    diff = float(row["diff"])
    se = standard_error(row)
    n = int(float(row["n_queries"]))
    half = _quantile(1.0 - (ALPHA / m) / 2.0, n - 1) * se
    return diff - half, diff + half


def classify(low: float, high: float, threshold: float = THRESHOLD) -> str:
    """Clasifica el intervalo en A/B/E/? con el margen indicado."""
    if low > threshold:
        return "A"
    if high < -threshold:
        return "B"
    if low > -threshold and high < threshold:
        return "E"
    return "?"


def lectura(decision: str) -> str:
    return LECTURA[decision]


def level(m: int) -> float:
    return 1.0 - ALPHA / m


def pair_row(rows: list[dict[str, str]], first: str, second: str) -> tuple[dict[str, str], int]:
    for row in rows:
        if row["run_a"] == first and row["run_b"] == second:
            return row, 1
        if row["run_a"] == second and row["run_b"] == first:
            return row, -1
    raise SystemExit(f"No encontré el par {first}--{second}")


def row_decision(row: dict[str, str], sign: int, m: int) -> tuple[float, float, float, str]:
    diff = sign * float(row["diff"])
    se = standard_error(row)
    n = int(float(row["n_queries"]))
    half = _quantile(1.0 - (ALPHA / m) / 2.0, n - 1) * se
    low, high = diff - half, diff + half
    return diff, low, high, classify(low, high)


def e1_rows() -> list[dict[str, object]]:
    principal = read_csv("e1.csv")[0]
    recall = {row["fusion"]: row for row in read_csv("e1_recall.csv")}
    e2 = read_csv("e2_holm.csv")
    jina_mean = float(principal["mean_b"])

    means: dict[str, float] = {"CombMNZ": float(principal["mean_a"])}
    for row in e2:
        if row["run_a"] == "CombMNZ":
            means[row["run_b"]] = float(row["mean_b"])
        elif row["run_b"] == "CombMNZ":
            means[row["run_a"]] = float(row["mean_a"])
    for name in E1_ORDER:
        if name not in means:
            raise SystemExit(f"Falta la media de {name} en E2")

    out: list[dict[str, object]] = []
    for name in E1_ORDER:
        confirmatory = name == "CombMNZ"

        # nDCG@10: la media de las corridas frente a jina-v5-small.
        ndcg_delta = means[name] - jina_mean
        if confirmatory:
            diff = float(principal["diff"])
            low, high = adjusted_interval(principal, M["E1"])
            ndcg_decision = classify(low, high)
        else:
            diff = ndcg_delta
            low = high = ""
            ndcg_decision = ""
        out.append(
            {
                "experiment": "E1",
                "comparison": f"{name} vs. jina-v5-small",
                "metric": "nDCG@10",
                "m": M["E1"],
                "level": level(M["E1"]),
                "diff": ndcg_delta,
                "ci_low": low,
                "ci_high": high,
                "decision": ndcg_decision,
                "lectura": lectura(ndcg_decision),
                "confirmatoria": confirmatory,
            }
        )

        # Recall@100: el CSV ya trae las seis diferencias.
        row = recall[name]
        diff = float(row["diff"])
        if confirmatory:
            low, high = adjusted_interval(row, M["E1"])
            recall_decision = classify(low, high)
        else:
            low = high = ""
            recall_decision = ""
        out.append(
            {
                "experiment": "E1",
                "comparison": f"{name} vs. jina-v5-small",
                "metric": "Recall@100",
                "m": M["E1"],
                "level": level(M["E1"]),
                "diff": diff,
                "ci_low": low,
                "ci_high": high,
                "decision": recall_decision,
                "lectura": lectura(recall_decision),
                "confirmatoria": confirmatory,
            }
        )
    return out


def e2_rows() -> list[dict[str, object]]:
    sources = {
        "nDCG@10": read_csv("e2_holm.csv"),
        "Recall@100": read_csv("e2_holm_recall.csv"),
    }
    out: list[dict[str, object]] = []
    for metric, rows in sources.items():
        if len(rows) != 15:
            raise SystemExit(f"E2 {metric}: se esperaban 15 pares y hay {len(rows)}")
        for index, first in enumerate(E2_ORDER):
            for second in E2_ORDER[index + 1 :]:
                row, sign = pair_row(rows, first, second)
                diff, low, high, verdict = row_decision(row, sign, M["E2"])
                out.append(
                    {
                        "experiment": "E2",
                        "comparison": f"{first} vs. {second}",
                        "metric": metric,
                        "m": M["E2"],
                        "level": level(M["E2"]),
                        "diff": diff,
                        "ci_low": low,
                        "ci_high": high,
                        "decision": verdict,
                        "lectura": lectura(verdict),
                        "confirmatoria": True,
                    }
                )
    return out


def e3_rows() -> list[dict[str, object]]:
    sources = {
        "nDCG@10": read_csv("e3_maxctx.csv"),
        "Recall@100": read_csv("e3_maxctx_recall.csv"),
    }
    out: list[dict[str, object]] = []
    for metric, rows in sources.items():
        if len(rows) != 3:
            raise SystemExit(f"E3 {metric}: se esperaban 3 comparaciones y hay {len(rows)}")
        for row in rows:
            diff, low, high, verdict = row_decision(row, 1, M["E3"])
            out.append(
                {
                    "experiment": "E3",
                    "comparison": f"Fusión vs. {row['run_b']}",
                    "metric": metric,
                    "m": M["E3"],
                    "level": level(M["E3"]),
                    "diff": diff,
                    "ci_low": low,
                    "ci_high": high,
                    "decision": verdict,
                    "lectura": lectura(verdict),
                    "confirmatoria": True,
                }
            )
    return out


def permutation_rows() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []

    principal = read_csv("e1.csv")[0]
    out.append(
        {
            "experiment": "E1",
            "comparison": "CombMNZ vs. jina-v5-small",
            "metric": "nDCG@10",
            "p_t": float(principal["p_student"]),
            "p_perm": float(principal["p_permutation"]),
            "alpha": ALPHA / M["E1"],
        }
    )
    recall = {row["fusion"]: row for row in read_csv("e1_recall.csv")}
    row = recall["CombMNZ"]
    out.append(
        {
            "experiment": "E1",
            "comparison": "CombMNZ vs. jina-v5-small",
            "metric": "Recall@100",
            "p_t": float(row["p_student"]),
            "p_perm": float(row["p_permutation"]),
            "alpha": ALPHA / M["E1"],
        }
    )

    for metric, name in (("nDCG@10", "e2_holm.csv"), ("Recall@100", "e2_holm_recall.csv")):
        rows = read_csv(name)
        for index, first in enumerate(E2_ORDER):
            for second in E2_ORDER[index + 1 :]:
                row, _ = pair_row(rows, first, second)
                out.append(
                    {
                        "experiment": "E2",
                        "comparison": f"{first} vs. {second}",
                        "metric": metric,
                        "p_t": float(row["p_student"]),
                        "p_perm": float(row["p_permutation"]),
                        "alpha": ALPHA / M["E2"],
                    }
                )

    for metric, name in (("nDCG@10", "e3_maxctx.csv"), ("Recall@100", "e3_maxctx_recall.csv")):
        for row in read_csv(name):
            out.append(
                {
                    "experiment": "E3",
                    "comparison": f"Fusión vs. {row['run_b']}",
                    "metric": metric,
                    "p_t": float(row["p_student"]),
                    "p_perm": float(row["p_permutation"]),
                    "alpha": ALPHA / M["E3"],
                }
            )

    for row in out:
        row["coincide"] = (row["p_t"] <= row["alpha"]) == (row["p_perm"] <= row["alpha"])
    return out


def sensitivity_rows(decisions: list[dict[str, object]]) -> list[dict[str, object]]:
    """Reclasifica los intervalos primarios con cada margen de ``THRESHOLDS``."""
    out: list[dict[str, object]] = []
    for threshold in THRESHOLDS:
        for row in decisions:
            if not row["confirmatoria"]:
                continue
            code = classify(float(row["ci_low"]), float(row["ci_high"]), threshold)
            out.append(
                {
                    "threshold": threshold,
                    "experiment": row["experiment"],
                    "comparison": row["comparison"],
                    "metric": row["metric"],
                    "diff": row["diff"],
                    "ci_low": row["ci_low"],
                    "ci_high": row["ci_high"],
                    "decision": code,
                    "lectura": lectura(code),
                }
            )
    return out


def _canonical_combo(models: set[str]) -> str:
    ordered = [model for model in MODEL_ORDER if model in models]
    return "+".join(ordered)


def _sweep() -> dict[tuple[str, frozenset[str]], dict[str, str]]:
    with open(REPO / "results" / "fuse_sweep" / "results.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["strategy"], frozenset(row["combo"].split("+"))): row
        for row in rows
    }


def _singles() -> dict[str, dict[str, str]]:
    with open(
        REPO / "results" / "test_selection" / "single_models.csv",
        newline="",
        encoding="utf-8",
    ) as handle:
        return {row["model"]: row for row in csv.DictReader(handle)}


def bm25_rows() -> list[dict[str, object]]:
    sweep = _sweep()
    singles = _singles()
    out: list[dict[str, object]] = []
    for (strategy, models), row in sweep.items():
        if strategy != "combmnz" or "bm25" not in models or len(models) < 2:
            continue
        without = models - {"bm25"}
        if (strategy, without) in sweep:
            base = sweep[(strategy, without)]
        elif len(without) == 1:
            base = singles[next(iter(without))]
        else:
            raise SystemExit(f"Falta la combinación sin BM25 de {models}")
        out.append(
            {
                "combo": _canonical_combo(models),
                "n_models": len(models),
                "delta_ndcg": float(row["ndcg@10"]) - float(base["ndcg@10"]),
                "delta_recall": float(row["recall@100"]) - float(base["recall@100"]),
            }
        )
    out.sort(key=lambda item: (int(item["n_models"]), str(item["combo"])))
    if len(out) != 31:
        raise SystemExit(f"BM25: se esperaban 31 pares y hay {len(out)}")
    return out


def counts(bm25: list[dict[str, object]]) -> dict[str, str]:
    gains = {
        "CombMNZ": "e5/rbo_gain.csv",
        "RBC": "e5/rbo_gain_rbc.csv",
        "RRF": "e5/rbo_gain_rrf.csv",
        "ISR": "e5/rbo_gain_isr.csv",
    }
    result: dict[str, str] = {}
    for algorithm, name in gains.items():
        with open(REPO / "results" / name, newline="", encoding="utf-8") as handle:
            values = [float(row["gain_ndcg"]) for row in csv.DictReader(handle)]
        positive = sum(1 for value in values if value > 0)
        negative = sum(1 for value in values if value < 0)
        result[f"P3.{algorithm}.positive"] = str(positive)
        result[f"P3.{algorithm}.negative"] = str(negative)
        result[f"P3.{algorithm}.total"] = str(len(values))

    result["P4.pairs"] = str(len(bm25))
    result["P4.combmnz.recall_up"] = str(
        sum(1 for row in bm25 if float(row["delta_recall"]) > 0)
    )
    result["P4.combmnz.ndcg_down"] = str(
        sum(1 for row in bm25 if float(row["delta_ndcg"]) < 0)
    )

    singles = _singles()
    bm25_recall = float(singles["bm25"]["recall@100"])
    splade_recall = float(singles["splade-v3"]["recall@100"])
    result["P5.bm25.recall"] = f"{bm25_recall:.9f}"
    result["P5.splade.recall"] = f"{splade_recall:.9f}"
    result["P5.diff"] = f"{splade_recall - bm25_recall:.9f}"
    return result


def write_csv(name: str, rows: list[dict[str, object]], fields: list[str]) -> None:
    path = RESULTS / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Escrito {path.relative_to(REPO)}")


def fmt(value: object, digits: int = 4) -> str:
    if value == "" or value is None:
        return "---"
    return f"{float(value):+.{digits}f}"


def check(decisions: list[dict[str, object]], permutation: list[dict[str, object]]) -> None:
    expected = {
        ("E1", "CombMNZ vs. jina-v5-small", "nDCG@10"): "A",
        ("E1", "CombMNZ vs. jina-v5-small", "Recall@100"): "A",
        ("E2", "CombMNZ vs. ISR", "nDCG@10"): "A",
        ("E2", "CombMNZ vs. Condorcet", "Recall@100"): "A",
        ("E2", "RRF vs. Condorcet", "Recall@100"): "A",
        ("E2", "RBC vs. Condorcet", "Recall@100"): "A",
        ("E2", "Condorcet vs. BordaFuse", "Recall@100"): "B",
        ("E2", "Condorcet vs. ISR", "Recall@100"): "B",
        ("E3", "Fusión vs. bge-reranker-v2-m3", "nDCG@10"): "B",
        ("E3", "Fusión vs. jina-reranker-v3", "nDCG@10"): "B",
        ("E3", "Fusión vs. jina-colbert-v2", "nDCG@10"): "A",
        ("E3", "Fusión vs. bge-reranker-v2-m3", "Recall@100"): "A",
        ("E3", "Fusión vs. jina-reranker-v3", "Recall@100"): "A",
        ("E3", "Fusión vs. jina-colbert-v2", "Recall@100"): "A",
    }
    expected_q = {
        ("E2", "CombMNZ vs. Condorcet", "nDCG@10"),
        ("E2", "CombMNZ vs. BordaFuse", "nDCG@10"),
        ("E2", "RBC vs. ISR", "nDCG@10"),
    }
    by_key = {
        (row["experiment"], row["comparison"], row["metric"]): row
        for row in decisions
        if row["confirmatoria"]
    }
    if len(by_key) != 38:
        raise SystemExit(f"Se esperaban 38 comparaciones confirmatorias y hay {len(by_key)}")
    for key, value in expected.items():
        got = str(by_key[key]["decision"])
        if got != value:
            raise SystemExit(f"Decisión inesperada en {key}: {got} != {value}")
    for key in expected_q:
        got = str(by_key[key]["decision"])
        if got != "?":
            raise SystemExit(f"Se esperaba indeterminado en {key}: {got}")
    for key, row in by_key.items():
        code = str(row["decision"])
        if code in {"A", "B"}:
            if key not in expected:
                raise SystemExit(f"Superioridad no prevista en {key}: {code}")
        elif code == "E":
            if key[0] != "E2":
                raise SystemExit(f"Equivalencia no prevista en {key}")
        elif code == "?":
            if key not in expected_q:
                raise SystemExit(f"Indeterminado no previsto en {key}")
        else:
            raise SystemExit(f"Clasificación no reconocida en {key}: {code}")

    codes = [str(row["decision"]) for row in by_key.values()]
    if codes.count("A") != 10 or codes.count("B") != 4 or codes.count("E") != 21 or codes.count("?") != 3:
        raise SystemExit(f"Conteos inesperados: A={codes.count('A')}, B={codes.count('B')}, E={codes.count('E')}, ?={codes.count('?')}")

    disagree = [row for row in permutation if not row["coincide"]]
    if disagree:
        raise SystemExit(f"La permutación no coincide en {len(disagree)} comparaciones")
    print(f"Comprobaciones: 38 comparaciones (10 A, 4 B, 21 E, 3 ?) y 38 permutaciones correctas")


def main() -> None:
    decisions = e1_rows() + e2_rows() + e3_rows()
    permutation = permutation_rows()
    sensitivity = sensitivity_rows(decisions)
    bm25 = bm25_rows()
    stats_counts = counts(bm25)

    check(decisions, permutation)

    write_csv(
        "decisiones.csv",
        decisions,
        [
            "experiment",
            "comparison",
            "metric",
            "m",
            "level",
            "diff",
            "ci_low",
            "ci_high",
            "decision",
            "lectura",
            "confirmatoria",
        ],
    )
    write_csv(
        "clasificacion-tres-vias.csv",
        [
            {
                "experiment": row["experiment"],
                "metric": row["metric"],
                "comparison": row["comparison"],
                "diff": row["diff"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "clase": row["decision"],
                "lectura": row["lectura"],
            }
            for row in decisions
            if row["confirmatoria"]
        ],
        ["experiment", "metric", "comparison", "diff", "ci_low", "ci_high", "clase", "lectura"],
    )
    write_csv(
        "sensibilidad-umbral.csv",
        sensitivity,
        [
            "threshold",
            "experiment",
            "metric",
            "comparison",
            "diff",
            "ci_low",
            "ci_high",
            "decision",
            "lectura",
        ],
    )
    write_csv(
        "permutacion.csv",
        permutation,
        ["experiment", "comparison", "metric", "p_t", "p_perm", "alpha", "coincide"],
    )
    write_csv("e1_bm25.csv", bm25, ["combo", "n_models", "delta_ndcg", "delta_recall"])
    write_csv(
        "conteos.csv",
        [{"key": key, "value": value} for key, value in stats_counts.items()],
        ["key", "value"],
    )

    print("\nDecisiones confirmatorias")
    for row in decisions:
        if not row["confirmatoria"]:
            continue
        digits = 5 if row["experiment"] == "E2" else 4
        print(
            f"  {row['experiment']} {row['comparison']:<40} {row['metric']:<11} "
            f"Δ={fmt(row['diff'], digits)} IC=[{fmt(row['ci_low'], digits)}, "
            f"{fmt(row['ci_high'], digits)}] {row['lectura']}"
        )

    print("\nSensibilidad al umbral")
    for threshold in THRESHOLDS:
        subset = [row for row in sensitivity if row["threshold"] == threshold]
        codes = [str(row["decision"]) for row in subset]
        print(
            f"  {threshold:<6} A={codes.count('A'):2d} B={codes.count('B'):2d} "
            f"E={codes.count('E'):2d} ?={codes.count('?'):2d}"
        )

    print("\nConteos")
    for key, value in stats_counts.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
