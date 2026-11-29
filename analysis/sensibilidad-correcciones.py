"""Sensibilidad de las decisiones a la corrección por comparaciones múltiples.

Compara, para cada experimento y cada métrica primaria, la decisión de la
tesis (intervalo $t$ al nivel ``1 - 0.05/m`` con umbral práctico de 0.01)
con las decisiones que producirían Holm--Bonferroni y Benjamini--Hochberg,
bajo dos definiciones de familia:

- ``experimento``: la familia reúne las dos métricas (m = 2, 30 y 6).
- ``metrica``: una familia por métrica primaria (m = 1, 15 y 3).

Para Holm y BH se evalúan dos formas de incorporar el umbral de 0.01:

- ``cero``: se corrige el valor $p$ bilateral de $H_0: \\mu_A = \\mu_B$ y se
  exige además que la diferencia puntual supere 0.01 en valor absoluto.
- ``margen``: se corrige el valor $p$ unilateral de $H_0: \\mu_A - \\mu_B
  \\leq 0.01$ (o $\\geq -0.01$), que es la hipótesis que evalúa el intervalo
  de la tesis.

No repite ninguna corrida: lee ``results/evaluation/*.csv``.

Uso (desde ``ir-spanish/``)::

    python3 analysis/sensibilidad-correcciones.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ALPHA = 0.05
THRESHOLD = 0.01

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / "results" / "evaluation"

E2_ORDER = ("CombMNZ", "RBC", "RRF", "Condorcet", "BordaFuse", "ISR")

FAMILY_SIZES = {
    "experimento": {"E1": 2, "E2": 30, "E3": 6},
    "metrica": {"E1": 1, "E2": 15, "E3": 3},
}


# --------------------------------------------------------------------------
# Distribución t de Student exacta (beta incompleta regularizada).
# --------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Fracción continua de Lentz para la beta incompleta."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: int) -> float:
    """P(T > t) para una t de Student con df grados de libertad."""
    if t <= 0.0:
        return 0.5 if t == 0.0 else 1.0 - t_sf(-t, df)
    return 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))


def t_isf(prob: float, df: int) -> float:
    """Cuantil t tal que P(T > t) = prob (bisección monótona)."""
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > prob:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Correcciones.
# --------------------------------------------------------------------------
def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def bh(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [1.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, m / (rank + 1) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------
# Lectura y decisiones.
# --------------------------------------------------------------------------
def read_csv(name: str) -> list[dict[str, str]]:
    with open(RESULTS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def comparison_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    e1 = read_csv("e1.csv")[0]
    rows.append(
        {
            "experiment": "E1",
            "comparison": "CombMNZ vs. jina-v5-small",
            "metric": "nDCG@10",
            "diff": float(e1["diff"]),
            "se": abs(float(e1["diff"]) / float(e1["t_stat"])),
            "df": int(float(e1["n_queries"])) - 1,
        }
    )
    e1_recall = {r["fusion"]: r for r in read_csv("e1_recall.csv")}["CombMNZ"]
    df_recall = int(float(e1_recall["n_queries"])) - 1
    se_recall = (float(e1_recall["ci_high"]) - float(e1_recall["ci_low"])) / (
        2.0 * t_isf(0.025, df_recall)
    )
    rows.append(
        {
            "experiment": "E1",
            "comparison": "CombMNZ vs. jina-v5-small",
            "metric": "Recall@100",
            "diff": float(e1_recall["diff"]),
            "se": se_recall,
            "df": df_recall,
        }
    )

    for metric, name in (("nDCG@10", "e2_holm.csv"), ("Recall@100", "e2_holm_recall.csv")):
        table = read_csv(name)
        for index, first in enumerate(E2_ORDER):
            for second in E2_ORDER[index + 1 :]:
                row = next(
                    r for r in table
                    if {r["run_a"], r["run_b"]} == {first, second}
                )
                sign = 1.0 if row["run_a"] == first else -1.0
                diff = sign * float(row["diff"])
                rows.append(
                    {
                        "experiment": "E2",
                        "comparison": f"{first} vs. {second}",
                        "metric": metric,
                        "diff": diff,
                        "se": abs(diff / float(row["t_stat"])),
                        "df": int(float(row["n_queries"])) - 1,
                    }
                )

    for metric, name in (("nDCG@10", "e3_maxctx.csv"), ("Recall@100", "e3_maxctx_recall.csv")):
        for row in read_csv(name):
            diff = float(row["diff"])
            rows.append(
                {
                    "experiment": "E3",
                    "comparison": f"Fusión vs. {row['run_b']}",
                    "metric": metric,
                    "diff": diff,
                    "se": abs(diff / float(row["t_stat"])),
                    "df": int(float(row["n_queries"])) - 1,
                }
            )
    return rows


def add_pvalues(rows: list[dict[str, object]]) -> None:
    for row in rows:
        diff, se, df = float(row["diff"]), float(row["se"]), int(row["df"])
        row["p_cero"] = min(1.0, 2.0 * t_sf(abs(diff / se), df))
        row["p_margen"] = t_sf((abs(diff) - THRESHOLD) / se, df)
        row["t_margen"] = (abs(diff) - THRESHOLD) / se


def _verdict(diff: float, reject: bool) -> str:
    """'A', 'B' o '-' según la regla de la tesis y el rechazo corregido."""
    if not reject:
        return "-"
    if diff > THRESHOLD:
        return "A"
    if diff < -THRESHOLD:
        return "B"
    return "-"


def decisions_by_family(
    rows: list[dict[str, object]], family: str
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Decisiones por (experimento, métrica, comparación) para cada regla."""
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["experiment"]), str(row["metric"])), []).append(row)

    out: dict[tuple[str, str, str], dict[str, str]] = {}
    for (experiment, metric), group in groups.items():
        m = FAMILY_SIZES[family][experiment]
        p_cero = [float(r["p_cero"]) for r in group]
        p_margen = [float(r["p_margen"]) for r in group]
        adjusted = {
            "holm_cero": holm(p_cero),
            "bh_cero": bh(p_cero),
            "holm_margen": holm(p_margen),
            "bh_margen": bh(p_margen),
        }
        for i, row in enumerate(group):
            diff, se, df = float(row["diff"]), float(row["se"]), int(row["df"])
            half = t_isf(ALPHA / (2.0 * m), df) * se
            decisions = {
                "tesis": _verdict(diff, diff - half > THRESHOLD or diff + half < -THRESHOLD),
            }
            for label, values in adjusted.items():
                decisions[label] = _verdict(diff, values[i] <= ALPHA)
            out[(experiment, metric, str(row["comparison"]))] = decisions
    return out


def write_csv(rows: list[dict[str, object]], tables: dict[str, dict[tuple[str, str, str], dict[str, str]]]) -> None:
    path = RESULTS / "sensibilidad-correcciones.csv"
    fields = [
        "experiment",
        "metric",
        "comparison",
        "diff",
        "se",
        "p_cero",
        "p_margen",
        "decision_tesis",
        "holm_cero",
        "bh_cero",
        "holm_margen",
        "bh_margen",
        "cambia",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            key = (str(row["experiment"]), str(row["metric"]), str(row["comparison"]))
            d = tables["metrica"][key]
            labels = ("tesis", "holm_cero", "bh_cero", "holm_margen", "bh_margen")
            writer.writerow(
                {
                    "experiment": key[0],
                    "metric": key[1],
                    "comparison": key[2],
                    "diff": f"{float(row['diff']):.9f}",
                    "se": f"{float(row['se']):.9f}",
                    "p_cero": f"{float(row['p_cero']):.6g}",
                    "p_margen": f"{float(row['p_margen']):.6g}",
                    "decision_tesis": d["tesis"],
                    "holm_cero": d["holm_cero"],
                    "bh_cero": d["bh_cero"],
                    "holm_margen": d["holm_margen"],
                    "bh_margen": d["bh_margen"],
                    "cambia": len({d[label] for label in labels}) > 1,
                }
            )
    print(f"\nEscrito {path.relative_to(REPO)}")


def main() -> None:
    rows = comparison_rows()
    add_pvalues(rows)
    tables = {family: decisions_by_family(rows, family) for family in FAMILY_SIZES}

    for family in FAMILY_SIZES:
        print(f"\n=== Familia por {family} " + "=" * 40)
        print(
            f"{'exp':<4}{'comparación':<34}{'métrica':<12}{'Δ':>9}"
            f"{'p(0)':>10}{'p(0.01)':>10}  tesis  holm  bh   holm′ bh′"
        )
        flips = []
        for row in rows:
            key = (str(row["experiment"]), str(row["metric"]), str(row["comparison"]))
            d = tables[family][key]
            print(
                f"{key[0]:<4}{key[2]:<34}{key[1]:<12}{float(row['diff']):+9.5f}"
                f"{float(row['p_cero']):10.2g}{float(row['p_margen']):10.2g}"
                f"  {d['tesis']:^5}{d['holm_cero']:^5}{d['bh_cero']:^5}"
                f" {d['holm_margen']:^5}{d['bh_margen']:^5}"
            )
            labels = ("tesis", "holm_cero", "bh_cero", "holm_margen", "bh_margen")
            if len({d[label] for label in labels}) > 1:
                flips.append((key, {label: d[label] for label in labels}, float(row["diff"])))
        print("Cambios de decisión:", "ninguno" if not flips else "")
        for flip in flips:
            print("  ", flip)

    print("\n=== Margen de maniobra de cada comparación con |Δ| > 0.01 ===")
    for row in rows:
        diff, se, df = float(row["diff"]), float(row["se"]), int(row["df"])
        if abs(diff) <= THRESHOLD:
            continue
        tail = t_sf((abs(diff) - THRESHOLD) / se, df)
        m_max = ALPHA / (2.0 * tail) if tail > 0 else math.inf
        shown = "> 1e6" if m_max > 1e6 else f"{m_max:8.2f}"
        print(
            f"  {row['experiment']} {str(row['comparison']):<34}{str(row['metric']):<12}"
            f"Δ={diff:+.5f}  m_max={shown}"
        )

    write_csv(rows, tables)


if __name__ == "__main__":
    main()
