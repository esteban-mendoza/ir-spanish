"""Genera las tablas de resultados del apéndice A de la tesis.

Lee los artefactos de ``results/`` y reescribe solo los bloques
marcados de ``../tesis/apendices/resultados.tex``: A.4 (contrastes del
experimento 1), A.5 (15 pares del experimento 2), A.6 (contrastes del
experimento 3), A.7 (verificación con permutación) y A.8 (sensibilidad al
umbral). Las tablas A.1--A.3 y A.9--A.10 se mantienen a mano o con el
generador de RBO. La tabla A.3 no se regenera para conservar la nota marginal
de B2.

Uso (desde ``ir-spanish/``)::

    python3 analysis/generar-tablas-apendice.py

Los marcadores son ``% >>> TABLA-A5`` y ``% <<< TABLA-A5`` (y los análogos).
El script no toca la prosa ni las tablas estáticas.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / "results"
TESIS = REPO.parent / "tesis"
TARGET = TESIS / "apendices" / "resultados.tex"

CODES = {
    "bm25": "BM",
    "splade-v3": "SP",
    "qwen3-0.6b": "QW",
    "e5-large": "E5",
    "bge-m3": "BG",
    "jina-v5-small": "JI",
}

ALGORITHMS = (
    ("combmnz", "CombMNZ"),
    ("rbc", "RBC"),
    ("rrf", "RRF"),
    ("isr", "ISR"),
)

BORDA = {
    "e5-large+bge-m3+jina-v5-small": "B1",
    "bm25+splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small": "B2",
    "splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small": "B3",
    "splade-v3+e5-large+jina-v5-small": "B4",
    "splade-v3+jina-v5-small": "B5",
    "qwen3-0.6b+e5-large+bge-m3+jina-v5-small": "B6",
}

E2_ORDER = ("CombMNZ", "RBC", "RRF", "Condorcet", "BordaFuse", "ISR")

METRICS = (
    ("ndcg@10", "nDCG@10"),
    ("recall@100", "Recall@100"),
    ("mrr@10", "MRR@10"),
    ("map", "MAP"),
    ("precision@10", "P@10"),
    ("precision@50", "P@50"),
)


def read_csv(name: str) -> list[dict[str, str]]:
    with open(RESULTS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fp(value: float | str, digits: int = 4, sign: bool = False) -> str:
    number = float(value)
    if round(number, digits) == 0:
        number = 0.0
    text = f"{number:.{digits}f}"
    if sign and number > 0:
        text = "+" + text
    return text


def fci(low: str, high: str, digits: int = 4) -> str:
    return f"$[{fp(low, digits)}, {fp(high, digits)}]$"


def fdelta(value: float | str, digits: int = 4) -> str:
    return f"${fp(value, digits, sign=True)}$"


def ftime(value: float | str) -> str:
    number = float(value)
    if number != number:  # NaN
        return "---"
    return f"{number:,.1f}".replace(",", r"\,")


def fpvalue(value: float | str) -> str:
    number = float(value)
    if number < 0.0001:
        return r"$<0.0001$"
    return f"{number:.4f}"


def codes(combo: str) -> str:
    return "+".join(CODES[model] for model in combo.split("+"))


def block(tag: str, body: str) -> str:
    return f"% >>> {tag}\n{body.rstrip()}\n% <<< {tag}"


def replace_block(text: str, tag: str, body: str) -> str:
    start = f"% >>> {tag}"
    end = f"% <<< {tag}"
    before = text.index(start) + len(start)
    after = text.index(end)
    return text[:before] + "\n" + body.rstrip() + "\n" + text[after:]


def table_a3() -> str:
    sweep = read_csv("fuse_sweep/results.csv")
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}l r r r r r r r@{}}",
        r"\caption{Resultados de las 235 configuraciones de fusión sobre las 170\,055 consultas de la partición de prueba. Ordenamos todos los resultados por nDCG@10. Los cuatro primeros bloques son la evaluación exhaustiva ---57 subconjuntos de dos a seis modelos cada uno---; el bloque de BordaFuse contiene combinaciones selectas, y el de Condorcet reporta una sola combinación. Usamos los códigos en \cref{tab:ap-codigos}; en BordaFuse y Condorcet, el prefijo B1--B6 identifica la combinación. Reportamos cuatro decimales en cada métrica y el tiempo con un decimal. \dag{}: reportamos el tiempo transcurrido hasta el agotamiento de la memoria en dicho experimento. Marcamos celdas sin medición con ``---''.}"
        r"\label{tab:ap-fusiones}\\",
        r"\toprule",
        r"Combinación & nDCG@10 & Recall@100 & MRR@10 & MAP & P@10 & P@50 & Tiempo (s) \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Combinación & nDCG@10 & Recall@100 & MRR@10 & MAP & P@10 & P@50 & Tiempo (s) \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for strategy, label in ALGORITHMS:
        rows = [row for row in sweep if row["strategy"] == strategy]
        if len(rows) != 57:
            raise SystemExit(f"{strategy}: se esperaban 57 filas y hay {len(rows)}")
        rows.sort(key=lambda row: (-float(row["ndcg@10"]), row["combo"]))
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{label}}}}}\\*")
        lines.append(r"\midrule")
        for row in rows:
            metrics = " & ".join(fp(row[key]) for key, _ in METRICS)
            lines.append(f"{codes(row['combo'])} & {metrics} & {ftime(row['elapsed_s'])} \\\\")
        lines.append(r"\midrule")

    stage_b = read_csv("fuse_stage_b/results.csv")
    borda = {row["combo"]: row for row in stage_b if row["strategy"] == "bordafuse"}
    if len(borda) != 5:
        raise SystemExit(f"bordafuse: se esperaban 5 filas y hay {len(borda)}")
    lines.append(r"\multicolumn{8}{@{}l}{\textbf{BordaFuse}}\\*")
    lines.append(r"\midrule")
    borda_rows = []
    for combo, label in BORDA.items():
        if label == "B2":
            continue
        row = borda[combo]
        borda_rows.append((float(row["ndcg@10"]), label, combo, row))
    borda_rows.sort(key=lambda item: (-item[0], item[1]))
    for _, label, combo, row in borda_rows:
        metrics = " & ".join(fp(row[key]) for key, _ in METRICS)
        lines.append(f"B{label[1:]}~{codes(combo)} & {metrics} & {ftime(row['elapsed_s'])} \\\\")
    lines.append(
        r"B2~BM+SP+QW+E5+BG+JI & --- & --- & --- & --- & --- & --- & 1\,519.0\dag"
        r"\rlap{\hspace{0.15cm}\parbox[t]{2.3cm}{\raggedright\footnotesize\itshape B2 no produjo resultado: el proceso agotó la memoria (OOM).}} \\"
    )
    lines.append(r"\midrule")

    condorcet = read_csv("fuse_stage_b_condorcet/results.csv")
    if len(condorcet) != 1:
        raise SystemExit(f"condorcet: se esperaba 1 fila y hay {len(condorcet)}")
    row = condorcet[0]
    metrics = " & ".join(fp(row[key]) for key, _ in METRICS)
    lines.append(r"\multicolumn{8}{@{}l}{\textbf{Condorcet}}\\*")
    lines.append(r"\midrule")
    lines.append(f"B1~{codes(row['combo'])} & {metrics} & {ftime(row['elapsed_s'])} \\\\")
    lines.append(r"\end{longtable}}")
    return "\n".join(lines)


def read_decisiones(experiment: str) -> list[dict[str, str]]:
    rows = read_csv("evaluation/decisiones.csv")
    return [row for row in rows if row["experiment"] == experiment]


LECTURA = {
    "A": "supera",
    "B": "es superado",
    "E": "equivalente",
    "?": "indeterminado",
    "": "---",
}


def flectura(value: str) -> str:
    return LECTURA[value]


def table_a5() -> str:
    rows = read_decisiones("E1")
    if len(rows) != 12:
        raise SystemExit(f"E1: se esperaban 12 filas y hay {len(rows)}")
    lines = [
        r"\begin{table}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l r c c@{}}",
        r"\toprule",
        r"Fusión & $\Delta$ & IC 95\,\% & Lectura \\",
        r"\midrule",
    ]
    for metric, label in (("nDCG@10", "nDCG@10"), ("Recall@100", "Recall@100")):
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{label}}}}}\\")
        lines.append(r"\midrule")
        for name in ("CombMNZ", "RBC", "RRF", "Condorcet", "BordaFuse", "ISR"):
            row = next(
                item
                for item in rows
                if item["metric"] == metric and item["comparison"].startswith(f"{name} vs.")
            )
            delta = fdelta(row["diff"])
            if row["confirmatoria"] == "True":
                ci = fci(row["ci_low"], row["ci_high"])
                verdict = flectura(row["decision"])
            else:
                ci = "---"
                verdict = "---"
            lines.append(f"{name} & {delta} & {ci} & {verdict} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        r"\caption{Diferencias pareadas de nDCG@10 y Recall@100 de las seis fusiones frente a \mbox{\cod{jina-v5-small}} sobre las 170\,055 consultas de prueba. $\Delta$ es la diferencia entre la fusión y \mbox{\cod{jina-v5-small}}, calculada con las medias sin redondear. Solo la comparación principal (CombMNZ) lleva intervalo y lectura: su intervalo es al 95\,\% ($m=1$) y la lectura clasifica el intervalo en «supera», «es superado», «equivalente» dentro de $\pm0.01$ o «indeterminado» si cruza un límite. Las otras cinco filas son descriptivas y reportan solo $\Delta$. Reportamos cuatro decimales.}",
        r"\label{tab:ap-e1}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def table_a7() -> str:
    rows = read_decisiones("E2")
    if len(rows) != 30:
        raise SystemExit(f"E2: se esperaban 30 filas y hay {len(rows)}")
    lines = [
        r"\begin{table}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}l r c c@{}}",
        r"\toprule",
        r"Par & $\Delta$ & IC 99.67\,\% & Lectura \\",
        r"\midrule",
    ]
    for metric, label in (("nDCG@10", "nDCG@10"), ("Recall@100", "Recall@100")):
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{label}}}}}\\")
        lines.append(r"\midrule")
        for row in rows:
            if row["metric"] != metric:
                continue
            comparison = row["comparison"].replace(" vs. ", "--")
            lines.append(
                f"{comparison} & ${fp(row['diff'], 5, sign=True)}$ & "
                f"{fci(row['ci_low'], row['ci_high'], 5)} & "
                f"{flectura(row['decision'])} \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        r"\caption{Contrastes pareados de los seis algoritmos de fusión sobre los tres modelos densos \mbox{\cod{e5-large}}, \mbox{\cod{bge-m3}} y \mbox{\cod{jina-v5-small}}, en las dos métricas primarias. $\Delta$ es la diferencia entre el primer algoritmo y el segundo; ordenamos los pares por el nDCG@10 de la \cref{tab:resultados-e1} y normalizamos el signo y los extremos del intervalo cuando el par aparece en el orden inverso. Los intervalos son al 99.67\,\% ($m=15$: 15 pares por métrica). La columna «Lectura» se aplica al primer algoritmo del par: «supera» si el intervalo queda entero por encima de 0.01, «es superado» si queda entero por debajo de $-0.01$, «equivalente» si queda entero dentro de $\pm0.01$ e «indeterminado» si cruza un límite. Reportamos cinco decimales porque las diferencias son del orden de $10^{-4}$.}",
        r"\label{tab:ap-e2}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def table_a8() -> str:
    rows = read_decisiones("E3")
    if len(rows) != 6:
        raise SystemExit(f"E3: se esperaban 6 filas y hay {len(rows)}")
    lines = [
        r"\begin{table}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l r c c@{}}",
        r"\toprule",
        r"Comparación & $\Delta$ & IC 98.33\,\% & Lectura \\",
        r"\midrule",
    ]
    for metric, label in (("nDCG@10", "nDCG@10"), ("Recall@100", "Recall@100")):
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{label}}}}}\\")
        lines.append(r"\midrule")
        for row in rows:
            if row["metric"] != metric:
                continue
            reranker = row["comparison"].split(" vs. ", 1)[1]
            comparison = f"Fusión vs. \\mbox{{\\cod{{{reranker}}}}}"
            lines.append(
                f"{comparison} & {fdelta(row['diff'])} & "
                f"{fci(row['ci_low'], row['ci_high'])} & "
                f"{flectura(row['decision'])} \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        r"\caption{Contrastes pareados de la fusión de referencia frente a los tres reordenadores, en las dos métricas primarias. $\Delta$ es la diferencia entre la fusión y el reordenador; los intervalos son al 98.33\,\% ($m=3$: tres comparaciones por métrica). La columna «Lectura» se aplica a la fusión: «supera» si el intervalo queda entero por encima de 0.01, «es superado» si queda entero por debajo de $-0.01$, «equivalente» si queda entero dentro de $\pm0.01$ e «indeterminado» si cruza un límite. En Recall@100 las tres filas coinciden porque los reordenadores comparten la lista de entrada. En nDCG@10, los intervalos de las dos primeras filas quedan enteros por debajo de $-0.01$, de modo que los reordenadores superan a la fusión. Los valores medios están en la \cref{tab:ap-reranking}.}",
        r"\label{tab:ap-e3}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def table_sensibilidad() -> str:
    rows = read_csv("evaluation/sensibilidad-umbral.csv")
    thresholds = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}r r r r r@{}}",
        r"\toprule",
        r"Umbral & Supera & Equivalente & Indeterminado & Es superado \\",
        r"\midrule",
    ]
    for threshold in thresholds:
        subset = [row for row in rows if abs(float(row["threshold"]) - threshold) < 1e-9]
        if len(subset) != 38:
            raise SystemExit(f"Sensibilidad {threshold}: se esperaban 38 filas y hay {len(subset)}")
        codes = [row["decision"] for row in subset]
        lines.append(
            f"{threshold:g} & {codes.count('A')} & {codes.count('E')} & "
            f"{codes.count('?')} & {codes.count('B')} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Clasificación de las 38 comparaciones confirmatorias para distintos márgenes prácticos. El margen de 0.01 es el primario; los demás son análisis de sensibilidad. «Supera» y «es superado» usan el intervalo simultáneo al nivel $1-0.05/m$; «equivalente» exige que el intervalo quede entero dentro del margen correspondiente; «indeterminado» indica que el intervalo cruza un límite.}",
        r"\label{tab:ap-sensibilidad}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _comparison_display(row: dict[str, str]) -> str:
    experiment = row["experiment"]
    comparison = row["comparison"]
    if experiment == "E2":
        return comparison.replace(" vs. ", "--")
    right = comparison.split(" vs. ", 1)[1]
    return f"{comparison.split(' vs. ', 1)[0]} vs. \\mbox{{\\cod{{{right}}}}}"


def table_a9() -> str:
    rows = read_csv("evaluation/permutacion.csv")
    if len(rows) != 38:
        raise SystemExit(f"Permutación: se esperaban 38 filas y hay {len(rows)}")
    header = (
        r"Experimento & Comparación & Métrica & $p$ ($t$) & "
        r"$p$ (permutación) & ¿Coinciden? \\"
    )
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}c l l r r c@{}}",
        r"\caption{Contraste de la prueba $t$ pareada y la prueba de permutación en las 38 comparaciones con prueba de hipótesis, al nivel $0.05/m$ de cada experimento (0.05 en el experimento 1, 0.003333 en el 2 y 0.016667 en el 3). Reportamos los valores $p$ sin ajustar; «¿Coinciden?» indica si ambas pruebas rechazan o no la ausencia de diferencia al mismo nivel. La prueba de permutación verifica la aproximación normal de la prueba $t$ para la hipótesis de ausencia de diferencia; no verifica la equivalencia. Usa $B=10\,000$ réplicas. En las 38 comparaciones las dos pruebas coinciden.}\label{tab:ap-permutacion}\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in rows:
        experiment = row["experiment"][-1]
        lines.append(
            f"{experiment} & {_comparison_display(row)} & {row['metric']} & "
            f"{fpvalue(row['p_t'])} & {fpvalue(row['p_perm'])} & "
            f"{'sí' if row['coincide'] == 'True' else 'no'} \\\\"
        )
    lines.append(r"\end{longtable}}")
    return "\n".join(lines)


def rbo_block(metric: str, caption_title: str, table_label: str, caption_metric: str) -> str:
    sources = {
        "CombMNZ": "e5/rbo_gain.csv",
        "RBC": "e5/rbo_gain_rbc.csv",
        "RRF": "e5/rbo_gain_rrf.csv",
        "ISR": "e5/rbo_gain_isr.csv",
    }
    data: dict[str, dict[str, dict[str, str]]] = {}
    for algorithm, name in sources.items():
        rows = read_csv(name)
        if len(rows) != 57:
            raise SystemExit(f"{name}: se esperaban 57 filas")
        data[algorithm] = {row["combo"]: row for row in rows}

    combos = list(data["CombMNZ"])
    for algorithm in sources:
        if set(combos) != set(data[algorithm]):
            raise SystemExit(f"{algorithm}: las combinaciones no coinciden")
        for combo in combos:
            if abs(
                float(data["CombMNZ"][combo]["mean_rbo"])
                - float(data[algorithm][combo]["mean_rbo"])
            ) > 1e-12:
                raise SystemExit(f"{algorithm}: el RBO de {combo} no coincide")

    key = "gain_ndcg" if metric == "ndcg" else "gain_recall"
    combos.sort(
        key=lambda combo: (
            -float(data["CombMNZ"][combo]["mean_rbo"]),
            int(data["CombMNZ"][combo]["size"]),
            combo,
        )
    )
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}l c r r r r r@{}}",
        rf"\caption{{{caption_title} para los cuatro algoritmos de la evaluación exhaustiva. Usamos $p = 0.95$ y los top~100 de los modelos; las 57 combinaciones están ordenadas por RBO descendente. La ganancia es la diferencia entre la fusión y su mejor miembro en {caption_metric}. La matriz de RBO por pares está en la \cref{{tab:resultados-rbo}}.}}",
        rf"\label{{{table_label}}}\\",
        r"\toprule",
        r"Combinación & Modelos & RBO & CombMNZ & RBC & RRF & ISR \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Combinación & Modelos & RBO & CombMNZ & RBC & RRF & ISR \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for combo in combos:
        row = data["CombMNZ"][combo]
        gains = " & ".join(
            f"${fp(data[algorithm][combo][key], 4, sign=True)}$" for algorithm in sources
        )
        lines.append(
            f"{codes(combo)} & {row['size']} & {fp(row['mean_rbo'])} & {gains} \\\\"
        )
    lines.append(r"\end{longtable}}")
    return "\n".join(lines)


def main() -> None:
    text = TARGET.read_text(encoding="utf-8")
    text = replace_block(text, "TABLA-A5", table_a5())
    text = replace_block(text, "TABLA-A7", table_a7())
    text = replace_block(text, "TABLA-A8", table_a8())
    text = replace_block(text, "TABLA-A9", table_a9())
    text = replace_block(text, "TABLA-SENSIBILIDAD", table_sensibilidad())
    text = replace_block(
        text,
        "TABLA-A10",
        rbo_block("ndcg", "RBO y ganancia en nDCG@10", "tab:ap-rbo-ndcg", "nDCG@10"),
    )
    text = replace_block(
        text,
        "TABLA-A11",
        rbo_block("recall", "RBO y ganancia en Recall@100", "tab:ap-rbo-recall", "Recall@100"),
    )
    TARGET.write_text(text, encoding="utf-8")
    print("Tablas regeneradas:")
    print("  A.4 E1 6 fusiones x 2 métricas")
    print("  A.5 15 pares x 2 métricas; A.6 3 comparaciones x 2 métricas")
    print("  A.7 38 comparaciones de permutación; A.8 sensibilidad al umbral")
    print("  A.9 y A.10 57 combinaciones cada una")


if __name__ == "__main__":
    main()
