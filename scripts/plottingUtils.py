import pandas as pd
from typing import Literal
from fractions import Fraction


def formatResultLatexTable(
    df: pd.DataFrame, 
    model_names: dict[str, str],
    columns: dict[str, tuple[str, str, Literal["min"] |  Literal["max"]]],
    baseline: str, 
    green: str, red: str, 
    model_column: str = "model",
    modelOrder: list[str] | None = None,
):
    data = df.set_index(model_column).loc[modelOrder]
    if baseline not in data.index:
        raise ValueError(f"Baseline model {baseline!r} is missing")

    def score(value):
        if pd.isna(value) or str(value).strip() in {"", "--"}:
            return None
        return Fraction(str(value))  # Also handles hits such as "7/24".

    def latex_row(cells):
        return " & ".join(cells) + r" \\"

    rendered = {}
    columnOrder = list(columns.keys())
    if modelOrder is None:
        modelOrder = list(data.index.unique())

    for column, (name, formatter, direction) in columns.items():
        if direction not in {"max", "min"}:
            raise ValueError(f"{column!r} must use 'max' or 'min'")

        values = data[column]
        scores = values.map(score)
        valid = scores.dropna()
        best = (max(valid) if direction == "max" else min(valid)) if len(valid) else None
        baseline_score = scores.at[baseline]

        cells = {}
        for model, value in values.items():
            current = scores.at[model]
            if pd.isna(current):
                cells[model] = "--"
                continue

            display = formatter(value) if callable(formatter) else format(value, formatter)
            cell = f"${display}$"
            worse = pd.notna(baseline_score) and (
                current < baseline_score if direction == "max" else current > baseline_score
            )
            if current == best:
                cell = rf"{{\color{{{green}}}{cell}}}"
            elif worse:
                cell = rf"{{\color{{{red}}}{cell}}}"
            cells[model] = cell

        rendered[column] = cells

    lines = [
        r"\toprule",
        latex_row(["Model", *(columns[k][0] for k in columnOrder if k in columns)]),
        r"\midrule",
    ]
    for model in modelOrder:
        if model not in data.index:
            continue

        lines.append(latex_row([
            model_names[model],
            *(rendered[column][model] for column in columnOrder if column in rendered),
        ]))
    lines.append(r"\bottomrule")
    return "\n".join(lines)
