"""
Gera o promise_plus_limpo.csv a partir do Promise+ original (Zenodo 12805484, CC BY 4.0).

O arquivo original não pode ser usado direto no experimento: tem linhas fora do formato ARFF,
textos repetidos (alguns com classes diferentes), dois projetos com o mesmo número e restos de
codificação. Este script corrige isso, marca a amostra fixa do GQM e só grava o CSV se todas as
contagens declaradas no GQM forem reproduzidas. As linhas excluídas vão para o
promise_plus_removidos.csv, com o motivo.

Uso (na raiz do repositório):
    python -m scripts.prepare_promise_plus
    python -m scripts.prepare_promise_plus --arff CAMINHO   # usa um arquivo já baixado
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

URL = "https://zenodo.org/api/records/12805484/files/Promise+.arff/content"
SOURCE_MD5 = "f9227908ff871ccf9a30f53aa61c921a"

DATA_DIR = Path("datasets/data/promise_plus")
ARFF_PATH = DATA_DIR / "Promise+.arff"
CSV_PATH = DATA_DIR / "promise_plus_limpo.csv"
REMOVED_NAME = "promise_plus_removidos.csv"

SAMPLE_SEED = 20261223
SAMPLE_FUNCTIONAL = 700

# O número 49 identifica dois projetos: o último do PROMISE_exp (até a linha 978 do arquivo) e o
# primeiro dos documentos novos de 2024, renomeado para 49b.
LAST_EXP_LINE = 978
REUSED_PROJECT = "49"
RENAMED_PROJECT = "49b"
LAST_ORIGINAL_PROJECT = 15

# Projetos que repetem requisitos um do outro contam como um só grupo na reamostragem.
PROJECT_GROUPS = {"46": "46+67", "67": "46+67", "58": "58+59", "59": "58+59"}

CLASSES = frozenset({"F", "A", "FT", "L", "LF", "MN", "O", "PE", "PO", "SC", "SE", "US"})

# Bytes do Windows-1252 que ficaram escritos como texto (\92 no lugar de um apóstrofo).
ESCAPED_CHARS = {"91": "‘", "92": "’", "93": "“", "94": "”", "95": "•", "96": "–"}

# Comentários %University e %Industry do ARFF. Os projetos do PROMISE_exp não têm essa informação.
UNIVERSITY = frozenset("50 51 52 54 55 58 65 68 70 73 76 77 81 82 84 88 89 90".split())
INDUSTRY = frozenset(
    "53 56 57 59 60 61 62 63 64 66 67 69 71 72 74 75 78 79 80 83 85 86 87 91".split()
)

# "Lista dos tipos de software.xlsx", do mesmo registro do Zenodo (projetos de 2024).
SOFTWARE_TYPES = {
    "aplicacao": frozenset("49b 51 54 62 63 64 72 81 83 87 89 90".split()),
    "web": frozenset("50 56 69 76 79".split()),
    "embarcado": frozenset({"61"}),
    "sistema": frozenset(
        "52 53 55 57 58 59 60 65 66 67 68 70 71 73 74 75 77 78 80 82 84 85 86 88".split()
    ),
}

# Contagens declaradas no GQM ("Datasets" e "Preparação do Promise+").
EXPECTED = {
    "original": 3677,
    "textos_com_codificacao_corrigida": 37,
    "repeticoes_removidas": 120,
    "conflitantes_excluidos": 4,
    "limpo": 3553,
    "projetos": 88,
    "grupos": 86,
    "amostra": 2074,
    "amostra_F": 700,
    "amostra_NF": 1374,
    "amostra_por_origem": {"promise_original": 451, "expansao_2019": 211, "novos_2024": 1412},
    "amostra_por_subtipo": {
        "SE": 218, "L": 208, "US": 206, "PE": 159, "O": 153, "SC": 93,
        "LF": 88, "PO": 75, "MN": 72, "A": 67, "FT": 35,
    },
}  # fmt: skip

# Trava da amostra fixa: qualquer mudança no conteúdo do CSV muda este hash.
EXPECTED_CSV_SHA256 = "c56cfeb61c57747bc8932c288430be748c8788bf1a1fd3accd297f3f44ba931d"

# A vírgula antes da classe falta nas 969 linhas do PROMISE_exp, por isso ela é opcional aqui.
_ROW = re.compile(r"^(\d+)\s*,\s*'(.*)'\s*,?\s*([A-Z]+)$")
_ESCAPED = re.compile(r"\\(9[1-6])")
_NOT_WORD = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class Row:
    id: str
    linha_original: int
    ProjectID: str
    grupo_projeto: str
    origem: str
    ambiente: str
    tipo_software: str
    RequirementText: str
    tipo: str
    classe: str
    amostra: bool = False


def parse_arff(content: str) -> list[Row]:
    """Lê as linhas de dados e falha se alguma não for reconhecida, em vez de descartá-la."""
    rows: list[Row] = []
    in_data = False
    for number, raw in enumerate(content.splitlines(), start=1):
        line = raw.strip()
        if not in_data:
            in_data = line.upper() == "@DATA"
            continue
        if not line or line.startswith("%"):
            continue
        match = _ROW.match(line)
        if match is None or match[3] not in CLASSES:
            raise ValueError(f"Linha {number} fora do formato esperado: {line[:120]!r}")
        rows.append(_build_row(number, match[1], match[2], match[3]))
    return rows


def _build_row(number: int, project: str, text: str, label: str) -> Row:
    if project == REUSED_PROJECT and number > LAST_EXP_LINE:
        project = RENAMED_PROJECT
    return Row(
        id=f"promise-plus-{number:04d}",
        linha_original=number,
        ProjectID=project,
        grupo_projeto=PROJECT_GROUPS.get(project, project),
        origem=_origin(project),
        ambiente=_environment(project),
        tipo_software=next((k for k, v in SOFTWARE_TYPES.items() if project in v), ""),
        RequirementText=clean_text(text),
        tipo="F" if label == "F" else "NF",
        classe=label,
    )


def _origin(project: str) -> str:
    if project == RENAMED_PROJECT or int(project) > int(REUSED_PROJECT):
        return "novos_2024"
    return "promise_original" if int(project) <= LAST_ORIGINAL_PROJECT else "expansao_2019"


def _environment(project: str) -> str:
    if project in UNIVERSITY:
        return "universidade"
    return "industria" if project in INDUSTRY else ""


def clean_text(text: str) -> str:
    """Troca os restos de codificação pelo caractere certo e uniformiza os espaços."""
    return " ".join(_ESCAPED.sub(lambda m: ESCAPED_CHARS[m[1]], text).split())


def duplicate_key(text: str) -> str:
    """Dois textos são o mesmo requisito se só mudam caixa, pontuação ou espaços."""
    return _NOT_WORD.sub(" ", text.lower()).strip()


def deduplicate(rows: Iterable[Row]) -> tuple[list[Row], int, list[list[Row]]]:
    """Mantém a primeira ocorrência de cada texto e exclui os que têm classes conflitantes.

    Devolve as linhas mantidas, o número de repetições removidas e os grupos em conflito. Em um
    conflito não há como saber qual rótulo está certo, então nenhuma das cópias fica.
    """
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[duplicate_key(row.RequirementText)].append(row)
    kept = [g[0] for g in groups.values() if len({r.classe for r in g}) == 1]
    conflicts = [g for g in groups.values() if len({r.classe for r in g}) > 1]
    return kept, sum(len(g) - 1 for g in groups.values()), conflicts


def removed_csv_bytes(original: Sequence[Row], kept: Sequence[Row]) -> bytes:
    """Uma linha por requisito excluído, com o motivo e a cópia que ficou no lugar dele."""
    kept_by_key = {duplicate_key(row.RequirementText): row for row in kept}
    kept_ids = {row.id for row in kept}
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["id", "ProjectID", "class", "motivo", "id_mantido", "RequirementText"])
    for row in original:
        if row.id in kept_ids:
            continue
        copy = kept_by_key.get(duplicate_key(row.RequirementText))
        reason = "repetido" if copy else "classe_conflitante"
        kept_id = copy.id if copy else ""
        writer.writerow([row.id, row.ProjectID, row.classe, reason, kept_id, row.RequirementText])
    return buffer.getvalue().encode("utf-8")


def proportional_quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Divide `total` em proporção aos tamanhos, pelo método dos maiores restos."""
    population = sum(sizes.values())
    if total > population:
        raise ValueError(f"Amostra de {total} maior que a população de {population}")
    quotas = {key: total * size // population for key, size in sizes.items()}
    by_remainder = sorted(sizes, key=lambda key: (-(total * sizes[key] % population), key))
    for key in by_remainder[: total - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def mark_sample(
    rows: Sequence[Row], functional: int = SAMPLE_FUNCTIONAL, seed: int = SAMPLE_SEED
) -> list[Row]:
    """Marca todos os NF e `functional` F, sorteados em proporção ao tamanho de cada projeto.

    O sorteio ordena os F de cada projeto pelo SHA-256 de semente e id. Assim o resultado não
    depende da versão do Python nem do NumPy.
    """
    by_project: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row.tipo == "F":
            by_project[row.ProjectID].append(row)
    quotas = proportional_quotas({p: len(v) for p, v in by_project.items()}, functional)
    chosen = {
        row.id
        for project, members in by_project.items()
        for row in sorted(members, key=lambda r: _draw(seed, r.id))[: quotas[project]]
    }
    return [replace(row, amostra=row.tipo == "NF" or row.id in chosen) for row in rows]


def _draw(seed: int, row_id: str) -> str:
    return hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()


def prepare(content: str) -> tuple[list[Row], dict[str, object]]:
    original = parse_arff(content)
    kept, repeated, conflicts = deduplicate(original)
    rows = mark_sample(kept)
    sample = [r for r in rows if r.amostra]
    types = Counter(r.tipo for r in sample)
    counts: dict[str, object] = {
        "original": len(original),
        "textos_com_codificacao_corrigida": sum(
            1 for line in content.splitlines() if _ESCAPED.search(line)
        ),
        "repeticoes_removidas": repeated,
        "conflitantes_excluidos": len(conflicts),
        "limpo": len(rows),
        "projetos": len({r.ProjectID for r in rows}),
        "grupos": len({r.grupo_projeto for r in rows}),
        "amostra": len(sample),
        "amostra_F": types["F"],
        "amostra_NF": types["NF"],
        "amostra_por_origem": dict(Counter(r.origem for r in sample)),
        "amostra_por_subtipo": dict(Counter(r.classe for r in sample if r.tipo == "NF")),
    }
    return rows, counts


def check_counts(counts: dict[str, object], expected: dict[str, object]) -> None:
    wrong = {k: (counts.get(k), v) for k, v in expected.items() if counts.get(k) != v}
    if wrong:
        details = "; ".join(f"{k}: obtido {got}, GQM {want}" for k, (got, want) in wrong.items())
        raise ValueError(f"Contagens diferentes das declaradas no GQM, CSV não gravado. {details}")


def to_csv_bytes(rows: Sequence[Row]) -> bytes:
    """CSV em UTF-8 com quebra de linha fixa, para o hash ser igual em Windows e Linux."""
    buffer = io.StringIO()
    header = ["class" if f == "classe" else f for f in Row.__dataclass_fields__]
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(asdict(row).values() for row in rows)
    return buffer.getvalue().encode("utf-8")


def read_source(path: Path) -> str:
    """Lê o ARFF, baixando-o se faltar, e recusa um arquivo diferente do citado no GQM."""
    if path.exists():
        content = path.read_bytes()
    else:
        print(f"Baixando {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
    md5 = hashlib.md5(content, usedforsecurity=False).hexdigest()
    if md5 != SOURCE_MD5:
        raise ValueError(f"MD5 do original é {md5}, esperado {SOURCE_MD5} ({path})")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return content.decode("utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gera o promise_plus_limpo.csv")
    parser.add_argument("--arff", type=Path, default=ARFF_PATH)
    parser.add_argument("--out", type=Path, default=CSV_PATH)
    args = parser.parse_args(argv)

    content = read_source(args.arff)
    rows, counts = prepare(content)
    check_counts(counts, EXPECTED)
    data = to_csv_bytes(rows)
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != EXPECTED_CSV_SHA256:
        raise ValueError(f"SHA-256 do CSV é {sha256}, esperado {EXPECTED_CSV_SHA256}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    removed_path = args.out.with_name(REMOVED_NAME)
    removed_path.write_bytes(removed_csv_bytes(parse_arff(content), rows))

    for name, value in counts.items():
        print(f"{name}: {value}")
    print(f"Gravado em {args.out} | sha256={sha256}")
    print(f"Linhas excluídas em {removed_path}")


if __name__ == "__main__":
    main()
