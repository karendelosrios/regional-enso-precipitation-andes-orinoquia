"""Create a reviewer-facing LaTeX revision with additions highlighted.

The script compares the submitted MDPI template with the final revised source.
Only added/replaced prose tokens are highlighted. Existing LaTeX commands,
equations, figure/table bodies, citations, references, and labels are preserved.
Modified captions remain eligible, as requested by the journal workflow.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = ROOT / "manuscript" / "Regional_hydroclimatic_sensitivity_of_monthly_precipitation_anomalies_to_ENSO_in_the_Colombian_Andes_and_Orinoquia__1_"
ORIGINAL = MANUSCRIPT_DIR / "template.tex"
REVISED = MANUSCRIPT_DIR / "templete_revised.tex"
OUTPUT = MANUSCRIPT_DIR / "templete_revised_highlighted.tex"
LEGACY_DIFF = ROOT / "manuscript" / "diff_original_vs_revised.txt"

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
PROTECTED_COMMAND_RE = re.compile(
    r"\\(?:cite\w*|ref|eqref|autoref|cref|Cref|label|url|href|includegraphics|bibliography|"
    r"vspace|hspace|setlength|addtolength)\*?"
    r"(?:\[[^\]]*\])?(?:\{[^{}]*\}){1,2}"
)
COMMAND_NAME_RE = re.compile(r"\\[A-Za-z@]+\*?|\\.")
ACCENT_RE = re.compile(r"\\(?:['\"`~^=.uvHckbdtr])\{[^{}]*\}")
MATH_RE = re.compile(r"\$[^$]*\$|\\\([^)]*\\\)")

MATH_ENVS = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*", "displaymath"}
FLOAT_ENVS = {"figure", "figure*", "wrapfigure", "table", "table*", "tabular", "tabularx"}
STRUCTURAL_COMMANDS = (
    "\\section", "\\subsection", "\\subsubsection", "\\paragraph", "\\begin", "\\end",
    "\\includegraphics", "\\label", "\\bibliography", "\\documentclass", "\\usepackage",
    "\\newcommand", "\\renewcommand", "\\Author", "\\AuthorNames", "\\address", "\\corres",
)


def protected_spans(line: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pattern in (PROTECTED_COMMAND_RE, ACCENT_RE, MATH_RE, COMMAND_NAME_RE):
        spans.extend((m.start(), m.end()) for m in pattern.finditer(line))
    comment = line.find("%")
    if comment >= 0 and (comment == 0 or line[comment - 1] != "\\"):
        spans.append((comment, len(line)))
    return spans


def overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < b and end > a for a, b in spans)


def words_with_positions(text: str) -> list[tuple[str, int, int]]:
    words: list[tuple[str, int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        spans = protected_spans(line)
        for match in WORD_RE.finditer(line):
            if not overlaps(match.start(), match.end(), spans):
                words.append((match.group(0), offset + match.start(), offset + match.end()))
        offset += len(line)
    return words


def changed_revised_word_indices(original: str, revised: str) -> set[int]:
    old_words = [w.lower() for w, _, _ in words_with_positions(original)]
    new_words = [w.lower() for w, _, _ in words_with_positions(revised)]
    matcher = difflib.SequenceMatcher(a=old_words, b=new_words, autojunk=False)
    changed: set[int] = set()
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag in {"insert", "replace"}:
            changed.update(range(j1, j2))
    return changed


def eligible_ranges(revised: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    offset = 0
    in_document = False
    math_depth = 0
    float_depth = 0

    for line in revised.splitlines(keepends=True):
        stripped = line.lstrip()
        begins = re.findall(r"\\begin\{([^}]+)\}", line)
        ends = re.findall(r"\\end\{([^}]+)\}", line)

        if "\\begin{document}" in line:
            in_document = True

        line_math = math_depth > 0 or any(env in MATH_ENVS for env in begins)
        line_float = float_depth > 0 or any(env in FLOAT_ENVS for env in begins)

        # Abstract and keywords are MDPI metadata before \begin{document}, but
        # they are reviewer-visible text and therefore remain eligible.
        metadata_text = stripped.startswith("\\abstract{") or stripped.startswith("\\keyword{")

        if (in_document or metadata_text) and not line_math:
            if line_float:
                if stripped.startswith("\\caption{"):
                    left = line.find("{") + 1
                    right = line.rfind("}")
                    if left > 0 and right > left:
                        ranges.append((offset + left, offset + right))
            elif not stripped.startswith(STRUCTURAL_COMMANDS):
                ranges.append((offset, offset + len(line)))

        for env in begins:
            if env in MATH_ENVS:
                math_depth += 1
            if env in FLOAT_ENVS:
                float_depth += 1
        for env in ends:
            if env in MATH_ENVS:
                math_depth = max(0, math_depth - 1)
            if env in FLOAT_ENVS:
                float_depth = max(0, float_depth - 1)

        offset += len(line)
    return ranges


def position_is_eligible(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start >= a and end <= b for a, b in ranges)


def add_xcolor(source: str) -> str:
    if "\\usepackage{xcolor}" in source:
        return source
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.lstrip().startswith("\\documentclass"):
            lines.insert(index + 1, "\\usepackage{xcolor}\n")
            break
    return "".join(lines)


def build() -> None:
    original = ORIGINAL.read_text(encoding="utf-8")
    revised = REVISED.read_text(encoding="utf-8")
    # Read the supplied 323-line historical diff as an audit input. The actual
    # highlighting is computed from the two current canonical sources because
    # the supplied diff predates the final evidence corrections.
    legacy_diff_lines = len(LEGACY_DIFF.read_text(encoding="utf-8", errors="replace").splitlines())

    changed = changed_revised_word_indices(original, revised)
    words = words_with_positions(revised)
    eligible = eligible_ranges(revised)

    replacements: list[tuple[int, int, str]] = []
    for index, (word, start, end) in enumerate(words):
        if index in changed and position_is_eligible(start, end, eligible):
            replacements.append((start, end, f"\\colorbox{{yellow}}{{\\strut {word}}}"))

    output = revised
    for start, end, replacement in reversed(replacements):
        output = output[:start] + replacement + output[end:]
    output = add_xcolor(output)
    OUTPUT.write_text(output, encoding="utf-8", newline="\n")

    print(f"Historical diff lines read: {legacy_diff_lines}")
    print(f"Highlighted word tokens: {len(replacements)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    build()
