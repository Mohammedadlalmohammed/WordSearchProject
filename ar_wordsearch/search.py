"""8-direction Word Search Engine with tolerant low-confidence substitution (T3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .config import OCRConfig
from .grid import DIRECTIONS_8


@dataclass
class CellPrediction:
    """Recognition output for a single grid cell."""

    row: int
    col: int
    char: str
    confidence: float
    candidates: List[Tuple[str, float]]  # Top-K distinct (letter, score)
    holes: int = 0
    aspect_ratio: float = 1.0
    raw_char: str = ""
    raw_confidence: float = 0.0
    is_empty: bool = False


@dataclass
class WordOccurrence:
    """One matched occurrence of a word in the grid."""

    word: str
    start_cell: Tuple[int, int]
    direction: Tuple[int, int]
    direction_name: str
    cells: List[Tuple[int, int]]
    uncertain: bool = False
    substitutions: List[Tuple[Tuple[int, int], str, str]] = field(default_factory=list)
    score: float = 1.0


@dataclass
class WordMatchResult:
    """Search result summary for one target word."""

    word: str
    found: bool
    uncertain: bool = False
    status: str = "NOT_FOUND"  # FOUND | FOUND_UNCERTAIN | NOT_FOUND
    start_cell: Optional[Tuple[int, int]] = None
    direction: Optional[Tuple[int, int]] = None
    direction_name: Optional[str] = None
    cells: List[Tuple[int, int]] = field(default_factory=list)
    all_occurrences: List[WordOccurrence] = field(default_factory=list)
    substitutions: List[Tuple[Tuple[int, int], str, str]] = field(default_factory=list)
    score: float = 0.0


def load_words(path: Path | str) -> List[str]:
    """Load target words from a text file (one per line, uppercase A-Z)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Words file not found: {p}")
    words: List[str] = []
    seen = set()
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cleaned = re.sub(r"[^A-Za-z]", "", line).upper()
        if cleaned and cleaned not in seen:
            words.append(cleaned)
            seen.add(cleaned)
    return words


class WordSearchEngine:
    """Searches a recognized letter grid in 8 directions with tolerant fallback."""

    def __init__(self, config: Optional[OCRConfig] = None) -> None:
        self.config = config or OCRConfig()

    def search_exact_word(
        self,
        grid: Sequence[Sequence[CellPrediction]],
        word: str,
    ) -> List[WordOccurrence]:
        """Find all exact matches of `word` in 8 directions, deduplicating palindrome mirrors."""
        rows = len(grid)
        cols = len(grid[0]) if rows > 0 else 0
        wlen = len(word)
        if rows == 0 or cols == 0 or wlen == 0:
            return []

        occurrences: List[WordOccurrence] = []
        seen_cell_sets: set[frozenset[Tuple[int, int]]] = set()
        is_palindrome = word == word[::-1] and wlen > 1

        for r in range(rows):
            for c in range(cols):
                if grid[r][c].char != word[0]:
                    continue
                if wlen == 1:
                    occurrences.append(
                        WordOccurrence(
                            word=word,
                            start_cell=(r, c),
                            direction=(0, 1),
                            direction_name="E",
                            cells=[(r, c)],
                            score=grid[r][c].confidence,
                        )
                    )
                    continue

                for (dr, dc), dname in DIRECTIONS_8.items():
                    end_r = r + (wlen - 1) * dr
                    end_c = c + (wlen - 1) * dc
                    if not (0 <= end_r < rows and 0 <= end_c < cols):
                        continue

                    cells: List[Tuple[int, int]] = []
                    matched = True
                    conf_sum = 0.0
                    for i in range(wlen):
                        nr, nc = r + i * dr, c + i * dc
                        cell = grid[nr][nc]
                        if cell.char != word[i]:
                            matched = False
                            break
                        cells.append((nr, nc))
                        conf_sum += cell.confidence

                    if not matched:
                        continue

                    # Deduplicate reverse-direction match on the exact same cell sequence for palindromes
                    if is_palindrome:
                        cset = frozenset(cells)
                        if cset in seen_cell_sets:
                            continue
                        seen_cell_sets.add(cset)

                    occurrences.append(
                        WordOccurrence(
                            word=word,
                            start_cell=(r, c),
                            direction=(dr, dc),
                            direction_name=dname,
                            cells=cells,
                            uncertain=False,
                            score=conf_sum / float(wlen),
                        )
                    )

        occurrences.sort(key=lambda occ: occ.score, reverse=True)
        return occurrences

    def search_tolerant_word(
        self,
        grid: Sequence[Sequence[CellPrediction]],
        word: str,
    ) -> Optional[WordOccurrence]:
        """Search allowing 1 or 2 low-confidence cell substitutions from top-K candidates."""
        rows = len(grid)
        cols = len(grid[0]) if rows > 0 else 0
        wlen = len(word)
        if rows == 0 or cols == 0 or wlen < 3:
            return None

        max_subs = 1 if wlen <= 4 else self.config.tolerant_max_subs
        best_occ: Optional[WordOccurrence] = None

        for r in range(rows):
            for c in range(cols):
                for (dr, dc), dname in DIRECTIONS_8.items():
                    end_r = r + (wlen - 1) * dr
                    end_c = c + (wlen - 1) * dc
                    if not (0 <= end_r < rows and 0 <= end_c < cols):
                        continue

                    cells: List[Tuple[int, int]] = []
                    subs: List[Tuple[Tuple[int, int], str, str]] = []
                    score_sum = 0.0
                    valid = True

                    for i in range(wlen):
                        nr, nc = r + i * dr, c + i * dc
                        cell = grid[nr][nc]
                        target_ch = word[i]
                        cells.append((nr, nc))

                        if cell.char == target_ch:
                            score_sum += cell.confidence
                            continue

                        # Must allow substitution only when top-1 isn't overwhelmingly confident
                        # and target_ch appears in top-K candidates with plausible score
                        cand_score = None
                        for cand_ch, c_score in cell.candidates:
                            if cand_ch == target_ch:
                                cand_score = c_score
                                break

                        if cand_score is None:
                            valid = False
                            break

                        margin = cell.confidence - cand_score
                        low_conf_ok = (
                            cell.confidence <= self.config.low_conf_threshold
                            or margin <= self.config.max_margin_for_sub
                        )
                        if not low_conf_ok or cand_score < self.config.min_accept_conf:
                            valid = False
                            break

                        subs.append(((nr, nc), cell.char, target_ch))
                        if len(subs) > max_subs:
                            valid = False
                            break
                        score_sum += cand_score

                    if not valid or not subs:
                        continue

                    mean_score = score_sum / float(wlen)
                    # Guard against spurious uncertain matches on totally wrong cells
                    if mean_score < 0.58:
                        continue

                    # Prefer fewer substitutions, then higher average confidence
                    rank_score = mean_score - 0.08 * len(subs)
                    if best_occ is None or rank_score > best_occ.score:
                        best_occ = WordOccurrence(
                            word=word,
                            start_cell=(r, c),
                            direction=(dr, dc),
                            direction_name=dname,
                            cells=cells,
                            uncertain=True,
                            substitutions=subs,
                            score=rank_score,
                        )

        return best_occ

    def search_all(
        self,
        grid: Sequence[Sequence[CellPrediction]],
        words: Sequence[str],
        allow_tolerant: bool = True,
    ) -> List[WordMatchResult]:
        """Search all words in `words` against `grid`, returning structured match results."""
        results: List[WordMatchResult] = []
        for raw_w in words:
            word = re.sub(r"[^A-Za-z]", "", raw_w).upper()
            if not word:
                continue

            exact = self.search_exact_word(grid, word)
            if exact:
                primary = exact[0]
                results.append(
                    WordMatchResult(
                        word=word,
                        found=True,
                        uncertain=False,
                        status="FOUND",
                        start_cell=primary.start_cell,
                        direction=primary.direction,
                        direction_name=primary.direction_name,
                        cells=primary.cells,
                        all_occurrences=exact,
                        score=primary.score,
                    )
                )
                continue

            if allow_tolerant:
                tol = self.search_tolerant_word(grid, word)
                if tol is not None:
                    results.append(
                        WordMatchResult(
                            word=word,
                            found=True,
                            uncertain=True,
                            status="FOUND_UNCERTAIN",
                            start_cell=tol.start_cell,
                            direction=tol.direction,
                            direction_name=tol.direction_name,
                            cells=tol.cells,
                            all_occurrences=[tol],
                            substitutions=tol.substitutions,
                            score=tol.score,
                        )
                    )
                    continue

            results.append(WordMatchResult(word=word, found=False, status="NOT_FOUND"))
        return results
