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


def _normalize_word(raw_word: str, lang: str = "en") -> str:
    """Normalize English or UTF-8 Arabic word (stripping punctuation, BOM, and tashkeel)."""
    w = raw_word.strip().lstrip("\ufeff")
    if not w:
        return ""
    if lang == "ar" or any("\u0600" <= ch <= "\u06ff" for ch in w):
        # Remove Arabic diacritics (tashkeel) and tatweel, keep base Arabic letters
        w = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", w)
        # Normalize alef variants and alef maqsura for standard 28-letter isolated grids
        trans = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي"})
        w = w.translate(trans)
        w = re.sub(r"[^\u0621-\u064a]", "", w)
        return w
    return re.sub(r"[^A-Za-z]", "", w).upper()


def load_words(path: Path | str, lang: str = "en") -> List[str]:
    """Load target words from a UTF-8 text file (one per line, English or Arabic)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Words file not found: {p}")
    words: List[str] = []
    seen = set()
    for raw_line in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cleaned = _normalize_word(line, lang=lang)
        if cleaned and cleaned not in seen:
            words.append(cleaned)
            seen.add(cleaned)
    return words


class _TrieNode:
    """Node for prefix pruning during B2 free-path backtracking."""

    __slots__ = ("children", "words")

    def __init__(self) -> None:
        self.children: Dict[str, _TrieNode] = {}
        self.words: List[str] = []


class WordTrie:
    """Prefix Trie over target words for early backtracking pruning (B2)."""

    def __init__(self, words: Sequence[str] = ()) -> None:
        self.root = _TrieNode()
        for w in words:
            self.insert(w)

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        if word not in node.words:
            node.words.append(word)


class WordSearchEngine:
    """Searches a recognized letter grid in 8 directions (classic or B2 Trie free-path)."""

    def __init__(self, config: Optional[OCRConfig] = None, lang: str = "en") -> None:
        self.config = config or OCRConfig()
        self.lang = lang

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

    def search_free_paths(
        self,
        grid: Sequence[Sequence[CellPrediction]],
        words: Sequence[str],
        allow_tolerant: bool = True,
        max_paths_per_word: int = 64,
    ) -> List[WordMatchResult]:
        """B2 Wasla-style free-path search using Trie pruning and 8-neighbor backtracking without reuse."""
        rows = len(grid)
        cols = len(grid[0]) if rows > 0 else 0
        norm_words: List[str] = []
        for raw_w in words:
            nw = _normalize_word(raw_w, lang=self.lang)
            if nw:
                norm_words.append(nw)
        if rows == 0 or cols == 0 or not norm_words:
            return [WordMatchResult(word=w, found=False, status="NOT_FOUND") for w in norm_words]

        trie = WordTrie(norm_words)
        found_map: Dict[str, List[WordOccurrence]] = {w: [] for w in norm_words}
        seen_paths: Dict[str, set[Tuple[Tuple[int, int], ...]]] = {w: set() for w in norm_words}
        visited = [[False] * cols for _ in range(rows)]
        dir_offsets = list(DIRECTIONS_8.keys())
        chars = [[grid[r][c].char for c in range(cols)] for r in range(rows)]
        confs = [[grid[r][c].confidence for c in range(cols)] for r in range(rows)]

        def dfs(r: int, c: int, node: _TrieNode, path: List[Tuple[int, int]], conf_sum: float) -> None:
            if node.words:
                plen = len(path)
                p_tuple = tuple(path)
                for matched_w in node.words:
                    occs = found_map[matched_w]
                    if len(occs) < max_paths_per_word and p_tuple not in seen_paths[matched_w]:
                        seen_paths[matched_w].add(p_tuple)
                        d_vec = (
                            (path[1][0] - path[0][0], path[1][1] - path[0][1])
                            if plen >= 2
                            else (0, 1)
                        )
                        occs.append(
                            WordOccurrence(
                                word=matched_w,
                                start_cell=path[0],
                                direction=d_vec,
                                direction_name="FREE",
                                cells=list(path),
                                uncertain=False,
                                score=conf_sum / float(plen),
                            )
                        )
            if not node.children:
                return
            for dr, dc in dir_offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                    nxt = node.children.get(chars[nr][nc])
                    if nxt is not None:
                        visited[nr][nc] = True
                        path.append((nr, nc))
                        dfs(nr, nc, nxt, path, conf_sum + confs[nr][nc])
                        path.pop()
                        visited[nr][nc] = False

        root_children = trie.root.children
        for r in range(rows):
            for c in range(cols):
                start_node = root_children.get(chars[r][c])
                if start_node is not None:
                    visited[r][c] = True
                    dfs(r, c, start_node, [(r, c)], confs[r][c])
                    visited[r][c] = False

        # Optional tolerant pass (1 low-confidence substitution) for words with 0 exact paths
        def _find_tolerant_free_path(word: str) -> Optional[WordOccurrence]:
            wlen = len(word)
            if wlen < 3:
                return None
            best: Optional[WordOccurrence] = None
            t_visited = [[False] * cols for _ in range(rows)]

            def t_dfs(
                r: int,
                c: int,
                idx: int,
                path: List[Tuple[int, int]],
                subs: List[Tuple[Tuple[int, int], str, str]],
                score_sum: float,
            ) -> None:
                nonlocal best
                if idx == wlen:
                    if not subs:
                        return
                    mean_sc = score_sum / float(wlen)
                    if mean_sc < 0.60:
                        return
                    rank = mean_sc - 0.08 * len(subs)
                    if best is None or rank > best.score:
                        d_vec = (
                            (path[1][0] - path[0][0], path[1][1] - path[0][1])
                            if wlen >= 2
                            else (0, 1)
                        )
                        best = WordOccurrence(
                            word=word,
                            start_cell=path[0],
                            direction=d_vec,
                            direction_name="FREE",
                            cells=list(path),
                            uncertain=True,
                            substitutions=list(subs),
                            score=rank,
                        )
                    return

                target = word[idx]
                for dr, dc in dir_offsets:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < rows and 0 <= nc < cols) or t_visited[nr][nc]:
                        continue
                    cell = grid[nr][nc]
                    if cell.char == target:
                        t_visited[nr][nc] = True
                        path.append((nr, nc))
                        t_dfs(nr, nc, idx + 1, path, subs, score_sum + cell.confidence)
                        path.pop()
                        t_visited[nr][nc] = False
                    elif not subs:
                        cand_sc = None
                        for c_ch, c_s in cell.candidates:
                            if c_ch == target:
                                cand_sc = c_s
                                break
                        if cand_sc is None or cand_sc < self.config.min_accept_conf:
                            continue
                        margin = cell.confidence - cand_sc
                        if (
                            cell.confidence <= self.config.low_conf_threshold
                            or margin <= self.config.max_margin_for_sub
                        ):
                            t_visited[nr][nc] = True
                            path.append((nr, nc))
                            subs.append(((nr, nc), cell.char, target))
                            t_dfs(nr, nc, idx + 1, path, subs, score_sum + cand_sc)
                            subs.pop()
                            path.pop()
                            t_visited[nr][nc] = False

            for r in range(rows):
                for c in range(cols):
                    cell = grid[r][c]
                    if cell.char == word[0]:
                        t_visited[r][c] = True
                        t_dfs(r, c, 1, [(r, c)], [], cell.confidence)
                        t_visited[r][c] = False
            return best

        results: List[WordMatchResult] = []
        for word in norm_words:
            occs = found_map[word]
            if occs:
                occs.sort(key=lambda o: o.score, reverse=True)
                primary = occs[0]
                results.append(
                    WordMatchResult(
                        word=word,
                        found=True,
                        uncertain=False,
                        status="FOUND",
                        start_cell=primary.start_cell,
                        direction=primary.direction,
                        direction_name="FREE",
                        cells=primary.cells,
                        all_occurrences=occs,
                        score=primary.score,
                    )
                )
            elif allow_tolerant:
                tol = _find_tolerant_free_path(word)
                if tol is not None:
                    results.append(
                        WordMatchResult(
                            word=word,
                            found=True,
                            uncertain=True,
                            status="FOUND_UNCERTAIN",
                            start_cell=tol.start_cell,
                            direction=tol.direction,
                            direction_name="FREE",
                            cells=tol.cells,
                            all_occurrences=[tol],
                            substitutions=tol.substitutions,
                            score=tol.score,
                        )
                    )
                else:
                    results.append(WordMatchResult(word=word, found=False, status="NOT_FOUND"))
            else:
                results.append(WordMatchResult(word=word, found=False, status="NOT_FOUND"))
        return results

    def search_all(
        self,
        grid: Sequence[Sequence[CellPrediction]],
        words: Sequence[str],
        allow_tolerant: bool = True,
        free_path: bool = False,
    ) -> List[WordMatchResult]:
        """Search all words in `words` against `grid` (straight-line or B2 free-path)."""
        if free_path:
            return self.search_free_paths(grid, words, allow_tolerant=allow_tolerant)
        results: List[WordMatchResult] = []
        for raw_w in words:
            word = _normalize_word(raw_w, lang=self.lang)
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
