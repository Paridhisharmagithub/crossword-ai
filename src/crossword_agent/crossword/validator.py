from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GridSlot:
    word_id: str
    direction: str
    row: int  # one-based
    col: int  # one-based
    answer: str


def extract_slots(grid: list[str]) -> list[GridSlot]:
    size = len(grid)
    slots: list[GridSlot] = []

    def at(row: int, col: int) -> str:
        if 0 <= row < size and 0 <= col < size:
            return grid[row][col]
        return "#"

    number = 0
    for row in range(size):
        for col in range(size):
            if at(row, col) == "#":
                continue
            starts: list[tuple[str, int, int]] = []
            if at(row, col - 1) == "#" and at(row, col + 1) != "#":
                starts.append(("across", 0, 1))
            if at(row - 1, col) == "#" and at(row + 1, col) != "#":
                starts.append(("down", 1, 0))
            if not starts:
                continue
            number += 1
            for direction, dr, dc in starts:
                letters: list[str] = []
                r, c = row, col
                while at(r, c) != "#":
                    letters.append(at(r, c))
                    r += dr
                    c += dc
                slots.append(GridSlot(f"{number}{'A' if direction == 'across' else 'D'}", direction, row + 1, col + 1, "".join(letters)))
    return slots


def is_connected(grid: list[str]) -> bool:
    cells = {(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != "#"}
    if not cells:
        return False
    start = next(iter(cells))
    seen = {start}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if neighbor in cells and neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen == cells


def validate_grid(grid: list[str], expected_answers: set[str], required_words: int = 8) -> list[str]:
    errors: list[str] = []
    if len(grid) != 9 or any(len(row) != 9 for row in grid):
        return ["Grid must be exactly 9 rows by 9 columns."]
    if any(any(char != "#" and not ("A" <= char <= "Z") for char in row) for row in grid):
        errors.append("Grid may contain only A-Z and #.")
        return errors
    slots = extract_slots(grid)
    if len(slots) != required_words:
        errors.append(f"Expected exactly {required_words} crossword entries; found {len(slots)}.")
    if len({slot.answer for slot in slots}) != len(slots):
        errors.append("Grid contains duplicate answers.")
    if any(len(slot.answer) < 3 or len(slot.answer) > 9 for slot in slots):
        errors.append("Every word must contain 3-9 letters.")
    if {slot.answer for slot in slots} != expected_answers:
        errors.append(
            f"Grid answers do not match selected candidates. Expected {sorted(expected_answers)}, "
            f"found {sorted(slot.answer for slot in slots)}."
        )
    if not is_connected(grid):
        errors.append("All filled cells must form one connected component.")
    return errors
