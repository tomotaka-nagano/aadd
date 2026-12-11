from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
import re

from pydantic import JsonValue

from aadd.external import ServiceError
from aadd.models import DocumentEdit


EditRange = tuple[int, int, str]


class SourceMapError(ServiceError):
    def __init__(self) -> None:
        super().__init__('マスク済み仕様書の位置を元の仕様書に対応付けられません。')


def line_offsets(text: str) -> list[int]:
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def mask_original(entry: dict[str, JsonValue]) -> str:
    surfaces = entry.get('surfaces')
    return str(entry.get('canonical') or (surfaces[0] if isinstance(surfaces, list) and surfaces else ''))


def occurrence_ends(mapping: list[dict[str, JsonValue]]) -> dict[tuple[str, int], int]:
    ends = {}
    for entry in mapping:
        occurrences = entry.get('occurrences')
        for item in occurrences if isinstance(occurrences, list) else []:
            span = item.get('span') if isinstance(item, dict) else None
            if isinstance(span, list) and len(span) == 2:
                start, end = span
                if type(start) is int and type(end) is int:
                    ends[(mask_original(entry), start)] = end
    return ends


def source_offsets(original: str, masked: str, mapping: list[dict[str, JsonValue]],
                   document_mapping: list[dict[str, JsonValue]], labels: re.Pattern[str] | None) -> list[int | None]:
    by_label = {str(entry['placeholder']): mask_original(entry) for entry in mapping}
    ends = occurrence_ends(document_mapping)
    offsets: list[int | None] = [None] * (len(masked) + 1)
    src = pos = 0
    matches = list(labels.finditer(masked)) if labels else []
    # マスクの内側には原文内の対応する文字境界がないため None のまま残す。
    for match in [*matches, None]:
        boundary = match.start() if match else len(masked)
        literal = masked[pos:boundary]
        if not original.startswith(literal, src):
            raise SourceMapError()
        end = src + len(literal)
        offsets[pos:boundary + 1] = range(src, end + 1)
        if match is None:
            if end != len(original):
                raise SourceMapError()
            break
        canonical = by_label[match[0]]
        src = ends.get((canonical, end), end)
        if not end < src <= len(original):
            surfaces = {value for value in (canonical, match[0]) if value and original.startswith(value, end)}
            if len(surfaces) != 1:
                raise SourceMapError()
            src = end + len(surfaces.pop())
        pos = match.end()
    return offsets


@dataclass
class NumberedSpecification:
    original: str
    offsets: list[int | None]
    lines: list[int]

    def original_offset(self, offset: int) -> int:
        original = self.offsets[offset]
        if original is None:
            raise SourceMapError()
        return original

    def rows(self, text: str, offset: int) -> Iterator[tuple[int, int, str]]:
        position = 0
        for line in text.splitlines(keepends=True):
            start = offset + position
            yield bisect_right(self.lines, self.original_offset(start)), position, line
            position += len(line)

    def render(self, text: str, offset: int) -> str:
        return ''.join(f'{number} | {line}' for number, _, line in self.rows(text, offset))

    def locate(self, text: str, offset: int, edits: list[DocumentEdit],
               restored: list[DocumentEdit]) -> list[EditRange]:
        rows = {number: (start, start + len(line)) for number, start, line in self.rows(text, offset)}
        return [self.edit_range(text, offset, rows, edit, source) for edit, source in zip(edits, restored, strict=True)]

    def edit_range(self, text: str, offset: int, rows: dict[int, tuple[int, int]],
                   edit: DocumentEdit, restored: DocumentEdit) -> EditRange:
        if edit.start_line > edit.end_line or edit.start_line not in rows or edit.end_line not in rows:
            raise ServiceError('修正箇所の行番号が提示した仕様書の範囲外です。修正案を再生成してください。')
        first, last = rows[edit.start_line], rows[edit.end_line]
        start = text.find(edit.old_text, first[0], last[1])
        end = start + len(edit.old_text)
        if start < 0 or start >= first[1] or end <= last[0]:
            raise ServiceError('修正箇所の原文が指定した行の記述と一致しません。修正案を再生成してください。')
        if text.find(edit.old_text, start + 1, last[1]) >= 0:
            raise ServiceError('修正箇所の原文が指定した行の範囲内で一意ではありません。修正案を再生成してください。')
        start, end = self.original_offset(offset + start), self.original_offset(offset + end)
        if self.original[start:end] != restored.old_text:
            raise ServiceError('修正箇所の原文が仕様書と一致しません。修正案を再生成してください。')
        if restored.old_text == restored.new_text:
            raise ServiceError('変更のない修正箇所が含まれています。修正案を再生成してください。')
        return start, end, restored.new_text


def apply_edits(text: str, edits: list[EditRange]) -> str:
    ranges = sorted(edits)
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        raise ServiceError('修正箇所が重複しています。修正案を再生成してください。')
    for start, end, replacement in reversed(ranges):
        text = text[:start] + replacement + text[end:]
    return text
