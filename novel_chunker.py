from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import ginza
import spacy


SCENE_BREAK_PATTERNS = [
    re.compile(r"^\s*[-=]{3,}\s*$"),
    re.compile(r"^\s*[■◆◇●○]\s*$"),
    re.compile(r"^\s*(?:場面転換|シーン切替)\s*$"),
]

CHAPTER_PATTERN = re.compile(r"(?:第\s*\d+\s*章|Chapter\s*\d+)", re.IGNORECASE)


@dataclass
class ChunkRecord:
    file_name: str
    chapter: str
    scene_id: str
    chunk_id: str
    token_count: int
    text: str
    characters: list[str]
    summary: str
    keywords: list[str]

    def to_dict(self) -> dict:
        return {
            "file_name": self.file_name,
            "chapter": self.chapter,
            "scene_id": self.scene_id,
            "chunk_id": self.chunk_id,
            "token_count": self.token_count,
            "text": self.text,
            "characters": self.characters,
            "summary": self.summary,
            "keywords": self.keywords,
        }


class NovelChunker:
    def __init__(
        self,
        min_tokens: int = 300,
        max_tokens: int = 800,
        target_tokens: int = 550,
        overlap_ratio: float = 0.2,
        file_encoding: str | None = None,
    ) -> None:
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.target_tokens = target_tokens
        self.overlap_ratio = overlap_ratio
        self.file_encoding = file_encoding
        self.nlp = spacy.load("ja_ginza")
        ginza.set_split_mode(self.nlp, "C")

    def read_text(self, path: Path) -> str:
        if self.file_encoding:
            return path.read_text(encoding=self.file_encoding)
        for enc in ("utf-8", "utf-8-sig"):
            try:
                return path.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        try:
            return path.read_text(encoding="cp932")
        except UnicodeDecodeError:
            # 一部バイト欠損の CP932/Shift_JIS テキスト向け
            return path.read_text(encoding="cp932", errors="replace")

    def scene_split(self, text: str) -> list[str]:
        lines = text.splitlines()
        scenes: list[str] = []
        current: list[str] = []

        for line in lines:
            is_break = any(pattern.match(line) for pattern in SCENE_BREAK_PATTERNS)
            is_chapter = bool(CHAPTER_PATTERN.match(line.strip()))
            if (is_break or is_chapter) and current:
                scenes.append("\n".join(current).strip())
                current = []
            if line.strip():
                current.append(line)
            elif current:
                current.append(line)

        if current:
            scenes.append("\n".join(current).strip())

        # セパレータがない文書向けフォールバック
        return [s for s in scenes if s] or [text.strip()]

    def _split_into_units(self, scene_text: str) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", scene_text) if p.strip()]
        units: list[str] = []
        for paragraph in paragraphs:
            doc = self.nlp(paragraph)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if sentences:
                units.extend(sentences)
            else:
                units.append(paragraph)
        return units

    def _token_len(self, text: str) -> int:
        doc = self.nlp(text)
        return len([token for token in doc if not token.is_space])

    def _sentence_similarity(self, left: str, right: str) -> float:
        left_doc = self.nlp(left)
        right_doc = self.nlp(right)
        if left_doc.vector_norm == 0 or right_doc.vector_norm == 0:
            return 1.0
        return left_doc.similarity(right_doc)

    def _find_best_cut(self, units: Sequence[str], start_idx: int) -> int:
        accum_tokens = 0
        candidate_indexes: list[tuple[int, int, float]] = []

        for idx in range(start_idx, len(units)):
            unit_tokens = self._token_len(units[idx])
            accum_tokens += unit_tokens
            if accum_tokens >= self.min_tokens:
                if idx + 1 < len(units):
                    similarity = self._sentence_similarity(units[idx], units[idx + 1])
                else:
                    similarity = 0.0
                distance_from_target = abs(accum_tokens - self.target_tokens)
                candidate_indexes.append((idx + 1, distance_from_target, similarity))
            if accum_tokens >= self.max_tokens:
                break

        if not candidate_indexes:
            return min(len(units), start_idx + 1)

        # 意味境界（類似度が低い）を優先し、同点ではtargetに近い長さを優先
        candidate_indexes.sort(key=lambda x: (x[2], x[1]))
        return candidate_indexes[0][0]

    def _apply_overlap(self, units: Sequence[str], start_idx: int, end_idx: int) -> tuple[int, int]:
        selected = units[start_idx:end_idx]
        if not selected:
            return start_idx, end_idx
        token_count = sum(self._token_len(u) for u in selected)
        overlap_target = max(1, math.floor(token_count * self.overlap_ratio))
        overlap_tokens = 0
        new_start = end_idx
        for idx in range(end_idx - 1, start_idx - 1, -1):
            overlap_tokens += self._token_len(units[idx])
            new_start = idx
            if overlap_tokens >= overlap_target:
                break
        return new_start, end_idx

    def _extract_characters(self, doc: spacy.tokens.Doc) -> list[str]:
        names = {
            ent.text.strip()
            for ent in doc.ents
            if ent.text.strip() and ent.label_.lower() in {"person", "人物", "person_name"}
        }
        if not names:
            names = {
                token.text
                for token in doc
                if token.pos_ == "PROPN" and len(token.text) > 1 and not token.is_punct
            }
        return sorted(names)[:20]

    def _extract_keywords(self, doc: spacy.tokens.Doc, top_k: int = 12) -> list[str]:
        terms = [
            token.lemma_.strip()
            for token in doc
            if token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}
            and not token.is_stop
            and not token.is_punct
            and token.lemma_.strip()
            and len(token.lemma_.strip()) > 1
        ]
        counter = Counter(terms)
        return [word for word, _ in counter.most_common(top_k)]

    def _summarize(self, doc: spacy.tokens.Doc, target_tokens: int = 100) -> str:
        sentences = [sent for sent in doc.sents if sent.text.strip()]
        if not sentences:
            return doc.text[:300]

        keyword_scores = Counter(
            token.lemma_.strip()
            for token in doc
            if token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}
            and not token.is_stop
            and not token.is_punct
            and token.lemma_.strip()
        )

        scored = []
        for sent in sentences:
            score = 0
            for token in sent:
                key = token.lemma_.strip()
                if key:
                    score += keyword_scores.get(key, 0)
            scored.append((score, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected: list[spacy.tokens.Span] = []
        total_tokens = 0
        for _, sent in scored:
            sent_tokens = len([t for t in sent if not t.is_space])
            if total_tokens >= target_tokens:
                break
            selected.append(sent)
            total_tokens += sent_tokens

        selected.sort(key=lambda s: s.start)
        return " ".join(s.text.strip() for s in selected).strip()

    def _build_chunk(self, scene_text: str, file_name: str, chapter: str, scene_id: str, chunk_index: int) -> ChunkRecord:
        doc = self.nlp(scene_text)
        chunk_id = f"{scene_id}_{chunk_index:03d}"
        return ChunkRecord(
            file_name=file_name,
            chapter=chapter,
            scene_id=scene_id,
            chunk_id=chunk_id,
            token_count=len([t for t in doc if not t.is_space]),
            text=scene_text,
            characters=self._extract_characters(doc),
            summary=self._summarize(doc, target_tokens=100),
            keywords=self._extract_keywords(doc, top_k=12),
        )

    def chunk_scene(self, scene_text: str, file_name: str, chapter: str, scene_id: str) -> list[ChunkRecord]:
        units = self._split_into_units(scene_text)
        if not units:
            return []

        chunks: list[ChunkRecord] = []
        start = 0
        chunk_index = 1

        while start < len(units):
            end = self._find_best_cut(units, start)
            joined = "\n".join(units[start:end]).strip()
            if not joined:
                break
            chunks.append(self._build_chunk(joined, file_name, chapter, scene_id, chunk_index))
            chunk_index += 1

            next_start, _ = self._apply_overlap(units, start, end)
            if next_start <= start:
                # 無限ループ防止
                start = end
            else:
                start = next_start

        return chunks

    def chunk_file(self, input_path: Path) -> list[ChunkRecord]:
        raw = self.read_text(input_path)
        scenes = self.scene_split(raw)
        chapter = input_path.stem
        all_chunks: list[ChunkRecord] = []
        for scene_idx, scene_text in enumerate(scenes, start=1):
            scene_id = f"scene_{scene_idx:03d}"
            all_chunks.extend(
                self.chunk_scene(
                    scene_text=scene_text,
                    file_name=input_path.name,
                    chapter=chapter,
                    scene_id=scene_id,
                )
            )
        return all_chunks

    def save_chunks(self, chunks: Iterable[ChunkRecord], output_dir: Path, source_stem: str) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for chunk in chunks:
            # 命名規則: [元ファイル名]+[シーンID]（重複回避のためchunk_idも付与）
            filename = f"{source_stem}_{chunk.scene_id}_{chunk.chunk_id}.json"
            target = output_dir / filename
            target.write_text(
                json.dumps(chunk.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="長編小説をRAG向けにチャンク分割するツール")
    parser.add_argument("input_file", type=Path, help="入力テキストファイル")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("chunks"),
        help="チャンク保存先ディレクトリ",
    )
    parser.add_argument("--min-tokens", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--target-tokens", type=int, default=550)
    parser.add_argument("--overlap-ratio", type=float, default=0.2)
    parser.add_argument(
        "--encoding",
        type=str,
        default=None,
        metavar="ENC",
        help="入力ファイルの文字コード（未指定時は utf-8 / cp932 を順に試行）",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    chunker = NovelChunker(
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        target_tokens=args.target_tokens,
        overlap_ratio=args.overlap_ratio,
        file_encoding=args.encoding,
    )
    chunks = chunker.chunk_file(args.input_file)
    chunker.save_chunks(chunks, args.output_dir, args.input_file.stem)
    print(f"Saved {len(chunks)} chunks to {args.output_dir}")


if __name__ == "__main__":
    main()
