"""
STEP 2 - CHUNKING
=================
Turns sections into chunks that are ready to embed.

Strategy (structure-aware + token-based):
  1. Never mix two sections in one chunk: a chunk always belongs to one
     heading, so its metadata (section, part, version) is always correct.
  2. Short sections stay whole. Long sections are split with
     RecursiveCharacterTextSplitter, which tries to cut at paragraph breaks
     first, then lines, then sentences, then words.
  3. Markdown tables are kept on whole rows (we split on "\n" before " "),
     and every piece of a split table gets the table header repeated, so
     a row like "| G3 | 60 days |" is never left without its column names.
  4. Each chunk gets a short context header prepended, e.g.
        [Leave Policy | 4.9 Bereavement Leave | Version 4.0 (current ...)]
     This header is embedded together with the text. It is a cheap trick
     that strongly improves retrieval: "bereavement leave" questions now
     match chunks that only say "Up to 5 working days ...".
"""
from __future__ import annotations

import hashlib

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

_encoder = tiktoken.get_encoding(config.TOKENIZER_ENCODING)


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text))


def build_context_header(meta: dict) -> str:
    parts = [meta.get("title", "")]
    if meta.get("sheet"):
        parts.append(f"Sheet {meta['sheet']}")
    if meta.get("chapter") and meta.get("chapter") != meta.get("section"):
        parts.append(meta["chapter"])
    if meta.get("section") and not meta.get("sheet"):
        parts.append(meta["section"])
    if meta.get("policy_version"):
        parts.append(f"Version {meta['policy_version']}")
    return "[" + " | ".join(p for p in parts if p) + "]"


def _make_splitter(header_tokens: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=config.TOKENIZER_ENCODING,
        chunk_size=max(100, config.CHUNK_SIZE_TOKENS - header_tokens),
        chunk_overlap=config.CHUNK_OVERLAP_TOKENS,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )


def _repeat_table_header(pieces: list[str]) -> list[str]:
    """If a split cut a markdown table, copy its header into the next pieces."""
    fixed, last_header = [], None
    for p in pieces:
        lines = p.split("\n")
        if len(lines) >= 2 and lines[0].startswith("|") and lines[1].startswith("|---"):
            last_header = lines[:2]
        elif last_header and lines[0].startswith("|"):
            p = "\n".join(last_header + lines)
        if not lines[-1].startswith("|"):
            last_header = None if not any(l.startswith("|") for l in lines[-3:]) else last_header
        fixed.append(p)
    return fixed


def chunk_sections(sections: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for sec in sections:
        meta = sec["metadata"]
        header = build_context_header(meta)
        header_tokens = count_tokens(header) + 2

        if count_tokens(sec["text"]) + header_tokens <= config.CHUNK_SIZE_TOKENS:
            pieces = [sec["text"]]
        else:
            pieces = _repeat_table_header(_make_splitter(header_tokens).split_text(sec["text"]))

        for i, piece in enumerate(pieces):
            content = f"{header}\n{piece.strip()}"
            n_tokens = count_tokens(content)
            if count_tokens(piece) < config.MIN_CHUNK_TOKENS:
                continue
            chunk_meta = dict(meta, chunk_index=i, chunk_count=len(pieces), tokens=n_tokens)
            chunk_id = hashlib.md5(
                f"{meta['source']}|{meta.get('section')}|{meta.get('rows', '')}|{i}|{piece[:50]}".encode()
            ).hexdigest()[:16]
            chunks.append({"id": chunk_id, "text": content, "metadata": chunk_meta})
    return chunks
