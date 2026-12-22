"""
Step 2: Chunking.

We can't embed the whole campus text as one vector: one vector for 15 topics
would be a blurry average of everything, and search would be useless.
So we cut the text into small, focused pieces ("chunks"). Each chunk becomes
one vector in Step 3.

Strategy (two levels):
  1. Split on "## " headings  -> one section per topic.
  2. If a section is longer than `max_chars`, split it further on line
     boundaries (never mid-sentence). Each piece keeps the section heading
     so it still makes sense on its own, and repeats the last `overlap_lines`
     line(s) of the previous piece so context isn't lost at the cut.

Try it from the repo root:
    python -m rag.chunker
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    id: int        # position in the final list, 0..n-1
    section: str   # the "## " heading this chunk came from
    text: str      # what we will embed: heading + body lines


def _join_wrapped_lines(lines: list[str]) -> list[str]:
    """
    The source text is hard-wrapped, so one sentence can span two lines, e.g.
        "...The Faculty of Engineering occupies the"
        "Ada Engineering Complex (blocks A to D)."
    Glue a line onto the previous one when the previous line doesn't end a
    sentence, so every line we chunk on is a complete thought.
    """
    joined: list[str] = []
    for line in lines:
        if joined and not joined[-1].endswith((".", ":", "!", "?")) and not line.startswith("- "):
            joined[-1] += " " + line
        else:
            joined.append(line)
    return joined


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """Split the raw text into (heading, body_lines) pairs, one per '## ' topic."""
    sections = []
    for block in text.split("## "):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        if not lines:
            continue  # text before the first heading, or empty blocks
        heading, body = lines[0], _join_wrapped_lines(lines[1:])
        sections.append((heading, body))
    return sections


def _render(heading: str, lines: list[str]) -> str:
    """Build the text of a chunk: the heading on top, then the body lines."""
    return "\n".join([f"## {heading}", *lines])


def _split_section(heading: str, lines: list[str], max_chars: int, overlap_lines: int) -> list[list[str]]:
    """Group a section's lines into pieces whose rendered text fits in max_chars."""
    pieces: list[list[str]] = []
    current: list[str] = []

    for line in lines:
        if current and len(_render(heading, current + [line])) > max_chars:
            # The current piece is full: save it and start a new one,
            # carrying over the last few lines as overlap.
            pieces.append(current)
            current = current[-overlap_lines:] if overlap_lines else []
        current.append(line)
        # Note: a single line longer than max_chars still becomes its own
        # piece. We prefer a slightly big chunk over cutting a sentence.

    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = 600, overlap_lines: int = 1) -> list[Chunk]:
    """Turn the raw campus text into a list of Chunks ready for embedding."""
    chunks: list[Chunk] = []
    for heading, lines in split_sections(text):
        for piece in _split_section(heading, lines, max_chars, overlap_lines):
            chunks.append(Chunk(id=len(chunks), section=heading, text=_render(heading, piece)))
    return chunks


if __name__ == "__main__":
    from data.campus_info import CAMPUS_INFO

    chunks = chunk_text(CAMPUS_INFO)
    print(f"{len(chunks)} chunks from {len(split_sections(CAMPUS_INFO))} sections\n")
    for c in chunks:
        print(f"[{c.id:>2}] {len(c.text):>4} chars | {c.section}")

    print("\n--- Example: the chunks of the 'Faculties and Departments' section ---")
    for c in chunks:
        if c.section == "Faculties and Departments":
            print(f"\n[chunk {c.id}]\n{c.text}")
