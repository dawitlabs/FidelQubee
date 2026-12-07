"""Alignment-quality diagnostics for an already-assembled parallel corpus.

Language identification says each side is in the right language. It says nothing
about whether the two sides mean the same thing. This package produces signals
that rank pairs by how likely they are to be misaligned, and is explicit that
ranking is all it produces: without bilingual human judgement none of these
scores is a measurement of translation correctness. See
``docs/research/semantic-alignment.md``.
"""
