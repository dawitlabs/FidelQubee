"""Benchmark execution and corpus-level scoring.

:mod:`~fidelqubee.evaluation.runner` translates a content-addressed benchmark
with per-batch checkpointing and matches predictions to references by
identifier; :mod:`~fidelqubee.evaluation.metrics` computes corpus BLEU, chrF++
and spBLEU with their SacreBLEU signatures;
:mod:`~fidelqubee.evaluation.baselines` provides the degenerate systems that
prove the pipeline can tell a bad translation from a good one.
"""
