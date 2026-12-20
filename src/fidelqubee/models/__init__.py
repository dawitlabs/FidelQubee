"""Whether a pretrained checkpoint can be adapted to this language pair, and how.

:mod:`~fidelqubee.models.mbart_adaptation` measures the mechanical feasibility of
adding ``amh_Ethi`` and ``gaz_Latn`` to mBART-50;
:mod:`~fidelqubee.models.parameter_efficient` answers whether newly added language
embeddings can actually be trained, and holds the LoRA configuration the
adaptation uses. Both report what they measured rather than what was hoped for.
"""
