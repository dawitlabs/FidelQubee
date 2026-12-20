"""Tokenizer loading, auditing, comparison and extension for this language pair.

:mod:`~fidelqubee.tokenization.requirements` states the requirements for Amharic
and Afaan Oromoo as checks rather than prose, and
:mod:`~fidelqubee.tokenization.pretrained` loads and audits the pinned NLLB-200 and
mBART-50 artifacts against the published language ids -- the check that caught
Round 04's id shift. :mod:`~fidelqubee.tokenization.feasibility`,
:mod:`~fidelqubee.tokenization.evaluation` and
:mod:`~fidelqubee.tokenization.performance` measure how candidate tokenizers handle
the corpus; :mod:`~fidelqubee.tokenization.spm`,
:mod:`~fidelqubee.tokenization.merge` and
:mod:`~fidelqubee.tokenization.extension` build and extend vocabularies, on
authorized data only and without disturbing the identities already in them.
:mod:`~fidelqubee.tokenization.conditioning` is the model input contract.
"""
