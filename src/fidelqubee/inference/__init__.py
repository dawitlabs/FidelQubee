"""Direct Amharic <-> Afaan Oromoo inference against the pretrained checkpoint.

:mod:`~fidelqubee.inference.artifacts` resolves and verifies the checkpoint's
files without touching the network; :mod:`~fidelqubee.inference.session` loads
them once and translates. Neither module pivots through English, calls an
external service, or samples.
"""
