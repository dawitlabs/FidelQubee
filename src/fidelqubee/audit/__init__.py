"""Independent audits of artifacts a previous round produced.

Nothing here trusts a report. Every function in this package reads the artifact
on disk and recomputes the number, so a round's claims can be reproduced or
contradicted without reading its prose. A check that reproduces is evidence; a
check that does not is a finding, and both are reported.
"""
