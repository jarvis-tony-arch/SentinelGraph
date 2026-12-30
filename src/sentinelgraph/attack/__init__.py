"""Phase 8: a grounded knowledge layer over MITRE ATT&CK Enterprise.

``stix`` parses the STIX bundle, ``corpus`` chunks it by technique,
``bm25``, ``dense`` and ``rerank`` are the retrievers, ``retriever`` fuses
them, ``query`` turns an alert's evidence into a query, and ``evaluate``
scores retrieval on the gold set.
"""
