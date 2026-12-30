"""Phase 9: an investigation agent that writes grounded incident reports.

A tool-calling loop (:mod:`.loop`) over four tools (:mod:`.tools`), with a
provider chosen by configuration (:mod:`.providers`), a post-check that every
cited event, technique and number came from a tool (:mod:`.validate`), and an
evaluation over the test alerts (:mod:`.evaluate`).
"""
