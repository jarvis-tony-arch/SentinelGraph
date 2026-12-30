"""Phase 10: real-time streaming detection.

A producer replays the ingested LANL events in event-time order; a scorer keeps
rolling per-user and graph state, updates the Phase 4 user-day features with
every message, scores them with the Phase 7 detector and publishes alerts.
"""
