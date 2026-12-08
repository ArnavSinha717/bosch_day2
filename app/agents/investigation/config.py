"""Every limit, weight and threshold of the correlation investigation, in one place.

Reads nothing; exports CONFIG (the settings, passed around as `cfg`) and WEIGHTS (the ranking weights).

The confidence levels are rule-of-thumb thresholds chosen by hand, not measured accuracy: BGL and Thunderbird
carry no root-cause labels, so there is nothing to calibrate them against. The report says so.
"""
from __future__ import annotations

CONFIG = {
    # ---- bounds (plan section 1 and 10)
    "max_lookback_h": 100,        # no tool reads further back than asof - 100 h
    "max_steps": 6,               # investigator steps that call tools; a repeated call still counts
    "idle_steps_stop": 2,         # stop after this many consecutive steps that added nothing new (None: off)
    "intake_h": 2,                # the intake node reads the 2 h before asof (or the marked region)
    "rule_lookback_h": 2,         # the rule controller looks this much further back per step
    "llm_timeout_s": 15,          # one language-model step; on timeout the rule controller takes the step
    # ---- what counts as an incident (same rule as the original Correlation Agent)
    "incident_min_lines": 50,     # significant: 50+ lines ...
    "incident_min_entities": 5,   # ... or 5+ nodes
    "incident_min_severity": 2,   # error level or worse
    "edge_min": 15,               # an incident starting within 15 min of the region start may have begun earlier
    "quiet_lead_in_min": 30,      # the first 30 min of a region are "calm" if no detector flagged a bin there
    "max_anomaly_points": 8,      # the strongest 8 detector runs per region reach the controller; more would crowd it
    "top_incidents": 3,           # incidents a graph describes (main one included, precursors extra): keeps views short
    "precursor_window_h": 2,      # a precursor incident ended at most 2 h before the main one (plan section 6)
    "max_precursors": 3,          # the 3 latest qualifying earlier incidents; older ones rarely explain the main one
    # ---- transformer (N2 cross-attention, recorded inference)
    "transformer_model": "N2_xattn",           # the best transformer of the rolling evaluation, whose scores are kept
    "transformer_horizons": (30, 60, 120),     # recorded scores exist for these horizons
    "alarm_gap_min": 15,          # alarm samples closer than this belong to one alarm run
    # ---- ranking (plan section 6)
    # order of evidence strength: which category came first, then whether that holds node by node; the transformer
    # and the amount of evidence only corroborate
    "weights": {"precedence": 0.35, "cross_node": 0.25, "transformer": 0.20, "support": 0.20},
    "shrink_n": 5,                # fewer than 5 links / multi-type nodes: shrink the share toward 0.5
    "transformer_before_min": 15,  # an alarm that began 15 min before ...
    "transformer_after_min": 60,   # ... to 60 min after the first appearance counts fully
    "transformer_cover_before_h": 2,  # the component exists only if scores were recorded from 2 h before the incident
    # ---- confidence (plan section 7; rule of thumb, not measured)
    "high_score": 0.70,           # High: a clear score ...
    "high_margin": 0.15,          # ... well ahead of the runner-up, and no strong contradiction
    "medium_score": 0.50,         # Medium: better than an even score ...
    "medium_margin": 0.05,        # ... and at least slightly ahead of the runner-up
    "min_score": 0.35,            # below this, no root cause is named
    "close_runner_up": 0.10,      # a runner-up within 0.10 is reported as contradicting evidence
    "alarm_well_before_min": 60,  # a transformer alarm 60+ min before the first appearance contradicts it
    "other_first_strong": 0.30,   # another category came first on 30%+ of multi-type nodes: strong contradiction
    # ---- report: list lengths, short enough to read at a glance
    "max_supporting": 4,
    "max_contradicting": 3,
    "max_same_node_examples": 2,
    "max_timeline": 12,
}

WEIGHTS = CONFIG["weights"]   # shorthand for the ranking weights above
