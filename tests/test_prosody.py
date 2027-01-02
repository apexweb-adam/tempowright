# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Unit tests for the linguistic prosody planner."""

from __future__ import annotations

import numpy as np

from tempowright.prosody import (
    align_plan_to_acoustics,
    count_syllables,
    plan_prosody,
    sample_aligned_word_fields,
    sample_linguistic_prominence,
)


def test_syllable_counter_handles_common_english_words() -> None:
    assert count_syllables("the") == 1
    assert count_syllables("museum") >= 2
    assert count_syllables("reconsider") >= 3
    assert count_syllables("strategy") >= 3
    assert count_syllables("") == 1


def test_content_words_receive_higher_prominence_than_function_words() -> None:
    plan = plan_prosody("The museum boasts an impressive collection of art.", "C1")
    by_word = {t.clean: t for t in plan.tokens}
    assert by_word["the"].is_function is True
    assert by_word["of"].is_function is True
    assert by_word["museum"].is_function is False
    assert by_word["impressive"].is_function is False
    assert by_word["impressive"].prominence > by_word["the"].prominence
    assert by_word["collection"].prominence > by_word["an"].prominence


def test_prosodic_breaks_detect_clauses_and_punctuation_strictly_interior() -> None:
    plan = plan_prosody("Although the station was crowded, we found seats near the front.", "B1")
    assert plan.punctuation_count == 1
    assert len(plan.breaks) >= 1
    for br in plan.breaks:
        assert 0.14 <= br.rel_pos <= 0.86
    assert any("punct" in br.reason for br in plan.breaks)


def test_cefr_complexity_monotonic() -> None:
    levels = ["A1", "A2", "B1", "B2", "C1", "C2"]
    vals = [plan_prosody("Simple test sentence.", lvl).cefr_complexity for lvl in levels]
    assert vals == sorted(vals)
    assert vals[0] < vals[-1]


def test_sample_linguistic_prominence_shape_and_bounds() -> None:
    plan = plan_prosody("They were forced to reconsider their strategy.", "B2")
    curve = sample_linguistic_prominence(plan, 120)
    assert curve.shape == (120,)
    assert np.all(curve >= 0.2)
    assert np.all(curve <= 1.0)
    assert sample_linguistic_prominence(plan, 0).shape == (0,)


def test_acoustic_alignment_anchors_to_active_span_and_separates_content_from_function() -> None:
    plan = plan_prosody("Although the station was crowded, we found seats near the front.", "B1")
    # Simulate 200 frames with leading 20-frame quiet margin and trailing 20-frame quiet margin
    rms_db = np.full(200, -50.0, dtype=np.float32)
    rms_db[20:180] = -10.0
    voiced = np.zeros(200, dtype=np.float32)
    voiced[20:180] = 0.8

    aligned = align_plan_to_acoustics(plan, rms_db, voiced)
    assert len(aligned.spans) == len(plan.tokens)
    # Word spans must stay anchored inside the active speech span [0.09, 0.91]
    assert aligned.spans[0].rel_start >= 0.08
    assert aligned.spans[-1].rel_end <= 0.92
    # Monotonic non-overlapping order
    for prev, cur in zip(aligned.spans[:-1], aligned.spans[1:]):
        assert cur.rel_start >= prev.rel_start

    prom, content_f, pre_bound = sample_aligned_word_fields(aligned, 200)
    assert prom.shape == (200,) and content_f.shape == (200,) and pre_bound.shape == (200,)
    # Content-word frames must have clearly higher content_factor than function-word frames
    grid = (np.arange(200, dtype=np.float32) + 0.5) / 200.0
    c_vals = [float(np.mean(content_f[(grid >= s.rel_start) & (grid <= s.rel_end)])) for s in aligned.spans if not s.is_function]
    f_vals = [float(np.mean(content_f[(grid >= s.rel_start) & (grid <= s.rel_end)])) for s in aligned.spans if s.is_function]
    assert np.mean(c_vals) > np.mean(f_vals) + 0.45
    # Pre-boundary boost must activate before the interior comma break
    assert float(np.max(pre_bound)) > 0.5
