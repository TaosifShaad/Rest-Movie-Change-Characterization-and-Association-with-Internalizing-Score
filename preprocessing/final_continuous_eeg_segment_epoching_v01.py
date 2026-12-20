#!/usr/bin/env python3
"""Segment-aware epoch loading for final continuous HBN EEG exports.

Policy v01 is intentionally self-contained: it reads only the exported FIF's
embedded annotations. Positive-duration BAD annotations exclude samples;
paired zero-duration ``BAD boundary`` / ``EDGE boundary`` annotations define
Rest concatenation joins. Epochs may touch, but never strictly cross, a join.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mne
import numpy as np


POLICY_VERSION = "final_continuous_eeg_segment_epoching_v01"
BAD_BOUNDARY = "BAD boundary"
EDGE_BOUNDARY = "EDGE boundary"


class EmbeddedAnnotationPolicyError(RuntimeError):
    """Raised when embedded boundary or BAD metadata are unsafe to interpret."""


class SegmentRejectedError(RuntimeError):
    """Raised when a requested segment overlaps BAD samples or crosses a join."""


@dataclass(frozen=True)
class SegmentDecision:
    start_sample: int
    stop_sample_exclusive: int
    accepted: bool
    reason: str
    overlapping_positive_bad: tuple[tuple[str, int, int], ...]
    crossed_rest_joins: tuple[int, ...]


def _annotation_samples(raw: mne.io.BaseRaw) -> list[tuple[str, int, int]]:
    sfreq = float(raw.info["sfreq"])
    result = []
    for onset, duration, description in zip(
        raw.annotations.onset,
        raw.annotations.duration,
        raw.annotations.description,
    ):
        relative_onset = float(onset) - raw.first_time
        relative_end = relative_onset + float(duration)
        start = int(round(relative_onset * sfreq))
        stop = int(round(relative_end * sfreq))
        if not (0 <= start <= raw.n_times and 0 <= stop <= raw.n_times):
            raise EmbeddedAnnotationPolicyError(
                f"annotation {description!r} maps outside data: [{start}, {stop})"
            )
        if stop < start:
            raise EmbeddedAnnotationPolicyError(
                f"annotation {description!r} has reversed sample bounds"
            )
        result.append((str(description), start, stop))
    return result


class SegmentAwareEpochSelector:
    """Validate and retrieve sample-indexed epochs from one exported FIF."""

    def __init__(self, raw: mne.io.BaseRaw, condition: str):
        condition = condition.lower()
        if condition not in {"rest", "movie"}:
            raise EmbeddedAnnotationPolicyError("condition must be 'rest' or 'movie'")
        self.raw = raw
        self.condition = condition
        self.sfreq = float(raw.info["sfreq"])
        self.n_times = int(raw.n_times)
        annotations = _annotation_samples(raw)

        bad_boundary = Counter(
            start
            for description, start, stop in annotations
            if description == BAD_BOUNDARY and start == stop
        )
        edge_boundary = Counter(
            start
            for description, start, stop in annotations
            if description == EDGE_BOUNDARY and start == stop
        )
        malformed_boundary = [
            (description, start, stop)
            for description, start, stop in annotations
            if description in {BAD_BOUNDARY, EDGE_BOUNDARY} and start != stop
        ]
        if malformed_boundary:
            raise EmbeddedAnnotationPolicyError(
                f"boundary markers must be zero duration: {malformed_boundary}"
            )

        if condition == "rest":
            if bad_boundary != edge_boundary:
                raise EmbeddedAnnotationPolicyError(
                    "BAD boundary and EDGE boundary marker multisets do not match"
                )
            if len(bad_boundary) != 4 or any(count != 1 for count in bad_boundary.values()):
                raise EmbeddedAnnotationPolicyError(
                    "Rest requires exactly four unique paired concatenation joins"
                )
            self.rest_joins = tuple(sorted(bad_boundary))
        else:
            if bad_boundary or edge_boundary:
                raise EmbeddedAnnotationPolicyError(
                    "Movie unexpectedly contains Rest concatenation boundary markers"
                )
            self.rest_joins = tuple()

        unsupported_zero_bad = [
            (description, start)
            for description, start, stop in annotations
            if description.lower().startswith("bad")
            and start == stop
            and description != BAD_BOUNDARY
        ]
        if unsupported_zero_bad:
            raise EmbeddedAnnotationPolicyError(
                "unrecognized zero-duration BAD annotations cannot be interpreted safely: "
                f"{unsupported_zero_bad}"
            )

        positive_bad = []
        for description, start, stop in annotations:
            if description.lower().startswith("bad") and stop > start:
                positive_bad.append((description, start, stop))
        self.positive_bad_intervals = tuple(positive_bad)

    @classmethod
    def from_fif(cls, path: str | Path, condition: str) -> "SegmentAwareEpochSelector":
        raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
        return cls(raw, condition)

    def decide(self, start_sample: int, stop_sample_exclusive: int) -> SegmentDecision:
        start = int(start_sample)
        stop = int(stop_sample_exclusive)
        if not (0 <= start < stop <= self.n_times):
            raise EmbeddedAnnotationPolicyError(
                f"requested segment [{start}, {stop}) outside [0, {self.n_times})"
            )
        overlapping = tuple(
            interval
            for interval in self.positive_bad_intervals
            if max(start, interval[1]) < min(stop, interval[2])
        )
        crossed = tuple(join for join in self.rest_joins if start < join < stop)
        if overlapping:
            reason = "POSITIVE_DURATION_BAD_OVERLAP"
        elif crossed:
            reason = "REST_CONCATENATION_JOIN_CROSSED"
        else:
            reason = "ACCEPT"
        return SegmentDecision(
            start_sample=start,
            stop_sample_exclusive=stop,
            accepted=not overlapping and not crossed,
            reason=reason,
            overlapping_positive_bad=overlapping,
            crossed_rest_joins=crossed,
        )

    def get_epoch(
        self,
        start_sample: int,
        n_samples: int,
        picks: Iterable[str | int] | None = None,
    ) -> np.ndarray:
        stop = int(start_sample) + int(n_samples)
        decision = self.decide(int(start_sample), stop)
        if not decision.accepted:
            raise SegmentRejectedError(
                f"segment [{decision.start_sample}, {decision.stop_sample_exclusive}) "
                f"rejected: {decision.reason}"
            )
        return self.raw.get_data(
            picks=picks,
            start=decision.start_sample,
            stop=decision.stop_sample_exclusive,
            reject_by_annotation=None,
        )


def create_windows(raw, condition, task_intervals, window_seconds=4.0):
    """Enumerate complete windows inside task containers, including rejected windows.

    Task intervals contain integer cleaned sample bounds and original event times.
    Rest grids restart at each eyes-open block. Movie starts at stimulus time zero.
    """
    selector = SegmentAwareEpochSelector(raw, condition)
    sfreq = selector.sfreq
    width = int(round(window_seconds * sfreq))
    if width <= 0 or not np.isclose(width / sfreq, window_seconds):
        raise ValueError("Window duration must be a positive integral number of samples")
    intervals = sorted(task_intervals, key=lambda row: row["start_sample_inclusive"])
    expected_edges = (0, *selector.rest_joins, selector.n_times)
    actual_edges = tuple(int(row["start_sample_inclusive"]) for row in intervals)
    actual_stops = tuple(int(row["stop_sample_exclusive"]) for row in intervals)
    if actual_edges != expected_edges[:-1] or actual_stops != expected_edges[1:]:
        raise EmbeddedAnnotationPolicyError("Task interval bounds differ from recording boundaries")
    rows = []
    for ordinal, interval in enumerate(intervals, 1):
        start = int(interval["start_sample_inclusive"])
        stop = int(interval["stop_sample_exclusive"])
        original_start = float(interval["original_task_start_sec"])
        original_stop = float(interval["original_task_stop_sec"])
        if not np.isfinite([original_start, original_stop]).all() or original_stop <= original_start:
            raise EmbeddedAnnotationPolicyError("Invalid original task interval")
        if round(original_stop * sfreq) - round(original_start * sfreq) != stop - start:
            raise EmbeddedAnnotationPolicyError("Original task interval differs from extracted sample count")
        if condition.lower() == "rest" and int(interval["rest_eo_block_ordinal"]) != ordinal:
            raise EmbeddedAnnotationPolicyError("Rest task block ordinal differs from recording order")
        for first in range(start, stop - width + 1, width):
            last = first + width
            decision = selector.decide(first, last)
            if decision.crossed_rest_joins:
                raise EmbeddedAnnotationPolicyError("Window crosses a Rest concatenation boundary")
            overlap = sum(min(last, b) - max(first, a) for _, a, b in decision.overlapping_positive_bad)
            third = ""
            if condition.lower() == "movie":
                midpoint = (first + last) / 2
                third = "early" if midpoint < stop / 3 else ("middle" if midpoint < 2 * stop / 3 else "late")
            rows.append({
                "window_ordinal": len(rows),
                "start_sample_inclusive": first, "stop_sample_exclusive": last,
                "sfreq_hz": sfreq, "cleaned_start_sec": first / sfreq, "cleaned_stop_sec": last / sfreq,
                "original_task_start_sec": original_start + (first - start) / sfreq,
                "original_task_stop_sec": original_start + (last - start) / sfreq,
                "rest_eo_block_ordinal": interval.get("rest_eo_block_ordinal", ""),
                "movie_temporal_third": third, "positive_bad_overlap_sec": overlap / sfreq,
            })
    return rows
