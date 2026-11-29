# SPDX-License-Identifier: GPL-3.0-or-later
"""Confidence conversion recovered from the shipped Quest DPE path.

ELF VA 0x1764490, instructions 0x1764650..0x17647cc; its caller at
0x15d5d54 enables threshold_output. The native converter initializes its
smoothed fields by copying the converted current-frame scores. These names
do not establish a temporal EMA, and this module deliberately has no history.
Presence, pose reliability and interaction release gates remain independent
consumers; score availability here must not be used as whole-hand tracking.
"""
import numpy as np


def _convert(values, threshold_output):
    """Preserve the native strict boundaries and negative-zero low score."""
    values = np.asarray(values, dtype=np.float32)
    output = values.copy()
    if threshold_output:
        output[values < np.float32(0)] = np.float32(-1)
        output[(values >= np.float32(0)) & (values < np.float32(.5))] = np.float32(-0.)
        output[values > np.float32(1)] = np.float32(1)
    return output


def convert_confidence(hand_confidence, finger_confidences, *, threshold_output):
    """Return the native current-frame confidence record and availability.

    The flag is explicit because the converter has both a raw path and a
    thresholded path. Recovered production DPE uses the latter. Exactly 0.5
    is retained, negative inputs become the -1 unavailable marker, and NaN
    propagates through the original comparisons. Nonfinite data is marked
    unavailable for the existing finite-output contract.
    """
    raw_hand = np.asarray(hand_confidence, dtype=np.float32)
    raw_fingers = np.asarray(finger_confidences, dtype=np.float32)
    if raw_hand.shape != (2,) or raw_fingers.shape != (2, 5):
        raise ValueError('Confidence conversion requires two hands and five fingers per hand')
    hand = _convert(raw_hand, threshold_output)
    fingers = _convert(raw_fingers, threshold_output)
    return {
        'raw_hand_confidence': raw_hand.copy(),
        'raw_finger_confidences': raw_fingers.copy(),
        'hand_confidence': hand,
        'finger_confidences': fingers,
        'smoothed_hand_confidence': hand.copy(),
        'smoothed_finger_confidences': fingers.copy(),
        'hand_confidence_available': np.isfinite(raw_hand) & (hand >= np.float32(0)),
        'finger_confidences_available': np.isfinite(raw_fingers) & (fingers >= np.float32(0)),
    }
