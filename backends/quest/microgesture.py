# SPDX-License-Identifier: GPL-3.0-or-later
"""Original MGV30MG feature history, linear head and event selection.

The learned core runs on Hexagon. This module packs its two float32 inputs
and applies the original, privately imported 64-to-8 linear head. Firmware
ELF 0x173db70 packs the feature ring, 0x173b6c0 applies softmax, and
0x1737150 selects a changed top event above 0.3333. The history is initially
zero, rather than copies of the first observed hand.

PinchStart/PinchEnd drive a held desktop action below. That action latch and
release on source loss are system integration, not a recovered Quest
HeuristicsDetector implementation. MGV30MG does not classify a fist/grab.
"""
from pathlib import Path

import numpy as np


HISTORY = 169
GESTURES = ('NoGesture', 'SwipeTip', 'SwipeKnuckle', 'SwipeForward',
            'SwipeBackward', 'ThumbTap', 'PinchStart', 'PinchEnd')


class Microgesture:
    """One logical left/right pair; caller owns capture and DSP execution."""

    def __init__(self, assets):
        with np.load(Path(assets) / 'mgv-head-weights.npz', allow_pickle=False) as weights:
            self.weight = np.asarray(weights['weight'], dtype=np.float32).copy()
            self.bias = np.asarray(weights['bias'], dtype=np.float32).copy()
            grapheme = np.asarray(weights['gesture_grapheme'])
        if (self.weight.shape != (8, 64) or self.bias.shape != (8,) or
                not np.array_equal(grapheme, np.arange(1, 8)) or
                not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all()):
            raise ValueError('Unexpected original MGV30MG linear head')
        self.ja = np.zeros((2, 8, 1, HISTORY), np.float32)
        self.image = np.zeros((2, 128, 1, HISTORY), np.float32)
        self.count = np.zeros(2, np.uint64)
        self.previous_event = np.full(2, 255, np.uint8)
        self.pinching = np.zeros(2, bool)
        self.active = np.zeros(2, bool)
        self.index = 0
        self.pending = False

    def reset(self, mask=None):
        """Clear learned history and desktop actions for the specified hands.

        A whole reset matches the native zero-history reset. Independently
        clearing a lost hand is required by this service's fixed two-row DSP
        batch: the other hand keeps its real, continuously observed history.
        """
        selected = np.ones(2, bool) if mask is None else np.asarray(mask, bool)
        if selected.shape != (2,):
            raise ValueError('Expected two hand reset flags')
        self.ja[selected] = 0
        self.image[selected] = 0
        self.count[selected] = 0
        self.previous_event[selected] = 255
        self.pinching[selected] = False
        self.active[selected] = False
        if selected.all():
            self.index = 0
            self.pending = False

    def prepare(self, joint_angles, mv_img_features, active):
        """Append one actual observation and return oldest-to-newest inputs.

        joint_angles retains the original DPE order. The native pose layout
        has quaternion/translation/padding followed by these angles; its
        double offset 0x40 is angle zero. MGV30MG consumes the first eight.
        Image features are the original DPE mv_img_features, without scaling.
        This operation does not invent observations or resample timestamps.
        """
        angles = np.asarray(joint_angles, np.float32)
        features = np.asarray(mv_img_features, np.float32)
        selected = np.asarray(active, bool)
        if (angles.ndim != 2 or angles.shape[0] != 2 or angles.shape[1] < 8 or
                features.shape not in ((2, 128), (2, 128, 1, 1)) or
                selected.shape != (2,)):
            raise ValueError('Unexpected MGV30MG current-frame inputs')
        features = features.reshape(2, 128)
        if (not np.isfinite(angles[selected, :8]).all() or
                not np.isfinite(features[selected]).all()):
            raise ValueError('Nonfinite active MGV30MG features')
        if self.pending:
            raise RuntimeError('Previous MGV30MG observation was not completed')
        self.reset(~selected)
        self.ja[selected, :, 0, self.index] = angles[selected, :8]
        self.image[selected, :, 0, self.index] = features[selected]
        self.count[selected] += 1
        self.index = (self.index + 1) % HISTORY
        self.active[:] = selected
        self.pending = True
        order = (np.arange(HISTORY) + self.index) % HISTORY
        return (np.ascontiguousarray(self.ja[..., order]),
                np.ascontiguousarray(self.image[..., order]))

    def head(self, core):
        """Original private linear weights followed by stable native softmax."""
        core = np.asarray(core, np.float32)
        if core.shape not in ((2, 64), (2, 64, 1, 1)) or not np.isfinite(core).all():
            raise ValueError('Unexpected original MGV30MG core output')
        logits = core.reshape(2, 64) @ self.weight.T + self.bias
        logits = np.asarray(logits, np.float32)
        if not np.isfinite(logits).all():
            raise ValueError('Nonfinite original MGV30MG logits')
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return logits, probabilities

    def finish(self, core):
        """Return native event pulses and the system's held pinch action.

        The native tracker constructor ELF 0x17364e0 initializes the warmup
        limit and counter to zero. There is no additional 169-frame wait.
        Runtime overrides and the optional native heuristic path are distinct
        from this original seven-event model.
        """
        if not self.pending:
            raise RuntimeError('No prepared MGV30MG observation')
        logits, probabilities = self.head(core)
        top = np.argmax(probabilities, axis=1)
        scores = probabilities[np.arange(2), top]
        candidate = np.where(scores > np.float32(.3333), top, 0).astype(np.uint8)
        results = []
        for hand in (0, 1):
            valid = bool(self.active[hand])
            event = int(candidate[hand]) if valid and candidate[hand] != self.previous_event[hand] else 0
            if valid:
                self.previous_event[hand] = candidate[hand]
                if event == 6:
                    self.pinching[hand] = True
                elif event == 7:
                    self.pinching[hand] = False
            else:
                self.pinching[hand] = False
            results.append({
                'hand': hand, 'active': valid, 'history_samples': int(self.count[hand]),
                'history_capacity': HISTORY, 'event': event,
                'event_name': GESTURES[event],
                'top_class': int(top[hand]) if valid else 255,
                'selected_class': int(candidate[hand]) if valid else 255,
                'event_confidence': float(scores[hand]) if valid else 0.,
                'probabilities': probabilities[hand].tolist(),
                'logits': logits[hand].tolist(), 'pinching': bool(self.pinching[hand]),
                'pinch_action_source': 'original learned start/end events; system action latch',
                'native_heuristics_applied': False,
            })
        self.pending = False
        return results
