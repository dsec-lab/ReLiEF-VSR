"""Training-only draws for the paired DISFA temporal-reader experiment."""
import random

import numpy as np

from relief.data.clips import AUS, labels


BALANCED_POLICY = {
    'sampling': 'half uniform without replacement from all windows; half active',
    'active_draw': 'half reserved for AU12 transitions when present; remainder from any active AU',
    'targeted_draw_replacement': True,
    'epoch_steps': 'one optimizer step per draw; number of draws equals all eligible train windows',
    'positive_weight': 4.0,
    'change_weight': 8.0,
    'difference_coefficient': 0.5,
}


class TrainingActivity:
    def __init__(self, rows):
        if not rows or any(row['split'] != 'train' for row in rows):
            raise ValueError('activity sampling requires train windows only')
        self.rows = rows
        self.active = []
        self.transition = []
        self.counts = []
        observed_8 = observed_12 = positive_8 = positive_12 = 0
        for index, row in enumerate(rows):
            y = labels(row['au'], 16)
            positive = int(np.count_nonzero(y > 0))
            au12 = y[:, AUS.index(12)]
            change = np.diff(au12)
            observed_8 += int(np.isfinite(y).sum())
            observed_12 += int(np.isfinite(au12).sum())
            positive_8 += positive
            positive_12 += int((au12 > 0).sum())
            rises = int(np.count_nonzero(change > 0))
            falls = int(np.count_nonzero(change < 0))
            if positive:
                self.active.append(index)
            if rises or falls:
                self.transition.append(index)
            self.counts.append((positive, rises, falls))
        if not self.active:
            raise ValueError('no nonzero AU in any eligible training window')
        self.pool = dict(windows=len(rows), active_windows=len(self.active),
                         au12_transition_windows=len(self.transition),
                         au8_labels=self.frequencies(observed_8, positive_8),
                         au12_frames=self.frequencies(observed_12, positive_12),
                         au12_rising_pairs=sum(c[1] for c in self.counts),
                         au12_falling_pairs=sum(c[2] for c in self.counts))

    @staticmethod
    def frequencies(observed, positive):
        return dict(observed=observed, positive=positive, zero=observed - positive,
                    positive_fraction=positive / observed if observed else None,
                    zero_fraction=(observed - positive) / observed if observed else None)

    def epoch(self, seed):
        rng = random.Random(seed)
        n = len(self.rows)
        n_active = n // 2
        n_transition = n_active // 2 if self.transition else 0
        order = rng.sample(range(n), n - n_active)
        order.extend(rng.choices(self.active, k=n_active - n_transition))
        if n_transition:
            order.extend(rng.choices(self.transition, k=n_transition))
        rng.shuffle(order)
        positive, rises, falls = np.asarray([self.counts[i] for i in order]).T
        draw = dict(
            eligible_windows=n, eligible_active=len(self.active),
            eligible_au12_transition=len(self.transition), optimizer_steps=len(order),
            random_draws=n - n_active, targeted_draws=n_active,
            reserved_au12_transition_draws=n_transition, distinct_windows=len(set(order)),
            realized_active_windows=int((positive > 0).sum()),
            realized_au12_transition_windows=int(((rises + falls) > 0).sum()),
            realized_au12_rising_pairs=int(rises.sum()), realized_au12_falling_pairs=int(falls.sum()),
        )
        return [self.rows[i] for i in order], draw
