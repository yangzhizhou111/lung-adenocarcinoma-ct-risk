"""Case-clustered analysis of the three-step surgeon pilot with separately authorized inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CHOICES = ['baseline_resection', 'model_assisted_resection', 'pathology_informed_resection']
ORDINAL = {'wedge': 0, 'segmentectomy': 1, 'lobectomy': 2}
BINARY = {'wedge': 0, 'segmentectomy': 1, 'lobectomy': 1}


def scores(frame, coding):
    if not frame[CHOICES].isin(list(coding)).all().all():
        raise ValueError('Unknown resection choice')
    b, a, p = (frame[c].map(coding).to_numpy(int) for c in CHOICES)
    return np.sign(np.abs(b - p) - np.abs(a - p)).astype(int)


def validate(frame, actual):
    if len(frame) != 135 or frame.reviewer_id.nunique() != 3:
        raise ValueError('Expected three completed surgeons reviewing the same 45 cases')
    if frame.duplicated(['case_id', 'reviewer_id']).any() or not frame.groupby('case_id').size().eq(3).all():
        raise ValueError('Duplicate or incomplete case cluster')
    if not frame.observed_complete.eq(1).all() or not frame.imputed_no_change.eq(0).all():
        raise ValueError('Only observed completed decisions can enter this analysis')
    if actual.case_id.duplicated().any() or set(actual.case_id) != set(frame.case_id):
        raise ValueError('Actual-operation case membership differs')
    if not actual.actual_resection.isin(ORDINAL).all():
        raise ValueError('Unknown actual resection')
    if not frame.groupby('case_id').pathology_group.nunique().eq(1).all():
        raise ValueError('Inconsistent case pathology')
    if not np.array_equal(scores(frame, ORDINAL), frame.directional_score.to_numpy(int)):
        raise ValueError('Original directional scores do not reproduce')


def bootstrap(case, columns, n_boot, seed):
    boot = np.zeros((n_boot, len(columns)))
    rng = np.random.default_rng(seed)
    for _, stratum in case.sort_values('case_id').groupby('pathology_group', sort=True):
        values = stratum[columns].to_numpy(float)
        indices = rng.integers(0, len(values), size=(n_boot, len(values)))
        boot += values[indices].sum(axis=1)
    return np.quantile(100 * boot / len(case), [.025, .975], axis=0)


def analyze(frame, actual, n_boot, seed, reviewers=None):
    validate(frame, actual)
    detail = frame.merge(actual, on='case_id', validate='many_to_one')
    reviewers = reviewers or {key: f'Surgeon {chr(65 + i)}' for i, key in enumerate(frame.reviewer_id.unique())}
    if set(reviewers) != set(frame.reviewer_id):
        raise ValueError('Reviewer mapping differs from observed reviews')
    detail['surgeon'] = detail.reviewer_id.map(reviewers)
    detail['ordinal_score'] = scores(detail, ORDINAL)
    detail['binary_score'] = scores(detail, BINARY)
    case_records, agreement = [], []
    for case_id, group in detail.groupby('case_id', sort=True):
        baseline = Counter(group.baseline_resection)
        case_records.append({'case_id': case_id, 'pathology_group': group.pathology_group.iloc[0],
            'baseline_pattern': '-'.join(map(str, sorted(baseline.values(), reverse=True))),
            'baseline_discordant': int(max(baseline.values()) < 3),
            'ordinal_mean': group.ordinal_score.mean(), 'binary_mean': group.binary_score.mean(),
            'ordinal_case_direction': int(np.sign(group.ordinal_score.sum())),
            'binary_case_direction': int(np.sign(group.binary_score.sum()))})
    case = pd.DataFrame(case_records)
    for column in CHOICES:
        patterns = Counter(tuple(sorted(Counter(g[column]).values(), reverse=True))
                           for _, g in detail.groupby('case_id'))
        agreement.append({'stage': column, 'n_cases': len(case), 'unanimous': patterns[(3,)],
                          'two_agree': patterns[(2, 1)], 'all_different': patterns[(1, 1, 1)]})
    summaries, surgeons = [], []
    subsets = {'all_cases': case, 'baseline_discordant': case.loc[case.baseline_discordant.eq(1)]}
    for name, subset in subsets.items():
        ci = bootstrap(subset, ['ordinal_mean', 'binary_mean'], n_boot, seed)
        rows = detail.loc[detail.case_id.isin(subset.case_id)]
        for index, (scheme, coding) in enumerate([('ordinal', ORDINAL), ('binary', BINARY)]):
            movements = rows[scheme + '_score']
            mapped = {c: rows[c].map(coding) for c in CHOICES}
            summary = {'subgroup': name, 'coding': scheme, 'n_cases': len(subset), 'n_surgeons': 3,
                'favorable_decisions': int(movements.eq(1).sum()),
                'unfavorable_decisions': int(movements.eq(-1).sum()), 'neutral_decisions': int(movements.eq(0).sum()),
                'net_effect_pp': 100 * movements.mean(), 'ci_low_pp': ci[0, index], 'ci_high_pp': ci[1, index],
                'favorable_cases': int(subset[scheme + '_case_direction'].eq(1).sum()),
                'unfavorable_cases': int(subset[scheme + '_case_direction'].eq(-1).sum()),
                'neutral_cases': int(subset[scheme + '_case_direction'].eq(0).sum()),
                'baseline_pathology_agreement_percent': 100 * mapped[CHOICES[0]].eq(mapped[CHOICES[2]]).mean(),
                'assisted_pathology_agreement_percent': 100 * mapped[CHOICES[1]].eq(mapped[CHOICES[2]]).mean()}
            summaries.append(summary)
            for surgeon, group in rows.groupby('surgeon', sort=True):
                values = group[scheme + '_score']
                surgeons.append({'subgroup': name, 'coding': scheme, 'surgeon': surgeon, 'n_cases': len(group),
                    'favorable': int(values.eq(1).sum()), 'unfavorable': int(values.eq(-1).sum()),
                    'neutral': int(values.eq(0).sum()), 'net_effect_pp': 100 * values.mean()})
    return pd.DataFrame(summaries), pd.DataFrame(surgeons), case, detail, pd.DataFrame(agreement)


def high_risk_consensus(frame, actual):
    high = frame.loc[frame.pathology_group.eq('high_risk_invasive')]
    actual_high = actual.loc[actual.case_id.isin(high.case_id)]
    groups = [('Actual operation', actual_high.actual_resection.tolist())]
    for title, column in zip(('Baseline consensus', 'After model disclosure', 'After pathology disclosure'), CHOICES):
        choices = []
        for _, case in high.groupby('case_id'):
            choice, count = Counter(case[column]).most_common(1)[0]
            choices.append(choice if count >= 2 else 'no_majority')
        groups.append((title, choices))
    result = []
    for title, choices in groups:
        row = {'stage': title, 'n_cases': len(choices)}
        for choice in (*ORDINAL, 'no_majority'):
            row[choice] = choices.count(choice)
            row[choice + '_percent'] = 100 * row[choice] / len(choices)
        result.append(row)
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--operations', type=Path, required=True)
    args = parser.parse_args()
    decisions = pd.read_csv(args.decisions)
    actual = pd.read_csv(args.operations)
    summary, surgeons, _, detail, agreement = analyze(decisions, actual, 100000, 20260816)
    changes = detail.groupby('surgeon').apply(
        lambda g: pd.Series({'model_changes': (g[CHOICES[0]] != g[CHOICES[1]]).sum(),
                             'pathology_changes': (g[CHOICES[0]] != g[CHOICES[2]]).sum()}),
        include_groups=False)
    for table in (summary, surgeons, changes.reset_index(), agreement, high_risk_consensus(decisions, actual)):
        print(table.to_string(index=False))


if __name__ == '__main__':
    main()
