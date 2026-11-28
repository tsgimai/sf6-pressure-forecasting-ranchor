from __future__ import annotations
import numpy as np

def require(condition,message):
    if not condition:raise ValueError(message)
def choose(groups, cfg):
    """Pick the band from normal errors only, then minimize response within it."""
    nref, delta = cfg['normal_reference_pa'], cfg['matching_delta_pa']
    r = [g for g in groups if g['family'] == 'R']
    e = [g for g in groups if g['family'] == 'E2']
    pairs = []
    for a in r:
        for b in e:
            if abs(a['normal_main'] - b['normal_main']) <= delta:
                midpoint = (a['normal_main'] + b['normal_main']) / 2
                pairs.append(dict(midpoint=midpoint, R_kappa_index=a['kappa_index'],
                                  E2_kappa_index=b['kappa_index'],
                                  normal_difference_pa=a['normal_main'] - b['normal_main']))
    if not pairs:
        return dict(status='INCONCLUSIVE_NO_ACTUAL_DEV_MATCH', reason='No actual fixed6 R/E2 pair within frozen delta',
                    matching_pairs=[], selected={}, confirm_allowed=False)
    pairs.sort(key=lambda p: (abs(p['midpoint'] - nref), p['midpoint'], p['R_kappa_index'], p['E2_kappa_index']))
    anchor = pairs[0]
    lower, upper = anchor['midpoint'] - delta / 2, anchor['midpoint'] + delta / 2
    selected = {}
    for family in ('R', 'E2', 'E1'):
        inside = [g for g in groups if g['family'] == family and lower <= g['normal_main'] <= upper]
        if inside:
            selected[family] = min(inside, key=lambda g: (g['response_main'], g['overall_main'],
                                                        g['positive_increment_main'], g['kappa_index']))
    require('R' in selected and 'E2' in selected, 'Anchor must provide both actual in-band candidates')
    require(abs(selected['R']['normal_main'] - selected['E2']['normal_main']) <= delta + 1e-12,
            'Selected pair is not actually matched')
    dominance = [g['kappa'] for g in e
                 if g['normal_main'] <= selected['R']['normal_main']
                 and g['response_main'] <= selected['R']['response_main']]
    return dict(status='DEV_MATCHED_FIXED6_MODELS_SELECTED', matching_pairs=pairs,
                anchor_pair=anchor, band_lower_pa=lower, band_upper_pa=upper,
                band_center_pa=anchor['midpoint'], selected=selected, confirm_allowed=True,
                E2_dev_weakly_dominating_selected_R_kappas=dominance,
                general_increment_claim_allowed_by_dev=not bool(dominance),
                confirmation_purpose='DESCRIPTIVE_ONLY_DEV_DOMINATED' if dominance else 'PREDEFINED_C1_CONFIRMATION',
                optional_E1_status='SELECTED_WITHIN_SAME_BAND' if 'E1' in selected else 'NOT_RUN_OR_NO_IN_BAND_GROUP')
