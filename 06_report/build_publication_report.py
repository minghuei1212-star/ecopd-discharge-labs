"""Build tables and figures from verified, locally generated run aggregates.

Detailed aggregate tables, including exact tail cells, are intermediate files
for the credentialed analysis environment. Use the phenotype disclosure step
for the publishable S6/S7 outputs.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from manuscript.build_manuscript_figures import plot_calibration

MODELS = ('LACE', 'LACE_MISSING3', 'LACE_VALUES3', 'LACE_LAB3')
OUTCOMES = ('readmission', 'mortality')
FAMILIES = ('main_interior', 'original_all_training', 'base_interior', 'all_s1_interior', 'main_first_interior',
            'main_interior_mortality_D30_excluded')


class InputError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InputError(message)


def read_json(path):
    path = Path(path)
    require(path.is_file(), '必要輸入未齊：' + path.name)
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise InputError('JSON無法讀取：' + path.name) from error
    require(isinstance(value, dict), 'JSON頂層必須是object：' + path.name)
    return value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_inputs(cohort_dir, model_dir, spec_path, verification_path):
    cs, flow = read_json(cohort_dir / 'run_status.json'), read_json(cohort_dir / '01_cohort_flow.json')
    ms = read_json(model_dir / 'run_status.json')
    census = read_json(model_dir / '01_sample_census.json')
    points = read_json(model_dir / '02_point_model_results.json')
    bootstrap = read_json(model_dir / '04_refit_bootstrap_results.json')
    runtime = read_json(model_dir / '03_runtime_only_pilot.json')
    require(cs.get('status') == 'completed' and cs.get('exit_code') == 0, 'Incomplete cohort run')
    require(cs.get('version') == 'publication_cohort_v001', 'Unexpected cohort version')
    for key in ('source_labels_features_and_original_metadata_unchanged', 'original_training_source_unchanged', 'metadata_sources_unchanged', 'raw_metadata_read_only'):
        require(cs.get(key) is True, 'metadata查核未通過：' + key)
    require(cs.get('complete_followup_proven') is False and flow.get('complete_followup_proven') is False, '不可把名目期末旗標當追蹤金標準')
    require(flow.get('outcome_independent_inclusion') is True, '缺少結局獨立納入宣告')
    require(ms.get('status') in ('completed', 'completed_feasibility_only') and ms.get('exit_code') == 0, '模型run尚未完成')
    require(ms.get('version') == 'publication_validation_v001', 'Unexpected model version')
    if spec_path is not None:
        require(ms.get('spec_sha256') == sha(spec_path), 'Effective analysis specification mismatch')
    require(isinstance(cs.get('enriched_training_rows_sha256'), str), 'Missing cohort integrity record')
    require(cs.get('original_training_rows') == ms.get('input_training_rows'), 'Training census mismatch')
    require(ms.get('input_sha256') == cs.get('enriched_training_rows_sha256'), '模型與metadata輸入SHA不符')
    for status in (cs, ms):
        require(status.get('original_test_scored') is False and status.get('patient_rows_exported') is False, '原test／逐筆資料防火牆不符')
    require(bootstrap.get('reserved_test_predictions_produced') is False and bootstrap.get('no_model_selected') is True, 'bootstrap研究定位不符')
    for directory, status, names in ((cohort_dir, cs, ('01_cohort_flow.json',)),
                                     (model_dir, ms, ('01_sample_census.json', '02_point_model_results.json', '03_runtime_only_pilot.json', '04_refit_bootstrap_results.json'))):
        for name in names:
            require(status.get('outputs_sha256', {}).get(name) == sha(directory / name), 'aggregate SHA不符：' + name)
    require(set(points) == set(FAMILIES) and set(census) == set(FAMILIES), '預定六個範圍不齊或多出未預定範圍')
    for family in FAMILIES:
        expected_outcomes = ('mortality',) if family == 'main_interior_mortality_D30_excluded' else OUTCOMES
        require(set(points[family]) == set(expected_outcomes), '結局清單不完整')
        for outcome in expected_outcomes:
            p, c = points[family][outcome], census[family][outcome]
            require(p.get('sample') == c.get('overall'), '模型與census分母不符')
            require(p.get('status') in ('evaluated_oof', 'blocked_feasibility', 'blocked_preprocessing'), '模型情境狀態未完成')
            if p['status'] == 'evaluated_oof':
                expected_models = set(MODELS if family in ('main_interior', 'original_all_training') else ('LACE', 'LACE_LAB3'))
                require(set(p.get('models', {})) == expected_models, '固定模型清單不符')
                require(p.get('original_test_scored') is False and p.get('model_selection_performed') is False, '個別模型定位不符')
                require(len(c.get('folds', [])) == 5, '固定5fold不完整')
                for model, metrics in p['models'].items():
                    require(all(finite(metrics.get(k)) for k in ('auroc', 'average_precision', 'brier')), '模型指標缺漏')
                    require(0 <= metrics['auroc'] <= 1 and 0 <= metrics['brier'] <= 1, '模型指標超界')
                if family == 'main_interior':
                    # Model-selected counts must agree with metadata outcome-complete census.
                    n = flow['groups']['main_3556']['strata']['interior']['model_census'][outcome]['all_four_primary_complete_known_outcome']
                    require(p['sample']['indexes'] == n['indexes'] and p['sample']['events'] == n['positive_indexes']
                            and p['sample']['people'] == n['people'], '上游metadata與主模型分母不符')
    require(runtime == bootstrap.get('runtime_plan'), 'runtime-only pilot紀錄不一致')
    require(runtime.get('chosen_attempted_replicates_per_outcome') in (250, 500), 'bootstrap次數不符事前runtime規則')
    require(runtime.get('timing_draws_included_in_intervals') is False
            and runtime.get('timing_comparison_values_saved_or_reported') is False, '計時pilot不可挑結果或混入CI')
    for outcome, b in bootstrap.get('outcomes', {}).items():
        require(outcome in OUTCOMES and b.get('n_attempted') == runtime['chosen_attempted_replicates_per_outcome'], 'bootstrap attempted不符')
        require(b.get('n_valid', 0) + b.get('n_invalid', 0) == b['n_attempted'], 'bootstrap有效／失敗加總不符')
        adequate = b.get('n_valid', 0) >= max(200, math.ceil(.95*b['n_attempted']))
        require(b.get('valid_fraction_at_least_95pct') == adequate, 'bootstrap區間精度門檻不符')
        if not adequate:
            require(all(v.get('lower') is None and v.get('upper') is None for pair in b.get('intervals_95', {}).values() for v in pair.values()), '精度不足不得印區間')
    verification = read_json(verification_path)
    require(verification.get('status') == 'passed' and verification.get('patient_rows_exported') is False,
            'Independent verification has not passed')
    require(verification.get('original_train_rows_checked') == cs['original_training_rows']
            and verification.get('original_reserved_test_predictions') == 0
            and verification.get('point_auroc_ap_brier_recomputed_independently') is True,
            'Independent verification is inconsistent with the runs')
    validate_tails(points, verification.get('prediction_tail_summary', []))
    return {'flow': flow, 'points': points, 'bootstrap': bootstrap, 'census': census, 'verification': verification}


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_tables(data, output):
    flow, points, bootstrap = data['flow'], data['points'], data['bootstrap']
    cohort_rows, model_rows, pair_rows, sens_rows, table1_rows, fold_rows = [], [], [], [], [], []
    for cohort, item in flow['groups'].items():
        for stratum, block in item['strata'].items():
            for outcome, c in block['outcomes'].items():
                cohort_rows.append({'cohort': cohort, 'stratum': stratum, 'outcome': outcome,
                                    **{k: c[k] for k in ('indexes', 'people', 'positive_indexes', 'negative_indexes', 'unknown_indexes', 'positive_people')},
                                    'A_missing': block['source_availability']['A_missing']})
    for family in FAMILIES:
        for outcome in points[family]:
            point = points[family][outcome]
            for fold in data['census'][family][outcome].get('folds', []):
                for role in ('development', 'validation'):
                    c = fold[role]
                    fold_rows.append({'family': family, 'outcome': outcome, 'fold': fold['fold'], 'role': role,
                                      **{k: c.get(k) for k in ('indexes', 'people', 'events', 'positive_people', 'negative_people')}})
            if point['status'] != 'evaluated_oof':
                sens_rows.append({'family': family, 'outcome': outcome, 'status': point['status'], 'model': '',
                                  'indexes': point['sample']['indexes'], 'people': point['sample']['people'], 'events': point['sample']['events'],
                                  'positive_people': point['sample']['positive_people'], 'auroc': None, 'average_precision': None, 'brier': None,
                                  'null_brier': None, 'calibration_slope': None})
                continue
            for model, metrics in point['models'].items():
                cal = metrics.get('calibration', {})
                row = {'family': family, 'outcome': outcome, 'status': point['status'], 'model': model,
                       'indexes': point['sample']['indexes'], 'people': point['sample']['people'], 'events': point['sample']['events'],
                       'positive_people': point['sample']['positive_people'], 'auroc': metrics['auroc'],
                       'average_precision': metrics['average_precision'], 'brier': metrics['brier'],
                       'null_brier': metrics.get('brier_null_fold_training_prevalence'), 'calibration_slope': cal.get('slope')}
                sens_rows.append(row)
                if family == 'main_interior':
                    b = bootstrap.get('outcomes', {}).get(outcome, {})
                    ci = b.get('model_intervals_95', {}).get(model, {})
                    model_rows.append({**row, 'n_slopes': metrics.get('n_design_slopes'),
                                       'calibration_intercept': cal.get('intercept'), 'CITL': cal.get('calibration_in_the_large'),
                                       **{metric + '_n_estimable': ci.get(metric, {}).get('n_estimable')
                                          for metric in ('auroc', 'average_precision', 'brier', 'calibration_slope', 'calibration_in_the_large')},
                                       **{metric + '_' + end: ci.get(metric, {}).get(end)
                                          for metric in ('auroc', 'average_precision', 'brier', 'calibration_slope', 'calibration_in_the_large')
                                          for end in ('lower', 'upper')}})
            if family == 'main_interior':
                b = bootstrap.get('outcomes', {}).get(outcome, {})
                for pair, differences in point.get('pairs', {}).items():
                    for metric in ('brier', 'auroc', 'average_precision'):
                        ci = b.get('intervals_95', {}).get(pair, {}).get(metric, {})
                        pair_rows.append({'family': family, 'outcome': outcome, 'comparison': pair, 'metric': metric,
                                          'point_difference': differences[metric], 'lower': ci.get('lower'), 'upper': ci.get('upper'),
                                          'n_attempted': b.get('n_attempted'), 'n_valid': b.get('n_valid'),
                                          'primary_comparison': outcome == 'readmission' and pair == 'LACE_LAB3__minus__LACE' and metric == 'brier'})
    strata = flow['groups']['main_3556']['strata']
    for stratum in ('all', 'interior', 'excluded_noninterior', 'first_interior_main_before_label_or_feature_filter'):
        block = strata[stratum]
        describes = [('candidate', block['table1_description'])] + [(o + '_model_sample', block['model_census'][o]['table1_description']) for o in OUTCOMES]
        for population, desc in describes:
            for feature, d in desc['numeric'].items():
                table1_rows.append({'stratum': stratum, 'population': population, 'feature': feature,
                                    'total_indexes': desc['indexes'], **d})
    for name, rows in [('cohort_flow.csv', cohort_rows), ('main_model_metrics.csv', model_rows),
                       ('paired_refit_intervals.csv', pair_rows), ('point_only_sensitivities.csv', sens_rows),
                       ('table1_numeric.csv', table1_rows), ('fold_census.csv', fold_rows)]:
        csv_write(output / name, rows)
    main_descriptions = []
    for outcome in OUTCOMES:
        group = strata['interior']['model_census'][outcome]
        sample = group['all_four_primary_complete_known_outcome']
        desc = group['table1_description']
        for variable, value in {
            'index_admissions': sample['indexes'], 'unique_patients': sample['people'],
            'positive_admissions': sample['positive_indexes'], 'event_positive_patients': sample['positive_people'],
            'recorded_category_F': desc['gender_counts'].get('F', 0),
            'no_observed_prior_completed_encounter': desc['source_availability']['no_observed_completed_prior_encounter'],
        }.items():
            main_descriptions.append({'outcome': outcome, 'characteristic': variable, 'count': value})
    csv_write(output / 'table1_counts.csv', main_descriptions)
    tail_rows = []
    for item in data.get('verification', {}).get('prediction_tail_summary', []):
        tail_rows.append({k: item[k] for k in ('family', 'outcome', 'model', 'n_indexes', 'n_positive_labels')} |
                         {'atleast_' + threshold + '_' + key: value for threshold, counts in item['at_or_above_threshold'].items() for key, value in counts.items()})
    csv_write(output / 'prediction_tail_diagnostics.csv', tail_rows)
    return {'cohort': cohort_rows, 'models': model_rows, 'pairs': pair_rows, 'sensitivity': sens_rows, 'table1': table1_rows}


def plot_cohort_flow(flow, output):
    """Figure uses prior frozen full-S1 count plus this run's actual train census."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    main = flow['groups']['main_3556']['strata']
    all_training = flow['groups']['all_original_training']['strata']['all']['outcomes']['readmission']
    main_count = main['all']['outcomes']['readmission']
    interior = main['interior']['outcomes']['readmission']
    excluded = main['excluded_noninterior']['outcomes']['readmission']
    return_sample = main['interior']['model_census']['readmission']['all_four_primary_complete_known_outcome']
    death_sample = main['interior']['model_census']['mortality']['all_four_primary_complete_known_outcome']
    # Previous completed S1 cohort = 4,237. This fixed earlier count is explicitly
    # labeled as prior-stage evidence; it is not inferred from current outcomes.
    prior_full_candidates = 4237
    reserved = prior_full_candidates - all_training['indexes']
    require(reserved == 854, '前階段凍結S1／原分組帳與本次train census不符')
    fig, ax = plt.subplots(figsize=(12, 8.6))
    ax.set(xlim=(0, 12), ylim=(.2, 10))
    ax.axis('off')
    def box(center_x, center_y, text, width=5.25, height=.95, fill='#eef4f8'):
        p = FancyBboxPatch((center_x-width/2, center_y-height/2), width, height,
                          boxstyle='round,pad=0.06,rounding_size=0.12', linewidth=1.2,
                          edgecolor='#32617e', facecolor=fill)
        ax.add_patch(p)
        ax.text(center_x, center_y, text, ha='center', va='center', fontsize=10.4, color='#163c55')
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                    linewidth=1.2, color='#32617e'))
    box(4.5, 9.2, f'Prior frozen S1-compatible candidate cohort\n{prior_full_candidates:,} index encounters')
    box(4.5, 7.6, f"Original training split only\n{all_training['indexes']:,} encounters / {all_training['people']:,} patients")
    box(4.5, 6.0, f"Main candidate membership\n{main_count['indexes']:,} encounters / {main_count['people']:,} patients")
    box(4.5, 4.4, f"Outcome-independent nominal interior rule\n{interior['indexes']:,} encounters / {interior['people']:,} patients", fill='#eaf3ed')
    for y1, y2 in ((8.65, 8.1), (7.05, 6.5), (5.45, 4.9)):
        arrow(4.5, y1, 4.5, y2)
    ax.text(7.55, 8.38, f'Original reserved test: {reserved:,}\nPreviously viewed; no new scoring', fontsize=9.7, va='center', color='#5e6066')
    ax.text(7.55, 6.8, f"Other training candidates: {all_training['indexes']-main_count['indexes']:,}\nRetained for cohort sensitivity", fontsize=9.7, va='center', color='#5e6066')
    ax.text(7.55, 5.18, f"Noninterior excluded: {excluded['indexes']:,}\nOld labels: {excluded['positive_indexes']:,} positive / {excluded['negative_indexes']:,} negative\n{excluded['unknown_indexes']:,} unresolved", fontsize=9.7, va='center', color='#5e6066')
    ax.text(4.5, 3.56, 'Then require known outcome and complete L/A/C/E;\nexact same sample for all four models within each outcome',
            fontsize=9.5, ha='center', va='center', color='#47515b')
    arrow(4.5, 3.02, 3.0, 2.72)
    arrow(4.5, 3.02, 9.0, 2.72)
    box(3., 2.12, f"Observed 30-day same-institution return\n{return_sample['indexes']:,} encounters / {return_sample['positive_indexes']:,} event encounters\n{return_sample['people']:,} patients / {return_sample['positive_people']:,} positive patients", height=1.08, fill='#edf3fb')
    box(9., 2.12, f"Linked 30-day death (exploratory)\n{death_sample['indexes']:,} encounters / {death_sample['positive_indexes']:,} event encounters\n{death_sample['people']:,} patients / {death_sample['positive_people']:,} positive patients", height=1.08, fill='#f5eef7')
    ax.text(6., .95, 'The nominal interior proxy does not prove complete follow-up.\nRepeated encounters and event encounters are not independent patients.\nOnly old positive labels survived in the excluded known-label stratum; this is selection, not a true 100% return rate.',
            ha='center', va='center', fontsize=9.1, color='#535d67')
    fig.suptitle('Figure 1. Amended original-training analysis flow', fontsize=14, y=.97, color='#163c55')
    fig.subplots_adjust(left=.02, right=.98, bottom=.01, top=.94)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'cohort_flow.png', dpi=180)
    fig.savefig(output / 'cohort_flow.pdf')
    plt.close(fig)



def independent_samples(flow, points):
    """Translate the pre-label first-index stratum to the S5 sample-size contract."""
    require(bool(flow.get('first_index_rule')) and bool(flow.get('rule')), 'Missing upstream index rule')
    block = flow['groups']['main_3556']['strata']['first_interior_main_before_label_or_feature_filter']
    samples = []
    for outcome in OUTCOMES:
        sample = points['main_first_interior'][outcome]['sample']
        source = block['model_census'][outcome]['all_four_primary_complete_known_outcome']
        require(sample['indexes'] == sample['people'] == source['indexes'] == source['people']
                and sample['events'] == source['positive_indexes'], 'Independent sample census differs')
        samples.append({'name': 'main_first_interior', 'outcome': outcome, 'n_indexes': sample['indexes'],
                        'n_people': sample['people'], 'n_events': sample['events'],
                        'one_index_per_person': True, 'index_selected_before_labels_and_features': True,
                        'original_split': 'train', 'interior_rule': flow['rule']})
    return {'samples': samples}


def validate_tails(points, tails):
    """Match the verifier's denominators and threshold counts to evaluated models."""
    expected = {
        (family, outcome, model): point['sample']
        for family, outcomes in points.items()
        for outcome, point in outcomes.items() if point['status'] == 'evaluated_oof'
        for model in point['models']
    }
    seen = set()
    for item in tails:
        key = (item['family'], item['outcome'], item['model'])
        require(key in expected and key not in seen, 'Unexpected or duplicate tail summary')
        seen.add(key)
        sample = expected[key]
        n, events = item['n_indexes'], item['n_positive_labels']
        require((n, events) == (sample['indexes'], sample['events']), 'Tail census mismatch')
        thresholds = item['at_or_above_threshold']
        require(set(thresholds) == {'0.5', '0.9'}, 'Both tail thresholds are required')
        prev_n, prev_events = n, events
        for threshold in ('0.5', '0.9'):
            above, pos = thresholds[threshold]['n_indexes'], thresholds[threshold]['n_positive_labels']
            require(type(above) is int and type(pos) is int and 0 <= pos <= above <= prev_n
                    and pos <= prev_events and above - pos <= prev_n - prev_events,
                    'Inconsistent threshold counts')
            prev_n, prev_events = above, pos
    require(seen == expected.keys(), 'Missing verified model tail summaries')


def render(cohort_dir, model_dir, verification, output, spec=None):
    data = load_inputs(cohort_dir, model_dir, spec, verification)
    # A partial or reused output directory could mix results from separate runs.
    require(not output.exists(), 'Choose a new aggregate output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workspace:
        staged = Path(workspace) / 'report'
        staged.mkdir()
        make_tables(data, staged)
        first = independent_samples(data['flow'], data['points'])
        (staged / 'independent_samples.json').write_text(json.dumps(first, indent=2) + '\n', encoding='utf-8')
        plot_cohort_flow(data['flow'], staged)
        plot_calibration(data['points'], staged)
        staged.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort-dir', required=True, type=Path)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--verification', required=True, type=Path)
    parser.add_argument('--spec', type=Path, help='Optional effective analysis specification used for the model run')
    parser.add_argument('--output-dir', required=True, type=Path, help='New directory in the local authorized environment')
    args = parser.parse_args()
    render(args.cohort_dir, args.model_dir, args.verification, args.output_dir, args.spec)
