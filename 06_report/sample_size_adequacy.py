"""Assumption-grid screening for independent binary-outcome model development.

Riley et al., Stat Med 2019, doi:10.1002/sim.7992, Eqs 11/26/27.
Correction doi:10.1002/sim.8409 affects survival Eq13, not binary outcomes.
No patient data or fitted performance is used. This is NOT a ridge, cluster,
external-validation, or CV-fold adequacy formula. No dependency beyond Python.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

VERSION = "independent_binary_assumption_grid_v001_20261128"
DISCLAIMER = (
    "Hypothetical independent-observation development-size screening only; "
    "not a proof of ridge, clustered-row, CV, calibration-precision, or external-validation adequacy. "
    "Anticipated Rcs2 values are assumptions, not reverse-engineered from observed AUROC."
)


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1")
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1")


def maximum_cox_snell(pi):
    """Maximum binary Cox-Snell R2 from the Bernoulli null likelihood."""
    _probability(pi, "pi")
    return -math.expm1(2.0 * (pi * math.log(pi) + (1.0 - pi) * math.log1p(-pi)))


def shrinkage_n(p, anticipated_rcs2, shrinkage):
    """Continuous n from Eq11; round UP only after evaluating each criterion."""
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError("p must be a positive integer candidate slope-parameter count")
    _probability(shrinkage, "shrinkage")
    _probability(anticipated_rcs2, "anticipated_rcs2")
    if anticipated_rcs2 >= shrinkage:
        raise ValueError("anticipated_rcs2/shrinkage must be below 1")
    return p / ((shrinkage - 1.0) * math.log1p(-anticipated_rcs2 / shrinkage))


def independent_binary_requirements(p, pi, anticipated_rcs2,
                                    shrinkage_target=0.9, delta_nagelkerke=0.05,
                                    risk_margin=0.03, z=1.96):
    """Three criteria with full precision (integer n is ceiling of their max)."""
    _probability(pi, "pi")
    _probability(anticipated_rcs2, "anticipated_rcs2")
    _probability(shrinkage_target, "shrinkage_target")
    _probability(delta_nagelkerke, "delta_nagelkerke")
    _probability(risk_margin, "risk_margin")
    if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")
    rmax = maximum_cox_snell(pi)
    if anticipated_rcs2 >= rmax:
        raise ValueError("anticipated_rcs2 must be below the binary maximum at the assumed pi")
    s2 = anticipated_rcs2 / (anticipated_rcs2 + delta_nagelkerke * rmax)
    n1 = shrinkage_n(p, anticipated_rcs2, shrinkage_target)
    n2 = shrinkage_n(p, anticipated_rcs2, s2)
    n3 = (z / risk_margin) ** 2 * pi * (1.0 - pi)
    raw = (n1, n2, n3)
    n = math.ceil(max(raw))
    return {
        "candidate_slopes_p": p, "assumed_pi": pi,
        "anticipated_rcs2_assumption": anticipated_rcs2,
        "maximum_rcs2_at_assumed_pi": rmax,
        "shrinkage_target": shrinkage_target,
        "delta_nagelkerke": delta_nagelkerke,
        "risk_margin_95pct": risk_margin, "normal_z": z,
        "criterion2_required_shrinkage": s2,
        "criterion1_n_continuous": n1, "criterion2_n_continuous": n2,
        "criterion3_n_continuous": n3,
        "criterion1_n_ceil": math.ceil(n1), "criterion2_n_ceil": math.ceil(n2),
        "criterion3_n_ceil": math.ceil(n3),
        "required_n_independent_assumption": n,
        "binding_criterion": "|".join(str(i + 1) for i, v in enumerate(raw)
                                      if math.isclose(v, max(raw), rel_tol=1e-12)),
        "expected_events_at_required_n": n * pi,
        "expected_events_per_candidate_slope": n * pi / p,
        "scope": "independent_binary_development_assumption_screen_only",
    }


def assumption_grid():
    out = []
    for outcome, pis, rvalues, margin in (
        ("readmission", (0.15, 0.18), (0.02, 0.05, 0.10, 0.15), 0.03),
        ("mortality", (0.03,), (0.005, 0.01, 0.02, 0.05), 0.01),
    ):
        for pi in pis:
            for rcs in rvalues:
                for p in (4, 7, 10):
                    out.append({"outcome": outcome,
                                **independent_binary_requirements(p, pi, rcs, risk_margin=margin)})
    return out


def compare_independent_sample(sample, grid):
    """Accept ONLY aggregate, one-index-per-person samples selected before labels.

    Validation of the supplied contract does not independently verify its truth.
    A row above a hypothetical threshold is not declared scientifically adequate.
    """
    required = {"name", "outcome", "n_indexes", "n_people", "n_events",
                "one_index_per_person", "index_selected_before_labels_and_features",
                "original_split", "interior_rule"}
    if not isinstance(sample, dict) or required.difference(sample):
        raise ValueError("sample summary misses required independent-sample metadata")
    if sample["one_index_per_person"] is not True or sample["index_selected_before_labels_and_features"] is not True:
        raise ValueError("Only a declared one-index-per-person design selected before labels/features is supported")
    for k in ("n_indexes", "n_people", "n_events"):
        if isinstance(sample[k], bool) or not isinstance(sample[k], int) or sample[k] < 0:
            raise ValueError(f"{k} must be a nonnegative integer")
    n = sample["n_indexes"]
    if n <= 0 or n != sample["n_people"] or not 0 <= sample["n_events"] <= n:
        raise ValueError("Independent comparison requires positive n_indexes == n_people and valid event count")
    if sample["original_split"] != "train" or not sample["interior_rule"]:
        raise ValueError("This attachment accepts original train, declared interior-rule samples only")
    if sample["outcome"] not in {"readmission", "mortality"}:
        raise ValueError("Unsupported outcome")
    rows = []
    for row in grid:
        if row["outcome"] != sample["outcome"]:
            continue
        required_n = row["required_n_independent_assumption"]
        rows.append({**row, "sample_name": sample["name"], "observed_independent_n": n,
                     "observed_events": sample["n_events"], "observed_event_fraction": sample["n_events"] / n,
                     "independent_n_minus_hypothetical_requirement": n - required_n,
                     "n_at_or_above_this_hypothetical_requirement": n >= required_n,
                     "comparison_interpretation": "conditional_screen_not_adequacy_declaration"})
    return rows


def worked_example_check():
    result = independent_binary_requirements(24, 0.174, 0.288, risk_margin=0.05)
    return {
        "example": "Riley2019_Chagas_section5.1",
        "full_precision": result,
        "published_criterion1_n_ceil": 623,
        "published_criterion3_n_ceil": 221,
        "published_rounded_criterion2_n_ceil": 668,
        "rounded_Rmax_0p60_implies_S2_unrounded": 0.288 / (0.288 + 0.05 * 0.60),
        "rounded_S2_0p906_n_continuous": shrinkage_n(24, 0.288, 0.906),
        "rounded_S2_0p906_n_ceil": math.ceil(shrinkage_n(24, 0.288, 0.906)),
        "explanation": "Published example rounds maximum Rcs2 to0.60 and S2 to0.906 before Eq11, giving668. Full-precision pi0.174 gives n2=661.097342726..., ceiling662; these are different rounding paths, not an erratum or exact equality.",
    }


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def markdown_report(grid, worked, comparisons):
    text = ["# ECOPD：樣本量充分性的假設敏感度附件", "",
            "日期：2026-11-28。此表不使用已見 AUROC 推算 R²，也不以20/5操作停止門檻證明樣本充分。", "",
            "所有 Rcs² 均為指定假設，並未聲稱具有相同族群的外部文獻依據。p為候選斜率參數數目，未計截距；四構面p4、單增三數值或三缺指示p7、兩者皆加p10。每一模型的候選參數均應據實申報。", "",
            "## 計算與限制", "",
            "沿 Riley2019 二元結局 Eqs11/26/27，採 shrinkage至少0.9、Nagelkerke R²樂觀差≤0.05，整體風險95%常態近似誤差回院±0.03、死亡±0.01。保留連續精度後將各準則最大n向上取整。這是獨立個體之傳統二元模型開發設計篩檢，並非ridge、病人群聚、多次住院、交叉驗證折或外部驗證的充分性公式。", "",
            "公式：Rmax=1−exp[2{πlnπ+(1−π)ln(1−π)}]；S2=Rcs²/(Rcs²+0.05Rmax)；n(S)=p/[(S−1)ln(1−Rcs²/S)]；n3=(1.96/風險誤差)²π(1−π)。所需n為max{n(.9),n(S2),n3}向上取整。", "",
            "已核對2019更正doi:10.1002/sim.8409：只修正生存分析Eq13的符號；本附件只實作binary，沒有沿用原生存式。", "",
            "## 指定假設表", "",
            "下列為所需獨立個體數；每列三種p依同一組假設分別計算，不是同一模型可事後選最有利R²。", "",
            "|結局|假設π|假設Rcs²|p4所需n|p7所需n|p10所需n|", "|---|---:|---:|---:|---:|---:|"]
    keys = []
    for row in grid:
        key = (row["outcome"], row["assumed_pi"], row["anticipated_rcs2_assumption"])
        if key not in keys:
            keys.append(key)
    for outcome, pi, rcs in keys:
        by_p = {r["candidate_slopes_p"]: r["required_n_independent_assumption"] for r in grid
                if (r["outcome"], r["assumed_pi"], r["anticipated_rcs2_assumption"]) == (outcome, pi, rcs)}
        text.append(f"|{outcome}|{pi:g}|{rcs:g}|{by_p[4]:,}|{by_p[7]:,}|{by_p[10]:,}|")
    text += ["", "完整CSV另列三準則各自n、主導準則、預期事件數與每參數事件數。這些是計算結果，不能解讀成固定EPP達標法。", "",
             "## 出版例核驗", "",
             "Chagas例p24、π=.174、Rcs²=.288：準則1 ceil=623、準則3 ceil=221，與原文一致。原文將Rmax先寫成.60，再將S2寫成.906，套公式得到667.412→668。本程式使用未四捨五入Rmax=.603208667767、S2=.905203695296，準則2為661.097342726→662。這是不同中間取整途徑；不把668和662稱為相等，也不將661.097向下取整為661。另原文2.3節p20、Rcs²=.1、S=.9寫1698；公式連續值1698.037403，本程式嚴格向上取整1699，並在測試同時保留出版數值所用整數近似1698。", "",
             "## 如何對照新樣本", "",
             "只能接收已事前選每人首次index、再判label/特徵可用性的original train interior彙總。程式要求n_indexes==n_people及選index先於label/特徵的宣告；此檢查不能獨立證實上游宣告的真實性。多次住院人次、獨立病人數、陽性病人數不可任選一個作有效n。", ""]
    if comparisons:
        for name in dict.fromkeys(r["sample_name"] for r in comparisons):
            rows = [r for r in comparisons if r["sample_name"] == name]
            passes = sum(r["n_at_or_above_this_hypothetical_requirement"] for r in rows)
            text.append(f"- {name}：一人一次n={rows[0]['observed_independent_n']:,}、事件{rows[0]['observed_events']:,}（觀測事件率{rows[0]['observed_event_fraction']:.3%}）；在{len(rows)}組指定假設中，n達到{passes}組的假設閾值。假設π仍按原grid保留，並未依觀測率或AUROC重新挑選。這僅是條件篩檢，不能宣告模型或驗證已充分；詳見sample_size_comparison.csv。")
    else:
        text.append("尚未提供符合上述條件的真實獨立樣本彙總，本次不做任何實際樣本達標／不足宣告。")
    text += ["", "R²越小時往往需要更多個體；若樣本低於某一組所需n，結論只能寫『在該R²、π、p與精度假設下未達此設計篩檢值』，不可一概說所有模型不足。若達到，也不能消除右界選擇、結局誤分類、欄位可得性、重複住院或資料適用性問題。死亡少事件仍須依其不確定性保持探索性。", "",
             "## 可重現執行", "", "```bash", "python sample_size_adequacy.py --output-dir sample_size_outputs", "# 待有正確aggregate contract後才加：--sample-summary independent_samples.json", "python -m unittest discover -s . -p test_sample_size_adequacy.py -v", "```", "",
             "sample-summary格式為{\"samples\":[{\"name\":\"...\",\"outcome\":\"readmission\",\"n_indexes\":正整數,\"n_people\":同一正整數,\"n_events\":整數,\"one_index_per_person\":true,\"index_selected_before_labels_and_features\":true,\"original_split\":\"train\",\"interior_rule\":\"上游凍結規則版本\"}]}。勿填逐人資料或虛構實數。", "",
             "## 來源", "", "Riley RD, et al. Statistics in Medicine.2019;38:1276–1296.doi:10.1002/sim.7992，Eqs11/26/27及5.1 worked example。https://pmc.ncbi.nlm.nih.gov/articles/PMC6519266/ 。", "",
             "Riley RD. Correction.Statistics in Medicine.2019;38:5672.doi:10.1002/sim.8409。https://pmc.ncbi.nlm.nih.gov/articles/PMC8097575/ 。本次PMC正文首開驗證碼牆，已另以原始更正全文搜尋結果核對其內容；出版者完整更正索引亦相符。", ""]
    return "\n".join(text)


def main():
    p = argparse.ArgumentParser(description=DISCLAIMER)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-summary", type=Path)
    args = p.parse_args()
    grid, worked, comparisons = assumption_grid(), worked_example_check(), []
    if args.sample_summary:
        payload = json.loads(args.sample_summary.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
            raise ValueError("sample-summary must be an object with samples array")
        for sample in payload["samples"]:
            comparisons.extend(compare_independent_sample(sample, grid))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "sample_size_assumption_grid.csv", grid)
    if comparisons:
        _write_csv(args.output_dir / "sample_size_comparison.csv", comparisons)
    elif (args.output_dir / "sample_size_comparison.csv").exists():
        (args.output_dir / "sample_size_comparison.csv").unlink()
    report = markdown_report(grid, worked, comparisons)
    (args.output_dir / "sample_size_adequacy_zh_TW.md").write_text(report, encoding="utf-8")
    summary = {"version": VERSION, "disclaimer": DISCLAIMER, "grid_rows": len(grid),
               "sample_comparison_rows": len(comparisons), "worked_example": worked,
               "independent_sample_summary_sha256": hashlib.sha256(args.sample_summary.read_bytes()).hexdigest() if args.sample_summary else None,
               "assumption_selection": "User-task specified sensitivity grid; no observed AUROC used",
               "correction_checked": "sim.8409 corrects survival Eq13 only; binary formulas unaffected"}
    (args.output_dir / "sample_size_calculation_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "completed", "grid_rows": len(grid),
                      "sample_comparison_rows": len(comparisons), "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
