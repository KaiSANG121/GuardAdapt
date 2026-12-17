"""Read-only Phase 2B-Fix audit and tables."""
import hashlib

import numpy as np

from .phase2b_paths import OUT, entries
from .timelydagger_pca import read


def immutable_audit():
    manifest = OUT / "runtime/phase2b_fix/immutable.json"
    expected = read(manifest)
    roots = [*sorted(OUT.glob("b0_*.json")), OUT/"b2_flowdagger.json", OUT/"b4_multiseed.json",
             OUT/"b4_optional_flow.json", OUT/"cells/b2", OUT/"cells/b4"]
    current = {}
    for path in entries(roots):
        stat = path.lstat()
        fields = [stat.st_mode, stat.st_size, stat.st_mtime_ns]
        if path.is_file():
            with path.open("rb") as stream:
                fields.append(hashlib.file_digest(stream,"sha256").hexdigest())
        current[str(path.relative_to(OUT))] = fields
    assert current == expected, "B0/B2/B4 asset change"
    return dict(paths=len(current),files=sum(len(v)==4 for v in current.values()),differences=0,
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


def inspect_fix(blocks, old, aud, b0, quantities):
    b1,b3=blocks["b1"],blocks["b3"]
    frozen=immutable_audit()
    archive=OUT/"archived_b1_insample_bug"
    original=read(archive/"b1_timelydagger.json")
    original_m0=read(archive/"b1_cpu_fixed_comparison.json")
    cpu=b1["supplemental_m0"]
    dims={"8","16","32","64","128","226"}
    ids=b1["calibration_ids"]
    folds=[ids[i::5] for i in range(5)]
    assert ids==sorted(ids) and len(set(ids))==69 and b1["calibration_folds"]==folds
    assert cpu["episode_ids"]==original_m0["episode_ids"] and set(cpu["k_scan"])==dims
    assert b1["fixed_k_scan"]==cpu["k_scan"] and b1["k"]==b1["k95"]==cpu["default_k"]==226
    for dim in dims:
        cal=b1["calibration_scan"][dim]
        for method,fields in cal.items():
            for key,summary in fields.items():
                assert len(summary["peaks_in_id_order"])==69 and cpu["k_scan"][dim][method][key]["threshold"]==summary["threshold"]
    assert abs(cpu["k_scan"]["226"]["in_sample"]["smooth3"]["threshold"]-original["calibration"]["smooth3"]["threshold"])<1e-8
    before={key:quantities(c) for key,c in original["cells"].items()}
    result=dict(immutable_audit=frozen,original_b1_archive=str(archive),old_b1_cells=before,
                original_b1_threshold=original["calibration"]["smooth3"]["threshold"],b3_comparisons={},
                other_historical_paths=aud["other_historical_outputs"]["paths"],stub_sha256=aud["stub_sha256"])
    control=b0["latencies"]["merged5"]
    for key,c in b3.get("cells",{}).items():
        if not quantities(c):
            continue
        group,k=c["group"],c["k"]
        cost=c["main"]["single_lane_cost"]
        latency=[]
        for cohort in ("main","clean"):
            directory=OUT/"cells/b3"/group/"seed-0"/f"k{k}"/cohort
            for i in range(20):
                latency.extend(read(directory/f"episode-{i:03}.json")["external_gate"]["monitor_ms"])
        compare=dict(robometer=dict(**quantities(c),actual_k=c["actual_k"],status=c["status"],
                        combined_GiB=cost["process_memory"]["combined_GiB"],
                        standalone_GiB=b3["standalone_memory"]["worker_GiB"],
                        mean_ms=float(np.mean(latency)),p95_ms=float(np.percentile(latency,95)),
                        score_count=len(latency),chunk_ms=cost["chunk_ms"]),
                     arm_c_seed0=quantities(old[group,k]),arm_c_merged={})
        for seed in (1,2):
            ref=blocks["b4"]["cells"][f"{group}/seed-{seed}/k{k}"]
            compare["arm_c_merged"][str(seed)]=dict(**quantities(ref),actual_k=k,chunk_ms=control["mean_chunk_ms"],
                        peak_allocated_GiB=control["peak_allocated_GiB"])
        result["b3_comparisons"][key]=compare
    worker=b3.get("worker",{})
    conditions=dict(fix_immutable_assets=frozen["differences"]==0,
                    fixed_oos=b1["calibration_method"]=="five_fold_oos" and cpu["n"]==155,
                    official_progress=worker.get("model")=="lerobot/Robometer-4B" and
                    worker.get("base_model_id")=="Qwen/Qwen3-VL-4B-Instruct" and worker.get("reward_output")=="progress" and
                    0<=b3.get("smoke",{}).get("progress",-1)<=1,
                    fixed_resource_comparisons=len(result["b3_comparisons"])==3,
                    protected_inventory=aud["paths"]==496929 and aud["other_historical_outputs"]["paths"]==150003 and
                    aud["distributions"]==202 and aud["stub_bytes"]==452)
    if b3.get("calibration_ids"):
        from guard_adapt.v3.monitor_v3 import threshold
        assert set(ids)==set(b3["calibration_ids"]) and len(b3["calibration_ids"])==69
        peaks,timings=[],[]
        for eid in ids:
            receipt=read(OUT/"robometer_calibration"/(eid+".json"))
            assert receipt["id"]==eid and receipt["revision"]==worker["revision"]
            trace=receipt["trace"]
            assert all(0<=r["reward"]<=1 and r["monitor_ms"]>0 for r in trace)
            peaks.append(max(r["score"] for r in trace))
            assert peaks[-1]==receipt["peak"]
            timings.extend(r["monitor_ms"] for r in trace)
        assert threshold(sorted(peaks),.15)==b3["threshold"]
        assert sum(x>b3["threshold"] for x in peaks)==b3["calibration_false_alarms"]
        assert len(timings)==b3["scoring_calls"] and np.isclose(np.mean(timings),b3["mean_scoring_ms"])
        assert np.isclose(np.percentile(timings,95),b3["p95_scoring_ms"])
    config=dict(cv_folds=folds,bridge_dimensions=sorted(map(int,dims)),calibration_method="five_fold_oos",
                stream_exhaustion="evaluate the final model, main=20 and clean=20",
                robometer={k:b3.get(k) for k in ("short_env_steps","long_env_steps","minimum_drop","short_rho","long_rho","alpha","threshold")},
                robometer_checkpoint={k:worker.get(k) for k in ("model","revision","base_model_id","reward_output","max_frames","weights_sha256","packages")})
    return result,conditions,config


def add_tables(lines,blocks,fix,fmt):
    b1,b3=blocks["b1"],blocks["b3"]
    frozen=fix["immutable_audit"]
    lines.extend(["","## Phase 2B-Fix 局级样本外校准","",
                  f"B0、B2（含可选种子）、B4 共 {frozen['paths']:,} 个路径，内容或元数据差异为 0。"
                  f"另有 {fix['other_historical_paths']:,} 个历史输出路径与原快照一致。452 字节存根 SHA256 为 `{fix['stub_sha256']}`。","",
                  "旧 B1 全量留存在 archived_b1_insample_bug/。69 局按 episode_id 排序后交错分五折，部署基用全部 69 局拟合。","",
                  "| k | 校准 | 分数 | 阈值 | AUROC 全程 / Tcut | Recall | H-FPR | 中位 t* |",
                  "|---:|---|---|---:|---|---:|---:|---:|"])
    for dim, methods in sorted(b1["fixed_k_scan"].items(),key=lambda p:int(p[0])):
        for method,fields in methods.items():
            for field,m in fields.items():
                f=m["full"]
                lines.append(f"| {dim} | {method} | {field} | {m['threshold']:.3f} | {fmt(f['auroc'])} / {fmt(m['same_window']['auroc'])} | {fmt(f['recall']['value'])} | {fmt(f['h_fpr']['value'])} | {fmt(f['median_t_star'],1)} |")
    lines.extend(["","## 闭环修复前后与官方进度头对照","",
        "每格 main 与 clean 各 20 局。代理步数为零时 ROHE 分母为零，记为未定义。流耗尽按实际更新数验收留出覆盖。","",
        "| 方法 | 偏移 | 目标 / 实际 K | 状态 | OOD / Clean SR | 代理步 | ROHE | 主队列 AUROC / Tcut | Recall / H-FPR | 中位 t* |",
        "|---|---|---|---|---|---:|---:|---|---|---:|"])
    from .report_b import quantities
    old=read(OUT/"archived_b1_insample_bug/b1_timelydagger.json")["cells"]
    for label,cells in (("B1 样本内",old),("B1 五折",b1.get("cells",{})),("B3 官方",b3.get("cells",{}))):
        for c in cells.values():
            q=quantities(c)
            if q:
                t=c["main"]["gate"]["full"]["median_t_star"]
                lines.append(f"| {label} | {c['group']} | {c['k']} / {c.get('actual_k',c['k'])} | {c['status']} | {q['ood_sr']:.2f} / {q['clean_sr']:.2f} | {q['rescue_steps']} | {fmt(q['rohe'],5)} | {fmt(q['auroc'])} / {fmt(q['tcut_auroc'])} | {fmt(q['recall'])} / {fmt(q['h_fpr'])} | {fmt(t,1)} |")
    if not fix["b3_comparisons"]:
        return
    lines.extend(["","### Robometer 与 Arm C 缓存合并旁路","",
        "B3 使用 seed 0。B4 提供两个已启用缓存合并的 Arm C 流种子，共用留出名单。原有同种子 Arm C 配对检验见总表。"
        "B3 显存取 nvidia-smi 进程占用，独立值在校准后、加载 pi05 前采集，同驻值在该格单路稳态推理后采集。"
        "Arm C 的 8.18 GiB 为 B0 allocator 峰值。历史记录仅提供整块延迟。","",
        "| 格 / 方法 | 实际 K | OOD / Clean SR | 代理步 | ROHE | AUROC / Tcut | Recall / H-FPR | 独立 / 同驻 GiB | 打分均值 / P95 ms | 单路整块 ms |",
        "|---|---:|---|---:|---:|---|---|---|---|---:|"])
    for key,c in fix["b3_comparisons"].items():
        rows=[("Robometer",c["robometer"])]+[(f"Arm C s{s}",v) for s,v in c["arm_c_merged"].items()]
        for label,q in rows:
            lines.append(f"| {key} / {label} | {q['actual_k']} | {q['ood_sr']:.2f} / {q['clean_sr']:.2f} | {q['rescue_steps']} | {fmt(q['rohe'],5)} | {fmt(q['auroc'])} / {fmt(q['tcut_auroc'])} | {fmt(q['recall'])} / {fmt(q['h_fpr'])} | {fmt(q.get('standalone_GiB'),2)} / {fmt(q.get('combined_GiB'),2)} | {fmt(q.get('mean_ms'),2)} / {fmt(q.get('p95_ms'),2)} | {fmt(q['chunk_ms'],2)} |")
    lines.extend(["",f"69 局校准共 {b3['scoring_calls']} 次打分，均值 {b3['mean_scoring_ms']:.2f} ms，P95 {b3['p95_scoring_ms']:.2f} ms。"])
