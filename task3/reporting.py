
"""Compact CSV summaries, paired prompt uncertainty, and figures for Task 3."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


KEYS = {
    "markov_test": ("sampler",), "markov_joint": ("sampler","sequence"),
    "cache_validation": ("case","gamma","cap"),
    "model_parameters": ("checkpoint",), "merge_checks": ("checkpoint",),
    "teacher_pool": ("id",), "presentations": ("checkpoint","presentation"),
    "training_curve": ("checkpoint","update"), "training_costs": ("checkpoint",),
    "standalone_answers": ("checkpoint","id"), "bank_generation": ("bank","id"),
    "prefix_bank": ("bank","prompt_id","position"),
    "prefix_metrics": ("bank","id","position","checkpoint"),
    "prefix_completed": ("bank","id"), "warmup": ("checkpoint","mode","gamma"),
    "benchmark_pairs": ("checkpoint","mode","id","gamma","repeat"),
    "speculative_rounds": ("checkpoint","mode","id","gamma","repeat","round"),
    "matched_continuations": ("checkpoint","mode","id","gamma","repeat"),
    "isolated_cost": ("checkpoint","model_role","context_tokens","forward_tokens"),
}


def rows(path):
    if not path.is_file():
        return []
    result = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
    return result


def table(root, name):
    data = rows(root/f"{name}.jsonl")
    keys = KEYS[name]
    return list({tuple(row.get(key) for key in keys):row for row in data}.values())


def write_csv(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def mean(values):
    values=list(values)
    return float(np.mean(values)) if values else None


def group(records, keys, with_all=None):
    groups=defaultdict(list)
    for row in records:
        key=tuple(row[k] for k in keys)
        groups[key].append(row)
        if with_all in keys:
            ix=keys.index(with_all)
            groups[key[:ix]+("all",)+key[ix+1:]].append(row)
    return groups


def average(rows, key):
    return mean(r[key] for r in rows if r.get(key) is not None)


def ratio(a,b):
    return float(a/b) if b else None


def bootstrap(values, rng):
    values=np.asarray(values,dtype=float)
    means=values[rng.integers(len(values),size=(2000,len(values)))].mean(-1)
    return dict(estimate=float(values.mean()),lower_95=float(np.quantile(means,.025)),
                upper_95=float(np.quantile(means,.975)),prompts=len(values),replicates=2000)


def break_even(gamma,cost):
    if cost<=1:
        return 0.
    if cost>=gamma+1:
        return None
    lo,hi=0.,1.
    for _ in range(40):
        p=(lo+hi)/2
        if 1+sum(p**j for j in range(1,gamma+1))>cost:
            hi=p
        else:
            lo=p
    return hi


def benchmark_tables(pairs, isolated, training, merges, pool_cost, output):
    if not pairs:
        return [],[]
    groups=group(pairs,("checkpoint","mode","gamma","workload"),"workload")
    isolation={(r["checkpoint"],r["model_role"],r["context_tokens"],r["forward_tokens"]):r["seconds"]
               for r in isolated}
    costs={r["checkpoint"]:r["training_wall_s"] for r in training}
    merge={r["checkpoint"]:r["merge_s"] for r in merges}
    merged_groups={k:v for k,v in groups.items() if not k[0].endswith("_unmerged")}
    controls=[]
    summary=[]
    rng=np.random.default_rng(6304)
    for (label,mode,gamma,workload), subset in sorted(groups.items()):
        output_tokens=sum(r["output_tokens"] for r in subset)
        accepted=sum(r["accepted"] for r in subset)
        examined=sum(r["examined"] for r in subset)
        proposed=sum(r["proposed"] for r in subset)
        verifications=sum(r["target_passes"] for r in subset)
        detail=dict(checkpoint=label,mode=mode,gamma=gamma,workload=workload,pairs=len(subset),
                    distinct_prompts=len({r["id"] for r in subset}),alpha_examined=ratio(accepted,examined),
                    alpha_proposed=ratio(accepted,proposed),accepted_prefix=ratio(accepted,verifications),
                    verifications_per_token=ratio(verifications,output_tokens),
                    draft_passes_per_token=ratio(sum(r["draft_passes"] for r in subset),output_tokens),
                    mean_output_tokens=average(subset,"output_tokens"),mean_target_output_tokens=average(subset,"target_output_tokens"),
                    speedup=mean(r["tokens_per_second"]/r["target_tokens_per_second"] for r in subset),
                    latency_s=average(subset,"total_s"),target_latency_s=average(subset,"target_only_total_s"),
                    eos_rate=average(subset,"eos"),truncation_rate=average(subset,"truncated"),
                    peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in subset))
        for key in ("prefill_s","decode_s","draft_s","verify_s","accept_s","cache_s","host_s"):
            detail[f"mean_{key}"]=average(subset,key)
        context=min((32,128,512),key=lambda n:abs(n-np.median([r["prompt_tokens"] for r in subset])))
        target_step=isolation.get((label,"target",context,1))
        draft_step=isolation.get((label,"draft",context,1))
        verify=isolation.get((label,"target",context,gamma))
        synced_round_verify=ratio(sum(r.get("verify_s") or 0 for r in subset),verifications)
        if target_step and draft_step and verify:
            c=draft_step/target_step
            vgamma=verify/target_step
            alpha=detail["alpha_examined"] or 0.
            threshold=break_even(gamma,gamma*c+vgamma)
            detail.update(isolated_context=context,c=c,v_gamma=vgamma,
                          observed_verify_ratio=ratio(synced_round_verify,target_step),
                          projected_speedup=(1+sum(alpha**j for j in range(1,gamma+1)))/(gamma*c+vgamma),
                          break_even_alpha=threshold,break_even_exists=threshold is not None)
        if label in costs:
            upfront=costs[label]+merge.get(label,0)+(pool_cost if label.startswith("off_") else 0)
            shared_upfront=upfront-(pool_cost/2 if label.startswith("off_") else 0)
            savings=detail["target_latency_s"]-detail["latency_s"]
            detail.update(upfront_s=upfront,upfront_if_teacher_pool_shared_s=shared_upfront,
                          seconds_saved_per_request=savings,amortization_requests=upfront/savings if savings>0 else None)
        summary.append(detail)

        if mode != "eos":
            continue
        subset_prompt=group(subset,("id",))
        estimates=[mean(r["tokens_per_second"]/r["target_tokens_per_second"] for r in rs) for rs in subset_prompt.values()]
        controls.append(dict(checkpoint=label,gamma=gamma,workload=workload,
                             metric="speedup_vs_target_only",**bootstrap(estimates,rng)))
        baseline="off_6304" if label.endswith("_unmerged") else "original"
        ref=merged_groups.get((baseline,mode,gamma,workload))
        if not ref or label=="original":
            continue
        latest={(r["id"],r["repeat"]):r for r in subset}
        deltas=defaultdict(list)
        speed_deltas=defaultdict(list)
        latency_deltas=defaultdict(list)
        for r in ref:
            key=(r["id"],r["repeat"])
            if key not in latest:
                continue
            this=latest[key]
            deltas[r["id"]].append(this["accepted"]/max(1,this["examined"])-r["accepted"]/max(1,r["examined"]))
            speed_deltas[r["id"]].append(this["tokens_per_second"]/this["target_tokens_per_second"]-
                                        r["tokens_per_second"]/r["target_tokens_per_second"])
            latency_deltas[r["id"]].append(this["total_s"]-r["total_s"])
        for metric, paired in ((f"acceptance_difference_vs_{baseline}",deltas),
                               (f"speedup_difference_vs_{baseline}",speed_deltas),
                               (f"latency_difference_s_vs_{baseline}",latency_deltas)):
            if paired:
                controls.append(dict(checkpoint=label,gamma=gamma,workload=workload,metric=metric,
                                     **bootstrap([mean(v) for v in paired.values()],rng)))
        if label in costs and latency_deltas:
            improvement=-mean(mean(v) for v in latency_deltas.values())
            detail["seconds_saved_vs_original_speculation"] = improvement
            detail["amortization_requests_vs_original"] = detail["upfront_s"]/improvement if improvement>0 else None

    lengths=[]
    for row in pairs:
        n=row["output_tokens"]
        row["output_bin"]="01–16" if n<=16 else "17–32" if n<=32 else "33–48" if n<=48 else "49–64"
    for key, subset in group(pairs,("checkpoint","mode","gamma","workload","output_bin"),"workload").items():
        lengths.append(dict(zip(("checkpoint","mode","gamma","workload","output_bin"),key),
                            pairs=len(subset),alpha=ratio(sum(r["accepted"] for r in subset),sum(r["examined"] for r in subset)),
                            mean_output_tokens=average(subset,"output_tokens"),latency_s=average(subset,"total_s"),
                            tokens_per_second=average(subset,"tokens_per_second")))
    write_csv(output/"speculative_summary.csv",summary)
    write_csv(output/"speculative_by_output_length.csv",lengths)
    write_csv(output/"paired_bootstrap_intervals.csv",controls)
    return summary,controls


def prefix_tables(raw, bank, benchmark, output):
    if not raw:
        return []
    keys=("checkpoint","bank","workload","bin")
    measures=("forward_kl","reverse_kl","tv","expected_acceptance","greedy_agreement")
    logs=raw+[dict(r,bin="all") for r in raw]
    summary=[dict(zip(keys,k),prefixes=len(rs),**{name:average(rs,name) for name in measures})
             for k,rs in group(logs,keys,"workload").items()]
    write_csv(output/"prefix_alignment_summary.csv",summary)
    dispersion=[]
    by=group([dict(r,method=r["checkpoint"].split("_")[0]) for r in summary if r["checkpoint"]!="original"],
             ("method","bank","workload","bin"))
    for k, rs in by.items():
        if len({r["checkpoint"] for r in rs})==2:
            dispersion.append(dict(zip(("method","bank","workload","bin"),k),seeds=2,
                **{f"{m}_seed_sd":float(np.std([r[m] for r in rs],ddof=1)) for m in measures}))
    write_csv(output/"prefix_seed_dispersion.csv",dispersion)

    controls=[]
    rng=np.random.default_rng(6304)
    selected=[r for r in logs if r["checkpoint"]=="original" and r["bank"] in ("teacher","original_speculative")]
    for (workload,window), records in group(selected,("workload","bin"),"workload").items():
        grouped=group(records,("bank","id"))
        pairs={k[1] for k in grouped if k[0]=="teacher" and ("original_speculative",k[1]) in grouped}
        for metric in measures:
            differences=[average(grouped["original_speculative",pid],metric)-
                         average(grouped["teacher",pid],metric) for pid in sorted(pairs)]
            if differences:
                controls.append(dict(workload=workload,bin=window,metric=metric,
                                     contrast="original_speculative_minus_teacher",**bootstrap(differences,rng)))
    for workload, records in group([r for r in bank if r["bank"] in ("teacher","original_speculative")],("workload",),"workload").items():
        unique={(r["bank"],r["prompt_id"]):r["source_length"] for r in records}
        lengths=[value-unique["teacher",pid] for (source,pid),value in unique.items()
                 if source=="original_speculative" and ("teacher",pid) in unique]
        if lengths:
            controls.append(dict(workload=workload[0],bin="all",metric="generated_length",
                                 contrast="original_speculative_minus_teacher",**bootstrap(lengths,rng)))
    write_csv(output/"prefix_distribution_consistency.csv",controls)
    actual={(r["checkpoint"],r["workload"],r["gamma"]):r["alpha_examined"] for r in benchmark if r["mode"]=="eos"}
    write_csv(output/"expected_vs_empirical.csv",[
        dict(r, empirical_gamma2=actual.get((r["checkpoint"],r["workload"],2)),
             empirical_gamma4=actual.get((r["checkpoint"],r["workload"],4)))
        for r in summary if r["bin"]=="all"])
    unequal=[r for r in raw if not r["greedy_agreement"]]
    disagreements=[]
    for _, prompt_rows in group(unequal,("workload","bank")).items():
        fixed_ids=sorted({r["id"] for r in prompt_rows})[:2]
        for pid in fixed_ids:
            positions=sorted({r["position"] for r in prompt_rows if r["id"]==pid})[:2]
            disagreements.extend(r for r in raw if r["id"]==pid and r["bank"]==prompt_rows[0]["bank"] and r["position"] in positions)
    write_csv(output/"aligned_prefix_disagreements.csv",disagreements)
    return summary


def figures(output, tables, benchmarks, prefixes, answers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig,name):
        fig.savefig(output/name,dpi=170,bbox_inches="tight")
        plt.close(fig)

    if tables["markov_joint"]:
        fig,ax=plt.subplots(figsize=(11,4))
        for (sampler,),data in group(tables["markov_joint"],("sampler",)).items():
            data=sorted(data,key=lambda r:r["sequence"])
            ax.plot([r["sequence"] for r in data],[r["observed_probability"] for r in data],marker=".",label=sampler)
        ax.plot([r["sequence"] for r in data],[r["expected_probability"] for r in data],ls="--",label="target")
        ax.set(ylabel="Joint probability",xlabel="Three-token sequence")
        ax.tick_params(axis="x",rotation=45)
        ax.legend()
        save(fig,"markov_joint.png")
    if tables["training_curve"]:
        fig,ax=plt.subplots(figsize=(8,4))
        for (label,), data in group(tables["training_curve"],("checkpoint",)).items():
            data=sorted(data,key=lambda r:r["scored_tokens"])
            ax.plot([r["scored_tokens"] for r in data],[r["loss"] for r in data],label=label,alpha=.8)
        ax.set(xlabel="Teacher-scored tokens",ylabel="Forward KL per update")
        ax.legend()
        save(fig,"training_curves.png")
    if prefixes:
        fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
        for ax,workload in zip(axes,("math","familiar","shifted")):
            subset=[r for r in prefixes if r["workload"]==workload and r["bank"]=="teacher" and r["bin"]!="all"]
            for (label,), data in group(subset,("checkpoint",)).items():
                data=sorted(data,key=lambda r:r["bin"])
                ax.plot([r["bin"] for r in data],[r["expected_acceptance"] for r in data],marker=".",label=label)
            ax.set(title=workload,xlabel="Response position")
        axes[0].set_ylabel("Expected acceptance on teacher prefixes")
        if axes[0].lines:
            axes[0].legend(fontsize=7)
        save(fig,"prefix_alignment.png")
    primary=[r for r in benchmarks if r["mode"]=="eos" and r["workload"]=="all"]
    if primary:
        fig,axes=plt.subplots(1,2,figsize=(11,5))
        for (gamma,), data in group(primary,("gamma",)).items():
            chosen=[r for r in data if r.get("projected_speedup") is not None]
            if chosen:
                axes[0].scatter([r["projected_speedup"] for r in chosen],[r["speedup"] for r in chosen],label=f"γ={gamma}")
                for r in chosen:
                    axes[0].annotate(r["checkpoint"],(r["projected_speedup"],r["speedup"]),fontsize=7)
        axes[0].axhline(1,ls="--",color="gray")
        axes[0].set(xlabel="Projected speedup",ylabel="Measured speedup")
        if axes[0].collections:
            axes[0].legend()
        components=("draft_s","verify_s","accept_s","cache_s","host_s")
        baseline=np.zeros(len(primary))
        for key in components:
            heights=np.array([r.get(f"mean_{key}") or 0 for r in primary])
            axes[1].bar(range(len(primary)),heights,bottom=baseline,label=key)
            baseline+=heights
        axes[1].set_xticks(range(len(primary)),labels=[f"{r['checkpoint']} γ={r['gamma']}" for r in primary],rotation=60)
        axes[1].set_ylabel("Mean seconds per response")
        axes[1].legend(fontsize=7)
        save(fig,"measured_and_projected_cost.png")
    if answers:
        fig,ax=plt.subplots(figsize=(10,4))
        for (workload,), data in group([r for r in answers if r["workload"]!="all"],("workload",)).items():
            ax.plot([r["checkpoint"] for r in data],[r["accuracy"] for r in data],marker="o",label=workload)
        ax.set(ylabel="Standalone accuracy",ylim=(0,1))
        if ax.lines:
            ax.legend()
        save(fig,"standalone_accuracy.png")


def export(root):
    output=root/"report"
    output.mkdir(parents=True,exist_ok=True)
    tables={name:table(root,name) for name in KEYS}
    pool_s=sum(r["teacher_generation_s"] for r in tables["teacher_pool"])
    merging={r["checkpoint"]:r["merge_s"] for r in tables["merge_checks"]}
    distillation=[]
    for row in tables["training_costs"]:
        pool=pool_s if row["method"]=="off" else 0.
        merge=merging.get(row["checkpoint"],0.)
        distillation.append(dict(row,teacher_generation_s=pool,merge_s=merge,
             standalone_upfront_s=row["training_wall_s"]+pool+merge,
             upfront_if_teacher_pool_shared_s=row["training_wall_s"]+pool/2+merge))
    write_csv(output/"distillation_cost_summary.csv",distillation)
    bench,_=benchmark_tables(tables["benchmark_pairs"],tables["isolated_cost"],tables["training_costs"],
                            tables["merge_checks"],pool_s,output)
    prefixes=prefix_tables(tables["prefix_metrics"],tables["prefix_bank"],bench,output)
    answers=[]
    for (label,workload), data in group(tables["standalone_answers"],("checkpoint","workload"),"workload").items():
        answers.append(dict(checkpoint=label,workload=workload,count=len(data),accuracy=average(data,"correct"),
                            extractable=average(data,"extractable"),format_compliance=average(data,"format_compliant"),
                            eos_rate=mean(r["termination"]=="eos" for r in data),
                            cap_rate=mean(r["termination"]=="cap" for r in data)))
    write_csv(output/"standalone_summary.csv",answers)
    for name,records in tables.items():
        write_csv(output/f"{name}.csv",records)
    figures(output,tables,bench,prefixes,answers)
