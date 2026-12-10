"""Builds the result tables of the strict per-target paper from the saved JSON results.

Published rows are copied from the previous paper draft (paper_tifs/main_before_round3.tex); they are not re-run.
Our rows come from results/block_strict/*.json and results/block_p3_strict/p3_strict.json.
Bold = best value in a column (ties both bold), underline = second best. Written to paper_tifs/tables_strict.tex.

Usage (from the LSTS folder):  python tools/build_tables_strict.py
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(ROOT)
PAPER = os.path.join(BASE, "paper_tifs")
STRICT = json.load(open(os.path.join(BASE, "results", "block_strict", "strict_protocols.json")))
P3 = json.load(open(os.path.join(BASE, "results", "block_p3_strict", "p3_strict.json")))
BOOT = json.load(open(os.path.join(BASE, "results", "block_strict", "bootstrap.json")))
CPLX = json.load(open(os.path.join(BASE, "results", "block_strict", "complexity_strict.json")))
OLD = open(os.path.join(PAPER, "main_before_round3.tex"), encoding="utf-8").read()

TG = ["W", "S", "P", "C"]  # column order: CPS->W, CPW->S, CSW->P, PSW->C
TASK = {"W": "CPS$\\rightarrow$W", "S": "CPW$\\rightarrow$S", "P": "CSW$\\rightarrow$P", "C": "PSW$\\rightarrow$C"}
READ = [("search", r"Per-target search, one head (ours)"),
        ("fixed4", r"Fixed (3,6,9,12), four heads (ours)"),
        ("fixed12", r"Fixed (12), one head (ours)"),
        ("uniform", r"Per-target uniform, one head (ours)")]
PUB = ["SSDG", "SSAN", "IADG", "ViTAF", "MM-CDCN", "CMFL", "MMDG", "FLIP", "PA-FAS", "DADM", "FTG-FAS",
       "MMDG++", "RiSe", "MDAA", "AMA", "VP-FAS"]


def old_table(label):
    """published rows of the table with the given label, as (name, [floats...])"""
    i = OLD.index("\\label{" + label + "}")
    block = OLD[i:OLD.index("\\end{tabular}", i)]
    rows = []
    for line in block.split("\n"):
        s = line.strip()
        if "&" not in s or not any(s.startswith(p) for p in PUB):
            continue
        cells = [c.strip() for c in s.rstrip("\\").rstrip().split("&")]
        name = cells[0].replace("  ", " ").strip()
        if name == "ViTAF":
            name = "ViTAF \\tbd{ref}"
        nums = []
        for c in cells[1:]:
            c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c)
            c = re.sub(r"\\underline\{([^}]*)\}", r"\1", c)
            nums.append(float(c))
        rows.append((name, nums))
    return rows


def mark(rows, ncols):
    """rows: list of [name, nums]; returns formatted cells with bold/underline per column, pairs (HTER, AUC)
    HTER columns (even index) lower is better, AUC columns (odd index) higher is better"""
    out = [[None] * len(r[1]) for r in rows]
    for j in range(ncols):
        vals = sorted({round(r[1][j], 2) for r in rows}, reverse=(j % 2 == 1))
        best = vals[0]
        second = vals[1] if len(vals) > 1 else None
        for k, r in enumerate(rows):
            v = round(r[1][j], 2)
            s = f"{v:.2f}"
            if v == best:
                s = r"\textbf{" + s + "}"
            elif v == second:
                s = r"\underline{" + s + "}"
            out[k][j] = s
    return out


def ours_pairs(get):
    """get(readout) -> list of (HTER, AUC) per column; returns list for each readout"""
    return {r: get(r) for r, _ in READ}


def table_main():
    pub = old_table("tab:main")
    rows = [[n, v] for n, v in pub]
    for key, label in READ:
        per = STRICT["results"][key]["P1"]["per_target"]
        nums = []
        for t in TG:
            nums += [per[t]["HTER"], per[t]["AUC"]]
        nums += [STRICT["results"][key]["P1"]["mean_HTER"], STRICT["results"][key]["P1"]["mean_AUC"]]
        rows.append([label, nums])
    cells = mark(rows, 10)
    body = []
    for (n, _), c in zip(rows, cells):
        body.append(n + " & " + " & ".join(c) + r" \\")
    head = ("\\begin{table*}[t]\n\\centering\n"
            "\\caption{Comparison with published methods under Protocol 1 (complete modalities). Published rows are "
            "taken from the cited papers and were not re-run; their backbones and training budgets differ from ours and "
            "were not matched. Our rows are re-evaluated under the same protocol, and each target's selection uses only "
            "the other three datasets (Section~III-D). Tied HTER values are both bold.}\n"
            "\\label{tab:main}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.2pt}\n"
            "\\begin{tabular}{lcccccccccc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{CPS$\\rightarrow$W} & \\multicolumn{2}{c}{CPW$\\rightarrow$S} & "
            "\\multicolumn{2}{c}{CSW$\\rightarrow$P} & \\multicolumn{2}{c}{PSW$\\rightarrow$C} & "
            "\\multicolumn{2}{c}{Average} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} "
            "\\cmidrule(lr){8-9} \\cmidrule(lr){10-11}\nMethod & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & "
            "HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & "
            "HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ \\\\\n\\midrule\n")
    pubbody, oursbody = body[:len(pub)], body[len(pub):]
    return head + "\n".join(pubbody) + "\n\\midrule\n" + "\n".join(oursbody) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"


def table_p2():
    pub = old_table("tab:p2")
    rows = [[n, v] for n, v in pub]
    for key, label in READ:
        res = STRICT["results"][key]
        nums = []
        for c in ["P2_D", "P2_I", "P2_DI"]:
            nums += [res[c]["mean_HTER"], res[c]["mean_AUC"]]
        hers = [res[c]["mean_HTER"] for c in ["P2_D", "P2_I", "P2_DI"]]
        aucs = [res[c]["mean_AUC"] for c in ["P2_D", "P2_I", "P2_DI"]]
        nums += [sum(hers) / 3, sum(aucs) / 3]
        rows.append([label, nums])
    cells = mark(rows, 8)
    body = [n + " & " + " & ".join(c) + r" \\" for (n, _), c in zip(rows, cells)]
    head = ("\\begin{table*}[t]\n\\centering\n"
            "\\caption{Comparison with published methods under Protocol 2 (missing modalities at test time). Missing D, I and D\\&I "
            "are depth, IR and both. Each setting is averaged over the four leave-one-out sub-protocols; Average is the mean of the "
            "three settings. Published rows are taken from the cited papers and were not re-run. Our rows use each target's own "
            "selection from its three other datasets. Tied HTER values are both bold.}\n"
            "\\label{tab:p2}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lcccccccc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{Missing D} & \\multicolumn{2}{c}{Missing I} & \\multicolumn{2}{c}{Missing D\\&I} & "
            "\\multicolumn{2}{c}{Average} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}\n"
            "Method & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & "
            "HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ \\\\\n\\midrule\n")
    pubbody, oursbody = body[:len(pub)], body[len(pub):]
    return head + "\n".join(pubbody) + "\n\\midrule\n" + "\n".join(oursbody) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"


def table_p2plus():
    pub = old_table("tab:p2plus")
    rows = [[n, v] for n, v in pub]
    for key, label in READ:
        per = STRICT["results"][key]["P2plus"]["per_target"]
        nums = []
        for t in TG:
            nums += [per[t]["HTER"], per[t]["AUC"]]
        nums += [STRICT["results"][key]["P2plus"]["mean_HTER"], STRICT["results"][key]["P2plus"]["mean_AUC"]]
        rows.append([label, nums])
    cells = mark(rows, 10)
    body = [n + " & " + " & ".join(c) + r" \\" for (n, _), c in zip(rows, cells)]
    head = ("\\begin{table*}[t]\n\\centering\n"
            "\\caption{Comparison with published methods under Protocol 2+ (missing modalities during training). Depth and IR are "
            "missing independently with probability 0.7 in each training sample; test splits are complete. Published rows are taken "
            "from the cited papers and were not re-run. Our rows use each target's own selection from its three other datasets. "
            "Tied HTER values are both bold.}\n"
            "\\label{tab:p2plus}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.2pt}\n"
            "\\begin{tabular}{lcccccccccc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{CPS$\\rightarrow$W} & \\multicolumn{2}{c}{CPW$\\rightarrow$S} & "
            "\\multicolumn{2}{c}{CSW$\\rightarrow$P} & \\multicolumn{2}{c}{PSW$\\rightarrow$C} & "
            "\\multicolumn{2}{c}{Average} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} "
            "\\cmidrule(lr){8-9} \\cmidrule(lr){10-11}\nMethod & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & "
            "HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & "
            "HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ \\\\\n\\midrule\n")
    pubbody, oursbody = body[:len(pub)], body[len(pub):]
    return head + "\n".join(pubbody) + "\n\\midrule\n" + "\n".join(oursbody) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"


def table_p2sub():
    lines = []
    setting = [("P2_D", "Depth"), ("P2_I", "IR"), ("P2_DI", r"Depth \& IR")]
    for ci, (c, cname) in enumerate(setting):
        if ci:
            lines.append(r"\midrule")
        for ri, (key, label) in enumerate(READ):
            per = STRICT["results"][key][c]["per_target"]
            vals = [per[t]["HTER"] for t in TG]
            avg = sum(vals) / 4
            head = cname if ri == 0 else ""
            cells = [f"{v:.2f}" for v in vals] + [f"{avg:.2f}"]
            lines.append(head + " & " + label + " & " + " & ".join(cells) + r" \\")
    return ("\\begin{table}[t]\n\\centering\n"
            "\\caption{Protocol 2 HTER (\\%) per sub-protocol for our readouts. Each block gives one missing setting. Average is the "
            "mean over the four sub-protocols and matches Table~\\ref{tab:p2}. Published methods are not listed here, because "
            "Table~\\ref{tab:p2} reports their averages over the sub-protocols only.}\n"
            "\\label{tab:p2sub}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{llccccc}\n\\toprule\n"
            "Missing & Readout & CPS$\\rightarrow$W & CPW$\\rightarrow$S & CSW$\\rightarrow$P & PSW$\\rightarrow$C & Average \\\\\n"
            "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_p3():
    pub = old_table("tab:p3")
    rows = [[n, v] for n, v in pub]
    for key, label in READ:
        r = P3["CW_to_PS"]["readouts"][key]
        s = P3["PS_to_CW"]["readouts"][key]
        nums = [r["HTER"], r["AUC"], s["HTER"], s["AUC"], (r["HTER"] + s["HTER"]) / 2, (r["AUC"] + s["AUC"]) / 2]
        rows.append([label, nums])
    cells = mark(rows, 6)
    body = [n + " & " + " & ".join(c) + r" \\" for (n, _), c in zip(rows, cells)]
    head = ("\\begin{table}[t]\n\\centering\n"
            "\\caption{Comparison with published methods under Protocol 3 (limited source domains). CW$\\rightarrow$PS trains on C and W "
            "and tests on P and S pooled; PS$\\rightarrow$CW is the reverse. Average is the mean of the two directions. Published rows "
            "are taken from the cited papers and were not re-run. Our rows select blocks only from the two training sources of each "
            "direction, and are trained on both sources. Tied HTER values are both bold.}\n"
            "\\label{tab:p3}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\columnwidth}{!}{%\n"
            "\\begin{tabular}{lcccccc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{CW$\\rightarrow$PS} & \\multicolumn{2}{c}{PS$\\rightarrow$CW} & \\multicolumn{2}{c}{Average} \\\\\n"
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\n"
            "Method & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ & "
            "HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ \\\\\n\\midrule\n")
    pubbody, oursbody = body[:len(pub)], body[len(pub):]
    return head + "\n".join(pubbody) + "\n\\midrule\n" + "\n".join(oursbody) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"


def table_matched():
    """matched-capacity comparison: heads, trainable parameters, blocks, mean HTER and AUC (Protocol 1)"""
    rows = [("Per-target search, one head", "1", "2,305", "C (9,2,1); P (10,7,3); S (8,2,1); W (8,1,1)", "search"),
            ("Per-target uniform, one head", "1", "2,305", "C 9; P 8; S 9; W 8", "uniform"),
            ("Fixed (12), one head", "1", "2,305", "12 for all", "fixed12"),
            ("Fixed (3,6,9,12), four heads", "4", "9,220", "3, 6, 9, 12 (each head)", "fixed4")]
    body = []
    for name, h, p, blk, key in rows:
        r = STRICT["results"][key]["P1"]
        body.append(f"{name} & {h} & {p} & {blk} & {r['mean_HTER']:.2f} & {r['mean_AUC']:.2f} \\\\")
    return ("\\begin{table}[t]\n\\centering\n"
            "\\caption{Matched-capacity comparison under Protocol 1. Each held-out target has its own selection (per-target rows). "
            "Blocks are read for each modality; the one-head rows read one block per modality. Mean over the four targets.}\n"
            "\\label{tab:abl1}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{lcccll}\n\\toprule\n"
            "Readout & Heads & Trainable params & Blocks (RGB, depth, IR) & HTER (\\%)$\\downarrow$ & AUC (\\%)$\\uparrow$ \\\\\n"
            "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_boot():
    rows = []
    names = {"search-uniform": "Per-target search $-$ per-target uniform",
             "search-fixed12": "Per-target search $-$ fixed (12), one head",
             "search-fixed4": "Per-target search $-$ fixed (3,6,9,12), four heads"}
    protos = [("P1", "Protocol 1"), ("P2_D", "Protocol 2, D missing"), ("P2_I", "Protocol 2, I missing"),
              ("P2_DI", "Protocol 2, D\\&I missing"), ("P2plus", "Protocol 2+")]
    for pk, pname in protos:
        for ck, cname in names.items():
            x = BOOT["P1_P2_P2plus"][pk][ck]
            rows.append(f"{pname} & {cname} & {x['mean_diff']:+.2f} & [{x['two_level_ci95'][0]:+.2f}, {x['two_level_ci95'][1]:+.2f}] & "
                        f"{x['two_level_p']:.3f} & {x['two_level_holm_p']:.3f} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    return ("\\begin{table}[t]\n\\centering\n"
            "\\caption{Paired two-level bootstrap of the per-target search against the three baselines (HTER difference in points, "
            "negative favours the search; $B=1000$; mean over the four targets). Holm correction over the three contrasts within "
            "each protocol.}\n\\label{tab:boot}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\begin{tabular}{llcccc}\n\\toprule\n"
            "Protocol & Contrast & Difference & 95\\% CI & $p$ & Holm $p$ \\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_complexity():
    names = {"search": "Per-target search (one head)", "uniform": "Per-target uniform (one head)",
             "fixed12": "Fixed (12), one head", "fixed4": "Fixed (3,6,9,12), four heads"}
    lines = []
    for key in ["search", "uniform", "fixed12", "fixed4"]:
        ks = [k for k in CPLX if k.startswith(key + " ")] if key in ("search", "uniform") else [k for k in CPLX if k.startswith(key + " ")]
        gf = [CPLX[k]["GFLOPs"] for k in ks]
        fps = [CPLX[k]["triplets_per_s"] for k in ks]
        heads = CPLX[ks[0]]["heads"]
        params = CPLX[ks[0]]["params"]
        gtxt = f"{min(gf):.2f}" if len(gf) == 1 else f"{min(gf):.2f}--{max(gf):.2f}"
        ftxt = f"{min(fps):.1f}" if len(fps) == 1 else f"{min(fps):.1f}--{max(fps):.1f}"
        lines.append(f"{names[key]} & {heads} & {params:,} & {gtxt} & {ftxt} \\\\")
    return ("\\begin{table}[t]\n\\centering\n"
            "\\caption{Computational complexity of the readouts for one RGB-D-IR triplet at test time. Per-target readouts report the "
            "range over the four targets. FLOPs count two operations per multiply-add. Speed is fp32, batch 1, on one NVIDIA RTX 4060 Ti, "
            "after warm-up.}\n\\label{tab:complexity}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{lcccc}\n\\toprule\n"
            "Readout & Heads & Trainable params & GFLOPs & Triplets/s \\\\\n\\midrule\n" + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main():
    out = {
        "tab_matched": table_matched(),
        "tab_main": table_main(),
        "tab_p2": table_p2(),
        "tab_p2sub": table_p2sub(),
        "tab_p2plus": table_p2plus(),
        "tab_boot": table_boot(),
        "tab_p3": table_p3(),
        "tab_complexity": table_complexity(),
    }
    # backbone table is unchanged (fixed four-block readout, no selection): copy it from the previous draft
    i = OLD.index("\\label{tab:backbone}")
    start = OLD.rindex("\\begin{table*}", 0, i)
    end = OLD.index("\\end{table*}", i) + len("\\end{table*}\n")
    out["tab_backbone"] = OLD[start:end]
    text = "% Generated by tools/build_tables_strict.py\n" + "\n".join(out.values())
    open(os.path.join(PAPER, "tables_strict.tex"), "w", encoding="utf-8").write(text)
    print("wrote", os.path.join(PAPER, "tables_strict.tex"))


if __name__ == "__main__":
    main()
