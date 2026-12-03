#!/usr/bin/env python
"""
Create example data for testing interaction designs.

Starting from the downstream example data in the trip-wired-test-data repo,
this copies the existing samples and adds a simulated group (default "KOsim")
in the *same pools* as an existing group (default "WT"). Since simulated
samples are derived from existing samples in the same pool, they share
barcodes and integration sites, which is what's needed to fit an interaction
between group and treatment.

For each source sample (e.g., WT_treated_15_1), a simulated sample
(KOsim_treated_15_1) is made by:

- copying barcode, mapping, and frequency columns unchanged
- drawing new norm counts from NB(mean=norm, size=--size)
- drawing new expr counts from NB(mean=exp_1 * 2^lfc, size=--size), where
    lfc depends on the barcode's randomly assigned category:

    null         lfc = 0
    group        lfc = +/- --effect in both conditions (group main effect)
    interaction  lfc = +/- --effect only in the treatment condition
                 (group x treatment interaction)

Since the simulated group is a noisy copy of the source group, the true
group:cond interaction coefficient is the injected interaction lfc, and the
true group main effect (in the control condition) is the injected group lfc.

Outputs, in --outdir:

    workflow/configs/config.yaml
    workflow/configs/interaction_sampletable.tsv
    workflow/qc_summary.tsv
    workflow/output/<experiment>/final_output/*_final_data_table.tsv
    workflow/truth.tsv     (barcode, category, group_lfc, interaction_lfc)

Run the main report on it with:

    cd workflow/downstream
    TRIP_CONFIG=<outdir>/workflow/configs/config.yaml Rscript -e 'rmarkdown::render("report.Rmd")'

and then a copy of custom_design.Rmd configured for the interaction (see the
commented example in that file).
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd
import yaml


def parse_args():
    default_src = os.path.join(
        os.environ.get(
            "TRIP_WIRE_TEST_DATA",
            os.environ.get("TRIP_WIRED_TEST_DATA", "/tmp/trip-wired-test-data"),
        ),
        "downstream",
        "workflow",
    )
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--src",
        default=default_src,
        help="Existing downstream example workflow dir (default: %(default)s)",
    )
    ap.add_argument(
        "--outdir",
        required=True,
        help="Output dir; a 'workflow' subdirectory will be created here",
    )
    ap.add_argument("--source-group", default="WT", help="Group to simulate from")
    ap.add_argument(
        "--new-group",
        default="KOsim",
        help="Name of simulated group (must not contain underscores)",
    )
    ap.add_argument(
        "--treatment",
        default=None,
        help="Treatment level of cond (default: from source config contrast)",
    )
    ap.add_argument(
        "--frac-group",
        type=float,
        default=0.1,
        help="Fraction of barcodes with a group main effect",
    )
    ap.add_argument(
        "--frac-interaction",
        type=float,
        default=0.1,
        help="Fraction of barcodes with a group x treatment interaction",
    )
    ap.add_argument(
        "--effect", type=float, default=1.5, help="Absolute log2 fold change injected"
    )
    ap.add_argument(
        "--size",
        type=float,
        default=20,
        help="Negative binomial size (dispersion = 1/size) for simulated counts",
    )
    ap.add_argument(
        "--only-source-experiments",
        action="store_true",
        help="Only keep experiments containing the source group, rather than all "
        "existing samples",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="Overwrite --outdir/workflow")
    return ap.parse_args()


def nb(rng, mean, size):
    """Negative binomial draws parameterized by mean and size."""
    mean = np.asarray(mean, dtype=float)
    p = size / (size + mean)
    return rng.negative_binomial(size, p)


def read_final_table(fn):
    """Read a final data table as strings so that unchanged columns are written
    back exactly as they were (e.g., chromosome names, empty fields)."""
    df = pd.read_csv(fn, sep="\t", dtype=str, keep_default_na=False)
    for col in ["norm", "exp_1"]:
        df[col] = df[col].astype(int)
    return df


def final_table_path(workflow_dir, row):
    return os.path.join(
        workflow_dir,
        "output",
        str(row["experiment"]),
        "final_output",
        f"{row['group']}_{row['cond']}_{row['pool']}_{row['techrep']}_final_data_table.tsv",
    )


def main():
    args = parse_args()
    if "_" in args.new_group:
        raise ValueError("--new-group must not contain underscores")
    rng = np.random.default_rng(args.seed)

    with open(os.path.join(args.src, "configs", "config.yaml")) as fin:
        config = yaml.safe_load(fin)
    treatment = args.treatment or config["contrast"]["treatment"]
    cond_col = config["contrast"]["column"]

    st = pd.read_csv(
        os.path.join(args.src, config["sampletable"]), sep="\t", comment="#"
    )
    # Drop any unnamed index column (e.g., left over from pandas.to_csv)
    st = st.loc[:, ~st.columns.str.startswith("Unnamed")]

    src_rows = st[st["group"] == args.source_group]
    if src_rows.empty:
        raise ValueError(f"No samples with group == {args.source_group!r}")
    if args.new_group in set(st["group"]):
        raise ValueError(f"Group {args.new_group!r} already exists")
    if args.only_source_experiments:
        st = st[st["experiment"].isin(src_rows["experiment"])]

    out_wf = os.path.join(args.outdir, "workflow")
    if os.path.exists(out_wf):
        if not args.force:
            raise FileExistsError(f"{out_wf} exists; use --force to overwrite")
        shutil.rmtree(out_wf)
    os.makedirs(os.path.join(out_wf, "configs"))

    # Copy existing sample outputs
    for _, row in st.iterrows():
        src_fn = final_table_path(args.src, row)
        dest_fn = final_table_path(out_wf, row)
        os.makedirs(os.path.dirname(dest_fn), exist_ok=True)
        shutil.copy(src_fn, dest_fn)

    # Assign truth categories per barcode sequence across all source samples
    src_tables = {
        idx: read_final_table(final_table_path(args.src, row))
        for idx, row in src_rows.iterrows()
    }
    barcodes = sorted(set().union(*[set(df["barcode"]) for df in src_tables.values()]))
    n = len(barcodes)
    category = rng.choice(
        ["null", "group", "interaction"],
        size=n,
        p=[
            1 - args.frac_group - args.frac_interaction,
            args.frac_group,
            args.frac_interaction,
        ],
    )
    sign = rng.choice([-1, 1], size=n)
    truth = pd.DataFrame(
        {
            "barcode": barcodes,
            "category": category,
            "group_lfc": np.where(category == "group", sign * args.effect, 0.0),
            "interaction_lfc": np.where(
                category == "interaction", sign * args.effect, 0.0
            ),
        }
    )
    truth.to_csv(os.path.join(out_wf, "truth.tsv"), sep="\t", index=False)
    truth_idx = truth.set_index("barcode")

    # Simulate new samples
    new_rows = []
    for idx, row in src_rows.iterrows():
        df = src_tables[idx].copy()
        t = truth_idx.reindex(df["barcode"])
        lfc = t["group_lfc"].fillna(0).to_numpy()
        if row[cond_col] == treatment:
            lfc = lfc + t["interaction_lfc"].fillna(0).to_numpy()

        df["exp_1"] = nb(rng, df["exp_1"] * 2**lfc, args.size)

        # Use the same dispersion for norm out of convenience
        df["norm"] = nb(rng, df["norm"], args.size)

        new = row.copy()
        new["group"] = args.new_group
        new["sample_id"] = str(row["sample_id"]).replace(
            f"{row['experiment']}-", f"{row['experiment']}-{args.new_group}-", 1
        )
        if new["sample_id"] == row["sample_id"]:
            new["sample_id"] = f"{args.new_group}-{row['sample_id']}"
        df.to_csv(final_table_path(out_wf, new), sep="\t", index=False)
        new_rows.append(new)

    new_st = pd.concat([st, pd.DataFrame(new_rows)], ignore_index=True)
    st_name = "interaction_sampletable.tsv"
    new_st.to_csv(os.path.join(out_wf, "configs", st_name), sep="\t", index=False)

    # qc_summary: copy source rows under the new labels so the report's sample
    # table is fully populated
    qc = pd.read_csv(os.path.join(args.src, "qc_summary.tsv"), sep="\t")
    qc = qc[qc["experiment"].isin(new_st["experiment"])]
    new_qc = []
    for new in new_rows:
        old_label = f"{args.source_group}_{new['cond']}_{new['pool']}_{new['techrep']}"
        match = qc[(qc["label"] == old_label) & (qc["experiment"] == new["experiment"])]
        match = match.copy()
        match["label"] = f"{new['group']}_{new['cond']}_{new['pool']}_{new['techrep']}"
        match["pool"] = f"{new['group']}_{new['cond']}_{new['pool']}"
        new_qc.append(match)
    pd.concat([qc] + new_qc, ignore_index=True).to_csv(
        os.path.join(out_wf, "qc_summary.tsv"), sep="\t", index=False
    )

    config["sampletable"] = f"configs/{st_name}"
    with open(os.path.join(out_wf, "configs", "config.yaml"), "w") as fout:
        yaml.safe_dump(config, fout, sort_keys=False)

    print(f"Wrote {len(new_rows)} simulated samples to {out_wf}")
    print(truth["category"].value_counts().to_string())
    print(
        "\nNext:\n"
        "  cd workflow/downstream\n"
        f"  TRIP_CONFIG={os.path.abspath(out_wf)}/configs/config.yaml "
        "Rscript -e 'rmarkdown::render(\"report.Rmd\")'"
    )


if __name__ == "__main__":
    main()
