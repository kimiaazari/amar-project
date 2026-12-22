import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# Project: Statistics Course Project - Phase 3 (Track C: NACC Multimodal UDS+MRI)
# Topic: Semantic Fluency (ANIMALS) & Left Fusiform Cortical Thickness
# ==============================================================================
SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==============================================================================
# 1. Data Loading, Merging & Independence Check (Requirement C1)
# ==============================================================================
uds = pd.read_csv("udslong_imputed.csv")
mri = pd.read_csv("mriscanclean.csv")

assert uds["NACCID"].nunique() == len(uds), "Duplicate NACCID in UDS!"
assert mri["NACCID"].nunique() == len(mri), "Duplicate NACCID in MRI!"

df_raw = pd.merge(uds, mri.drop(columns=["NACCUDSD"]), on="NACCID", how="inner")

# Audit invalid NACC special codes in ANIMALS (valid range: 0-77; 95-98 are missing/special codes)
invalid_animals = df_raw[(df_raw["ANIMALS"] < 0) | (df_raw["ANIMALS"] > 77)]
df = df_raw[(df_raw["ANIMALS"] >= 0) & (df_raw["ANIMALS"] <= 77)].copy().reset_index(drop=True)
n_total = len(df)
n_imputed_animals = (df["ANIMALS"] % 1 != 0).sum()

print(f"Merged unique participants: {len(df_raw)}")
print(f"Excluded invalid ANIMALS (>77 or <0): {len(invalid_animals)}")
print(f"Final analytical sample: n = {n_total} (non-integer imputed ANIMALS: {n_imputed_animals})")
print("Group counts (NACCUDSD):\n", df["NACCUDSD"].value_counts().sort_index())

# ==============================================================================
# 2. Point Estimates & 95% t-CIs (Tasks 1, 3 & Requirement C2)
# ==============================================================================
ci_rows = []
for col, label in [
    ("ANIMALS", "Semantic Fluency: Animals (UDS, count/60s)"),
    ("LH_FUSIFORM_AVGTH", "Left Fusiform Thickness (MRI, mm)"),
    ("CDRSUM", "CDR Sum of Boxes (UDS, skewed)"),
]:
    x = df[col].values
    n = len(x)
    mean, sd = np.mean(x), np.std(x, ddof=1)
    se = sd / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    ci_low, ci_high = mean - t_crit * se, mean + t_crit * se
    cv = (sd / mean) * 100
    skew = stats.skew(x)
    ci_rows.append({
        "Variable": col, "Label": label, "Mean": round(mean, 4), "SD": round(sd, 4),
        "SE": round(se, 4), "CI_95_Low": round(ci_low, 4), "CI_95_High": round(ci_high, 4),
        "CV_pct": round(cv, 2), "Skewness": round(skew, 3)
    })

ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv("results/phase3_point_estimates_ci.csv", index=False)
print("\n--- Point Estimates & 95% CIs ---")
print(ci_df.to_string(index=False))

# ==============================================================================
# 3. Sampling Distribution & Standard Error Simulation (Task 2)
# ==============================================================================
mri_vals = df["LH_FUSIFORM_AVGTH"].values
sim_means = np.array([np.mean(np.random.choice(mri_vals, size=100, replace=True)) for _ in range(5000)])
print(f"\nSampling Dist (n=100, B=5000): Mean={np.mean(sim_means):.4f}, "
      f"Empirical SE={np.std(sim_means, ddof=1):.4f} vs Theoretical SE={np.std(mri_vals, ddof=1)/10:.4f}")

# ==============================================================================
# 4. Hypothesis Test 1: Welch's t-test (Normal vs Dementia MRI) (Tasks 4-6, 9, C3)
# ==============================================================================
g_norm = df.loc[df["NACCUDSD"] == 1.0, "LH_FUSIFORM_AVGTH"].values
g_mci  = df.loc[df["NACCUDSD"] == 3.0, "LH_FUSIFORM_AVGTH"].values
g_dem  = df.loc[df["NACCUDSD"] == 4.0, "LH_FUSIFORM_AVGTH"].values
g_imp2 = df.loc[df["NACCUDSD"] == 2.0, "LH_FUSIFORM_AVGTH"].values

lev2_f, lev2_p = stats.levene(g_norm, g_dem)
diff = np.mean(g_norm) - np.mean(g_dem)
se_diff = np.sqrt(np.var(g_norm, ddof=1)/len(g_norm) + np.var(g_dem, ddof=1)/len(g_dem))
df_w = (np.var(g_norm, ddof=1)/len(g_norm) + np.var(g_dem, ddof=1)/len(g_dem))**2 / (
    (np.var(g_norm, ddof=1)/len(g_norm))**2/(len(g_norm)-1) + (np.var(g_dem, ddof=1)/len(g_dem))**2/(len(g_dem)-1)
)
t_stat, p_val = stats.ttest_ind(g_norm, g_dem, equal_var=False)
t_crit_w = stats.t.ppf(0.975, df=df_w)
ci_diff = (diff - t_crit_w * se_diff, diff + t_crit_w * se_diff)
s_pool = np.sqrt(((len(g_norm)-1)*np.var(g_norm, ddof=1) + (len(g_dem)-1)*np.var(g_dem, ddof=1)) / (len(g_norm)+len(g_dem)-2))
cohens_d = diff / s_pool

print(f"\nTest 1 (Normal vs Dementia Fusiform): Levene F={lev2_f:.2f} (p={lev2_p:.4f}) | "
      f"Diff={diff:.4f} mm, 95% CI=[{ci_diff[0]:.4f}, {ci_diff[1]:.4f}], t={t_stat:.4f}, df={df_w:.2f}, p={p_val:.4e}, d={cohens_d:.4f}")

# ==============================================================================
# 5. Hypothesis Test 2: Two-Proportion z-test (Tasks 5-6, 9 & C3)
# ==============================================================================
med_fus = df["LH_FUSIFORM_AVGTH"].median()
df["IMPAIRED"] = df["NACCUDSD"].isin([3.0, 4.0]).astype(int)
low_g = df.loc[df["LH_FUSIFORM_AVGTH"] < med_fus, "IMPAIRED"]
high_g = df.loc[df["LH_FUSIFORM_AVGTH"] >= med_fus, "IMPAIRED"]

p_low, p_high = low_g.mean(), high_g.mean()
p_pool = (low_g.sum() + high_g.sum()) / (len(low_g) + len(high_g))
z_stat = (p_low - p_high) / np.sqrt(p_pool*(1-p_pool)*(1/len(low_g) + 1/len(high_g)))
p_prop = 2 * (1 - stats.norm.cdf(abs(z_stat)))
se_unp = np.sqrt(p_low*(1-p_low)/len(low_g) + p_high*(1-p_high)/len(high_g))
ci_prop = (p_low - p_high - 1.96*se_unp, p_low - p_high + 1.96*se_unp)
rr = p_low / p_high

print(f"Test 2 (Impairment Rate Low vs High Fusiform, med={med_fus:.4f} mm): "
      f"{p_low*100:.2f}% vs {p_high*100:.2f}%, Diff={(p_low-p_high)*100:.2f}%, "
      f"95% CI=[{ci_prop[0]*100:.2f}%, {ci_prop[1]*100:.2f}%], z={z_stat:.4f}, p={p_prop:.4e}, RR={rr:.3f}")

# ==============================================================================
# 6. One-Way ANOVA, Welch ANOVA, Kruskal-Wallis & Tukey HSD (Task 8 & C4)
# ==============================================================================
df_anova = df[df["NACCUDSD"].isin([1.0, 3.0, 4.0])].copy()
lev_f, lev_p = stats.levene(g_norm, g_mci, g_dem)
f_stat, f_p = stats.f_oneway(g_norm, g_mci, g_dem)
kw_h, kw_p = stats.kruskal(g_norm, g_mci, g_dem)

# Welch's One-Way ANOVA
groups = [g_norm, g_mci, g_dem]
k = len(groups)
ns = np.array([len(g) for g in groups])
means = np.array([np.mean(g) for g in groups])
vars_ = np.array([np.var(g, ddof=1) for g in groups])
w = ns / vars_
W = np.sum(w)
x_bar_w = np.sum(w * means) / W
tmp = np.sum((1 - w / W)**2 / (ns - 1))
F_welch = (np.sum(w * (means - x_bar_w)**2) / (k - 1)) / (1 + (2*(k-2)/(k**2 - 1)) * tmp)
df2_welch = (k**2 - 1) / (3 * tmp)
p_welch_anova = 1 - stats.f.cdf(F_welch, k - 1, df2_welch)

grand_m = df_anova["LH_FUSIFORM_AVGTH"].mean()
eta_sq = sum(len(g)*(np.mean(g)-grand_m)**2 for g in groups) / np.sum((df_anova["LH_FUSIFORM_AVGTH"]-grand_m)**2)

tukey = stats.tukey_hsd(g_norm, g_mci, g_dem)
ci_tukey = tukey.confidence_interval(confidence_level=0.95)
print(f"\nExcluded Group 2 (Impaired-not-MCI): n={len(g_imp2)}, mean={np.mean(g_imp2):.4f}, SD={np.std(g_imp2, ddof=1):.4f}")
print(f"ANOVA: F={f_stat:.4f}, p={f_p:.4e}, eta^2={eta_sq:.4f} | Welch F={F_welch:.4f} (df2={df2_welch:.1f}, p={p_welch_anova:.4e}) | Levene p={lev_p:.4e} | KW p={kw_p:.4e}")
for n1, n2, i, j in [("Normal", "MCI", 0, 1), ("Normal", "Dementia", 0, 2), ("MCI", "Dementia", 1, 2)]:
    print(f"  Tukey HSD {n1} - {n2}: diff={tukey.statistic[i,j]:.4f}, 95% CI=[{ci_tukey.low[i,j]:.4f}, {ci_tukey.high[i,j]:.4f}], p={tukey.pvalue[i,j]:.4e}")

# ==============================================================================
# 7. Participant-Level Bootstrap 95% CIs (Task 7 & Requirement C5, B=5000)
# ==============================================================================
B = 5000
cdr_vals = df["CDRSUM"].values
anim_vals = df["ANIMALS"].values
high_mask = (df["LH_FUSIFORM_AVGTH"] >= med_fus).values

boot_cdr = np.empty(B)
boot_anim_diff = np.empty(B)
for b in range(B):
    idx = np.random.randint(0, n_total, size=n_total)
    boot_cdr[b] = np.mean(cdr_vals[idx])
    boot_anim_diff[b] = np.mean(anim_vals[idx][high_mask[idx]]) - np.mean(anim_vals[idx][~high_mask[idx]])

ci_boot_cdr = np.percentile(boot_cdr, [2.5, 97.5])
ci_boot_anim = np.percentile(boot_anim_diff, [2.5, 97.5])
obs_anim_diff = np.mean(anim_vals[high_mask]) - np.mean(anim_vals[~high_mask])

# Analytical Welch CI for ANIMALS difference
a_h, a_l = anim_vals[high_mask], anim_vals[~high_mask]
se_a = np.sqrt(np.var(a_h, ddof=1)/len(a_h) + np.var(a_l, ddof=1)/len(a_l))
df_a = (np.var(a_h, ddof=1)/len(a_h) + np.var(a_l, ddof=1)/len(a_l))**2 / (
    (np.var(a_h, ddof=1)/len(a_h))**2/(len(a_h)-1) + (np.var(a_l, ddof=1)/len(a_l))**2/(len(a_l)-1)
)
ci_welch_anim = (obs_anim_diff - stats.t.ppf(0.975, df_a)*se_a, obs_anim_diff + stats.t.ppf(0.975, df_a)*se_a)

print(f"\nBootstrap CDRSUM 95% CI: [{ci_boot_cdr[0]:.4f}, {ci_boot_cdr[1]:.4f}] (SE={np.std(boot_cdr, ddof=1):.4f})")
print(f"ANIMALS Diff (High - Low Fusiform): Obs={obs_anim_diff:.4f} | Welch 95% CI=[{ci_welch_anim[0]:.4f}, {ci_welch_anim[1]:.4f}] | "
      f"Boot 95% CI=[{ci_boot_anim[0]:.4f}, {ci_boot_anim[1]:.4f}] (SE={np.std(boot_anim_diff, ddof=1):.4f})")

# Save summary table of hypothesis tests
tests_summary = pd.DataFrame([
    {"Test": "Welch t-test (Normal vs Dementia Fusiform)", "Estimate": round(diff, 4), "CI_95": f"[{ci_diff[0]:.4f}, {ci_diff[1]:.4f}]", "Statistic": f"t={t_stat:.3f}", "p_value": f"{p_val:.3e}", "Effect_Size": f"d={cohens_d:.3f}"},
    {"Test": "Two-Proportion z-test (Impairment Low vs High Fusiform)", "Estimate": f"{(p_low-p_high)*100:.2f}%", "CI_95": f"[{ci_prop[0]*100:.2f}%, {ci_prop[1]*100:.2f}%]", "Statistic": f"z={z_stat:.3f}", "p_value": f"{p_prop:.3e}", "Effect_Size": f"RR={rr:.2f}"},
    {"Test": "One-Way ANOVA (Normal, MCI, Dementia Fusiform)", "Estimate": "3 groups", "CI_95": "See Tukey HSD", "Statistic": f"F={f_stat:.3f} (Welch F={F_welch:.3f})", "p_value": f"{f_p:.3e}", "Effect_Size": f"eta^2={eta_sq:.3f}"}
])
tests_summary.to_csv("results/phase3_hypothesis_tests.csv", index=False)

# ==============================================================================
# 8. Generate & Save Figures
# ==============================================================================
# Figure 1: Sampling Distribution + Participant-Level Bootstrap
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
sns.histplot(sim_means, bins=35, kde=True, color="#4c72b0", ax=axes[0])
axes[0].axvline(np.mean(mri_vals), color="#c44e52", linestyle="--", linewidth=2, label=f"Sample Mean = {np.mean(mri_vals):.3f} mm")
axes[0].set_title("A) Sampling Distribution of Mean Fusiform Thickness\n(n = 100, B = 5,000 resamples)", fontweight="bold")
axes[0].set_xlabel("Sample Mean of LH_FUSIFORM_AVGTH (mm)")
axes[0].set_ylabel("Frequency")
axes[0].legend()

sns.histplot(boot_anim_diff, bins=35, kde=True, color="#55a868", ax=axes[1])
axes[1].axvline(obs_anim_diff, color="#c44e52", linewidth=2, label=f"Observed Diff = {obs_anim_diff:.2f} words")
axes[1].axvline(ci_boot_anim[0], color="#222222", linestyle="--", linewidth=1.5, label=f"95% Boot CI: [{ci_boot_anim[0]:.2f}, {ci_boot_anim[1]:.2f}]")
axes[1].axvline(ci_boot_anim[1], color="#222222", linestyle="--", linewidth=1.5)
axes[1].set_title("B) Participant-Level Bootstrap: ANIMALS Diff (High vs. Low MRI)\n(B = 5,000 joint UDS+MRI resamples)", fontweight="bold")
axes[1].set_xlabel("Difference in Mean ANIMALS Score (High - Low Fusiform)")
axes[1].set_ylabel("Frequency")
axes[1].legend()
plt.tight_layout()
plt.savefig("figures/fig1_sampling_bootstrap.png", dpi=200)
plt.close()

# Figure 2: ANOVA Boxplot
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=200)
order_vals = [1.0, 3.0, 4.0]
labels_x = [f"Normal\n(n = {len(g_norm)})", f"MCI\n(n = {len(g_mci)})", f"Dementia\n(n = {len(g_dem)})"]
sns.boxplot(data=df_anova, x="NACCUDSD", y="LH_FUSIFORM_AVGTH", order=order_vals, palette=["#4c72b0", "#dd8452", "#c44e52"], width=0.5, showfliers=False, ax=ax)
sns.stripplot(data=df_anova, x="NACCUDSD", y="LH_FUSIFORM_AVGTH", order=order_vals, color="#333333", alpha=0.18, size=3, jitter=0.22, ax=ax)
means_g = [np.mean(g_norm), np.mean(g_mci), np.mean(g_dem)]
ax.scatter([0, 1, 2], means_g, color="yellow", edgecolor="black", s=95, zorder=5, label="Group Mean")
for i, m in enumerate(means_g):
    ax.text(i + 0.08, m + 0.02, f"{m:.3f} mm", fontweight="bold", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5))
ax.set_xticklabels(labels_x)
ax.set_xlabel("UDS Cognitive Diagnosis Group (NACCUDSD)", fontweight="bold")
ax.set_ylabel("Left Fusiform Cortical Thickness (mm)", fontweight="bold")
ax.set_title(f"Left Fusiform Thickness Across Cognitive Groups\nANOVA F = {f_stat:.2f} (Welch F = {F_welch:.2f}), p < 0.001, eta^2 = {eta_sq:.3f}", fontweight="bold")
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig("figures/fig2_anova_fusiform.png", dpi=200)
plt.close()

# Figure 3: Two-Proportion Bar Chart
fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)
props = [p_low * 100, p_high * 100]
errs = [1.96 * np.sqrt(p_low*(1-p_low)/len(low_g)) * 100, 1.96 * np.sqrt(p_high*(1-p_high)/len(high_g)) * 100]
ax.bar([0, 1], props, yerr=errs, capsize=6, width=0.5, color=["#c44e52", "#4c72b0"], edgecolor="black", linewidth=1.2)
for idx, (val, err) in enumerate(zip(props, errs)):
    ax.text(idx, val + err + 1.5, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=11)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"Low Fusiform\n(< {med_fus:.3f} mm, n = {len(low_g)})", f"High Fusiform\n(>= {med_fus:.3f} mm, n = {len(high_g)})"])
ax.set_ylim(0, 58)
ax.set_ylabel("Cognitive Impairment Prevalence (MCI or Dementia, %)", fontweight="bold")
ax.set_title(f"Cognitive Impairment Rate by Left Fusiform Thickness\nTwo-Proportion z = {z_stat:.2f}, p < 0.001, Diff = +{(p_low-p_high)*100:.1f}% (RR = {rr:.2f})", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/fig3_proportion_impairment.png", dpi=200)
plt.close()

print("\nAll figures and CSV tables for Option 2 saved successfully.")
# ==============================================================================
# Supplemental Verification Checks (for Phase 3 Scientific Audit & Defense)
# ==============================================================================
print("\n--- Supplemental Methodological & Confounding Checks ---")

# 1. Selection bias check for excluded n=11 (ANIMALS > 77)
excl = df_raw[df_raw["ANIMALS"] > 77]
print(f"Excluded (n={len(excl)}) Dementia rate: {(excl['NACCUDSD']==4).mean()*100:.1f}% vs Included: {(df['NACCUDSD']==4).mean()*100:.1f}%")

# 2. CDRSUM zero-inflation & Education median
df_ed = df[df["EDUC"] <= 30]
print(f"CDRSUM == 0: {(df['CDRSUM']==0).sum()}/{len(df)} ({(df['CDRSUM']==0).mean()*100:.1f}%), median={df['CDRSUM'].median():.1f}")
print(f"EDUC median={df_ed['EDUC'].median():.1f} yrs (mean={df_ed['EDUC'].mean():.2f})")

# 3. Welch-consistent Cohen's d_av (Normal vs Dementia on LH_FUSIFORM_AVGTH)
s_av = np.sqrt((np.var(g_norm, ddof=1) + np.var(g_dem, ddof=1)) / 2)
d_av = (np.mean(g_norm) - np.mean(g_dem)) / s_av
print(f"Welch-consistent Cohen's d_av (Normal vs Dementia): {d_av:.3f}")

# 4. Sensitivity check for Test 2 excluding Group 2 (Impaired-not-MCI, n=7)
df_no2 = df[df["NACCUDSD"] != 2.0].copy()
med_no2 = df_no2["LH_FUSIFORM_AVGTH"].median()
lo_no2 = df_no2.loc[df_no2["LH_FUSIFORM_AVGTH"] < med_no2, "NACCUDSD"].isin([3.0, 4.0])
hi_no2 = df_no2.loc[df_no2["LH_FUSIFORM_AVGTH"] >= med_no2, "NACCUDSD"].isin([3.0, 4.0])
print(f"Test 2 excluding Group 2 (n={len(df_no2)}): Diff={(lo_no2.mean()-hi_no2.mean())*100:.2f}%, RR={lo_no2.mean()/hi_no2.mean():.2f}")

# 5. Post-hoc Welch pairwise t-tests with Bonferroni adjustment (alpha/3)
print("Post-hoc Welch pairwise t-tests (Bonferroni adjusted):")
for n1, n2, a, b in [("Normal", "MCI", g_norm, g_mci), ("Normal", "Dementia", g_norm, g_dem), ("MCI", "Dementia", g_mci, g_dem)]:
    d_ij = np.mean(a) - np.mean(b)
    se_ij = np.sqrt(np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))
    df_ij = (np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))**2 / (
        (np.var(a, ddof=1)/len(a))**2/(len(a)-1) + (np.var(b, ddof=1)/len(b))**2/(len(b)-1)
    )
    t_ij, p_ij = stats.ttest_ind(a, b, equal_var=False)
    p_bonf = min(p_ij * 3, 1.0)
    t_bonf = stats.t.ppf(1 - 0.05/(2*3), df=df_ij)
    print(f"  {n1} - {n2}: diff={d_ij:.4f}, t={t_ij:.2f} (df={df_ij:.1f}), Bonf 95% CI=[{d_ij-t_bonf*se_ij:.4f}, {d_ij+t_bonf*se_ij:.4f}], p_adj={p_bonf:.2e}")

# 6. Multimodal ANIMALS Welch t-test & Cohen's d (High vs Low Fusiform MRI)
an_h = df.loc[df["LH_FUSIFORM_AVGTH"] >= med_fus, "ANIMALS"].values
an_l = df.loc[df["LH_FUSIFORM_AVGTH"] < med_fus, "ANIMALS"].values
t_an, p_an = stats.ttest_ind(an_h, an_l, equal_var=False)
s_pool_an = np.sqrt(((len(an_h)-1)*np.var(an_h, ddof=1) + (len(an_l)-1)*np.var(an_l, ddof=1)) / (len(an_h)+len(an_l)-2))
print(f"ANIMALS (High vs Low MRI): {np.mean(an_h):.2f} vs {np.mean(an_l):.2f}, Welch t={t_an:.2f}, p={p_an:.2e}, d={(np.mean(an_h)-np.mean(an_l))/s_pool_an:.3f}")

# 7. Age confounding check
r_af, p_af = stats.pearsonr(df["NACCAGE"], df["LH_FUSIFORM_AVGTH"])
r_aa, p_aa = stats.pearsonr(df["NACCAGE"], df["ANIMALS"])
age_means = df.groupby("NACCUDSD")["NACCAGE"].mean()
print(f"Age corr: Fusiform r={r_af:.3f} (p={p_af:.2e}), ANIMALS r={r_aa:.3f} (p={p_aa:.2e})")
print(f"Mean Age: Normal={age_means[1.0]:.1f}, MCI={age_means[3.0]:.1f}, Dementia={age_means[4.0]:.1f}")