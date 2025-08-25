import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedShuffleSplit
import os 
from collections import Counter

# before running any model: load spikes, trim, preprocess to get to train_idx and test_idx (covariate balancing for behavior label, not distribution length) 
# for Pearson model: run linreg_weighted_input with version == "Pearson" 
# for triadic correlation: run linreg_weighted_input with version == "triadic" 
# for triadic inhibition: run triadic_inputs_fast to get excitatory and inhibitory input, then linreg_triadic_io for r^2 values 


# helper functions 
def reach_mask(T, ivals):
    m = np.zeros(T, bool)
    for a, b in ivals.T: m[int(a):int(b)] = True
    return m

def pearson(x):
    r = np.corrcoef(x); np.fill_diagonal(r, 0.0); return r

def threshold_corr(corr, thres_pct): 
    corr_abs = np.abs(corr)
    percentile_val = np.percentile(corr_abs, thres_pct)
    mask = np.logical_or(corr>percentile_val, corr<-percentile_val)
    corr[~mask] = 0
    return corr 

def gaussian_smooth(x, s):
    x = x.astype(float, copy=True)
    if s > 0:
        gaussian_filter1d(x, s, axis=1, mode="reflect", output=x)
    return x

def get_intervals_from_timepoints(tp: np.ndarray) -> np.ndarray:
    """
    Convert a sorted list of timepoints into non‐overlapping [start, end) intervals.
    """
    if tp.size == 0:
        return np.zeros((0,2), dtype=int)

    tp_sorted = np.sort(tp)
    intervals = []
    cur_start = tp_sorted[0]
    cur_prev  = tp_sorted[0]

    for t in tp_sorted[1:]:
        if t == cur_prev + 1:
            # still in the same run
            cur_prev = t
        else:
            # gap → close off interval
            intervals.append([cur_start, cur_prev + 1])
            cur_start = t
            cur_prev  = t
    # append the last run
    intervals.append([cur_start, cur_prev + 1])

    return np.array(intervals, dtype=int)
 
# new: returns intervals and event labels for each interval
def drop_inactive_inh(spks: np.ndarray, red:np.ndarray,thresh:float=0.0):
    red=red.astype(bool)
    inh_idx=np.where(red)[0]

    spike_sum=np.nansum(np.nan_to_num(spks[inh_idx]),axis=1)
    active_inh=spike_sum>thresh 
    keep_mask=np.ones_like(red,dtype=bool)
    keep_mask[inh_idx]=active_inh  
    return spks[keep_mask],red[keep_mask] 
def merge_overlapping_intervals(starts, duration, labels):
    """
    Merge overlapping calcium-event windows and return
        • intervals : 2×M int   (start,end) pairs
        • int_labels:   M int   (event label 0/1/2 for that interval)

    Rule: if two events overlap **and** have the *same* label,
    merge them; if labels differ, start a new interval so that
    every finished interval is homogeneous.
    """
    if starts.size == 0:
        return np.zeros((0, 2), int), np.zeros((0,), int)

    order   = np.argsort(starts)
    starts  = starts[order]
    labels  = labels[order]

    intervals, int_labels = [], []

    cur_s     = starts[0]
    cur_e     = cur_s + duration
    cur_label = labels[0]

    for s, lbl in zip(starts[1:], labels[1:]):
        e = s + duration

        if s <= cur_e and lbl == cur_label:
            # same label → extend
            cur_e = max(cur_e, e)
        else:
            # flush current block & start new one
            intervals.append([cur_s, cur_e])
            int_labels.append(cur_label)

            cur_s, cur_e, cur_label = s, e, lbl

    # final block
    intervals.append([cur_s, cur_e])
    int_labels.append(cur_label)

    return np.array(intervals, int), np.array(int_labels, int)

def label_balanced_time_split(
        reach_int, event_labels_int, T_trimmed,
        test_size=0.30, random_state=10,return_labels=True):
    # ------------------------------------------------------------
    # 1.  Build a boolean mask of reach time-points over the
    #     entire trimmed timeline + a parallel label array.
    # ------------------------------------------------------------
    reach_mask = np.zeros(T_trimmed, dtype=bool)
    tp_labels_full = np.full(T_trimmed, -1, dtype=int)  # -1 = non-reach

    for (s, e), lbl in zip(reach_int.T, event_labels_int):
        s_clip = max(0, int(s))
        e_clip = min(int(e), T_trimmed)
        if s_clip >= e_clip:          # interval falls completely outside
            continue
        reach_mask[s_clip:e_clip] = True
        tp_labels_full[s_clip:e_clip] = lbl

    # sanity
    if not reach_mask.any():
        raise ValueError("No reach time-points after clipping")

    # ------------------------------------------------------------
    # 2.  Extract the labels for *only* the reach columns
    #     and build local indices 0 … T_reach-1
    # ------------------------------------------------------------
    tp_labels_reach = tp_labels_full[reach_mask]
    T_reach = tp_labels_reach.size
    tp_local = np.arange(T_reach)       # these index columns of spks_reach

    # ------------------------------------------------------------
    # 3.  Stratified split
    # ------------------------------------------------------------
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(tp_local.reshape(-1, 1), tp_labels_reach)
    )
    if return_labels:
        return tp_local[train_idx], tp_local[test_idx], tp_labels_reach
    return tp_local[train_idx], tp_local[test_idx]

    #return tp_local[train_idx], tp_local[test_idx]

def linreg_weighted_input(spks, train_idx, test_idx, thresh_pct,version,pear_version,inh_idx,mouse,day):
    """
    For every excitatory neuron i:
        w_i = Pearson correlations (computed on training frames only)
        X   = w_i · spks[:, t]            # scalar per time-bin
    Returns train- and test-set R² arrays (length N).
    """
    N, _ = spks.shape
    spks=np.nan_to_num(spks,nan=0.0)
    train_r2 = np.full(N, np.nan)
    test_r2  = np.full(N, np.nan)
    scaler   = StandardScaler()

    # ----------   correlations on *training* data only   ----------
    #corr = np.corrcoef(spks[:, train_idx])      # N×N
    #np.fill_diagonal(corr, 0)
    if version=="triadic":
        all_CMI=np.load(os.path.join("results",mouse,day,"all_CMI_simultaneous_reach/all_CMI_simultaneous_reach.npy"),allow_pickle=True)
        all_CMI=all_CMI.astype(np.float64)
        print("loaded all_CMI dtype:", all_CMI.dtype)
        print("all_CMI shape:", all_CMI.shape)
        all_CMI=np.nan_to_num(all_CMI,nan=0.0)

        corr=np.mean(all_CMI, axis=0) # average conditional mutual information on all inhibitory neurons 
        corr[corr < 0] = 0
        corr=np.nan_to_num(corr,nan=0.0)
        if thresh_pct is not None:
            abs_flat = np.abs(corr).flatten()
            thr      = np.percentile(abs_flat, thresh_pct)
            corr[np.abs(corr) < thr] = 0
    elif version=="pearson":
        corr = np.corrcoef(spks[:, train_idx])      # N×N
        np.fill_diagonal(corr, 0)
        corr = np.nan_to_num(corr, nan=0.0)
        # optional sparsification -------------------------------
        if thresh_pct is not None:
            abs_flat = np.abs(corr).flatten()
            thr      = np.percentile(abs_flat, thresh_pct)
            corr[np.abs(corr) < thr] = 0

        corr[corr<0]=0
        inh_mask = np.zeros(N, dtype=bool)
        inh_mask[inh_idx] = True
    print("corr dtype:", corr.dtype, "  any NaN?", np.isnan(corr).any())

    for i in range(N):
        w = corr[i].copy()
        if not np.any(w):
            continue                          # nothing predictive

        if pear_version == "pos":
            # old behaviour: use all positive weights
            X_train = (w @ spks[:,  train_idx]).reshape(-1, 1)
            X_test  = (w @ spks[:,  test_idx]).reshape(-1, 1)

        else:  # pear_version == "neg"
            # * positive weights from EXC   (w_pos_exc ≥ 0)
            w_pos_exc = w.copy()
            w_pos_exc[w_pos_exc < 0] = 0
            w_pos_exc[inh_mask] = 0

            # * negative weights (|w|) from INH   (w_neg_inh ≥ 0)
            w_neg_inh = np.abs(w) * inh_mask

            X_exc_train = (w_pos_exc @ spks[:,  train_idx]).reshape(-1, 1)
            X_exc_test  = (w_pos_exc @ spks[:,   test_idx]).reshape(-1, 1)

            X_inh_train = (w_neg_inh @ spks[:,  train_idx]).reshape(-1, 1)
            X_inh_test  = (w_neg_inh @ spks[:,   test_idx]).reshape(-1, 1)

            # net drive: excitation minus inhibition
            X_train = X_exc_train - X_inh_train
            X_test  = X_exc_test  - X_inh_test

        # ------------- scale, fit, score -----------------------------------
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)
        y_train = spks[i, train_idx]
        y_test  = spks[i,  test_idx]

        # skip if any variance is zero
        if y_train.var() == 0 or y_test.var() == 0:
            print(f"  → skipping neuron {i} (zero target variance)")
            continue
        if X_train.var() == 0 or X_test.var() == 0:
            print(f"  → skipping neuron {i} (zero feature variance)")
            continue

        mdl = LinearRegression().fit(X_train, y_train)
        train_r2[i] = mdl.score(X_train, y_train)
        test_r2[i]  = mdl.score(X_test,  y_test)

    return train_r2, test_r2

def triadic_inputs_fast(spks_exc, spks_inh, corr_exc, corr_inh, sigma_big):
    """
    Fast sigma-gated triadic drive.

    Parameters
    ----------
    spks_exc  : (Ne, T)  excitatory spike counts / rates
    spks_inh  : (Ni, T)  inhibitory activity (0/1 or rate)
    corr_exc  : (Ne, Ne) thresholded Pearson E→E weights
    corr_inh  : (Ne, Ni) Pearson E←I weights         (no σ mask)
    sigma_big : (Ni, Ne, Ne) boolean — True ⇒ edge suppressed when that I-cell fires

    Returns
    -------
    exc_in : (Ne, T)  sigma-gated excitatory drive
    inh_in : (Ne, T)  total inhibitory drive
    """
    Ne, T  = spks_exc.shape
    Ni     = spks_inh.shape[0]
    
    if sigma_big.shape[0] != Ni:
        raise ValueError(
            f"Shape mismatch: spks_inh has {Ni} inhibitory neurons "
            f"but sigma_big has {sigma_big.shape[0]}."
        )
    # 1  Baseline: what the E-drive would be with *no* inhibition
    exc_in = corr_exc @ spks_exc        # 1 big BLAS gemm (Ne×Ne • Ne×T)

    # 2  For each inhibitory neuron z, subtract the edges it blocks
    for z in range(Ni):
        if not spks_inh[z].any():       # z never fires — skip
            continue

        # Corr matrix containing only the edges σz would suppress
        Wz = corr_exc * sigma_big[z]    # float mask, Ne×Ne

        # Contribution of those edges at *all* times (Ne×T)
        blocked = Wz @ spks_exc         # one gemm per z

        # Remove them *only* at the bins where z is active (broadcast)
        exc_in -= blocked * spks_inh[z]   # (Ne×T) -= (Ne×T)·(1×T)

    # 3  Inhibitory drive is already just one gemm
    inh_in = corr_inh @ spks_inh

    return exc_in, inh_in
def linreg_triadic_io(exc_in, inh_in, spks_exc,
                      train_idx, test_idx):
    """
    Ordinary least-squares regression with two predictors:
        • σ-gated excitatory drive  (exc_in[i])
        • total inhibitory drive    (inh_in[i])
    Returns:
        train_r2, test_r2  –  per-neuron R² scores
    """
    Ne, _ = spks_exc.shape
    train_r2 = np.full(Ne, np.nan)
    test_r2  = np.full(Ne, np.nan)

    scaler = StandardScaler()
    ols    = LinearRegression(fit_intercept=True)

    for i in range(Ne):
        # Design matrix: shape T × 2
        X = np.vstack((exc_in[i], inh_in[i])).T
        y = spks_exc[i]

        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]

        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)

        ols.fit(Xtr, ytr)
        train_r2[i] = ols.score(Xtr, ytr)
        test_r2[i]  = ols.score(Xte, yte)

    return train_r2, test_r2

def plot_hist(train, test, tag, outdir="figs"):
    os.makedirs(outdir, exist_ok=True)

    plt.figure(figsize=(4,3))
    plt.hist(train[train > 0], bins="auto", alpha=.6, label="train")
    plt.hist(test[test   > 0], bins="auto", alpha=.6, label="test")
    plt.xlabel("R²"); plt.ylabel("count")
    plt.title(tag); plt.legend(); plt.tight_layout()
    plt.savefig(f"{outdir}/{tag}_hist.png", dpi=150)
    plt.close()

def weight_histograms(triadic, pearson,outdir):
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    triadic=triadic.flatten()
    pearson=pearson.flatten()
    difference = triadic-pearson 

    axes[0].hist(triadic,bins=100,alpha=0.6)
    axes[0].set_title('triadic')

    axes[1].hist(pearson,bins=100,alpha=0.6)
    axes[1].set_title('pearson')

    axes[2].hist(difference, bins=100,alpha=0.6)
    axes[2].set_title('triadic - pearson')

    plt.tight_layout()
    plt.savefig(f"{outdir}/weight_histograms.png",dpi=150)
    plt.show()
    plt.close()

def plot_scatter(test_ref, test_cmp, tag,
                 outdir="figs",
                 require_positive=True):
    """
    Scatter of ref (x) vs cmp (y), with two colors/markers:
      • pearson-better (y <= x)
      • triadic-better (y >  x)
    """
    os.makedirs(outdir, exist_ok=True)

    # 1) Optional filter to only keep positive R²
    if require_positive:
        mask = (test_ref > 0) & (test_cmp > 0)
        x = test_ref[mask]
        y = test_cmp[mask]
    else:
        x = test_ref.copy()
        y = test_cmp.copy()

    # 2) Split into two groups
    pear_better = y <= x
    tri_better  = y >  x

    # 3) Plot
    plt.figure(figsize=(5,5))
    # Pearson-better or equal:
    plt.scatter(x[pear_better], y[pear_better],
                s=20, alpha=0.6, marker='o',
                label='pearson ≥ triadic')
    # Triadic-better:
    plt.scatter(x[tri_better],  y[tri_better],
                s=20, alpha=0.6, marker='^',
                label='triadic > pearson')

    # 4) Diagonal reference
    if x.size:
        lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    else:
        lims = [0, 1]
    plt.plot(lims, lims, 'k--', lw=1)

    # 5) Labels & legend
    # split the tag at '_vs_' to label axes
    lhs, rhs = tag.split("_vs_")
    plt.xlabel(f"{lhs} R²")
    plt.ylabel(f"{rhs} R²")
    plt.title(tag.replace("_", " → "))
    plt.legend(loc='upper left')
    plt.tight_layout()

    # 6) Save
    plt.savefig(f"{outdir}/{tag}_scatter.png", dpi=150)
    plt.close()

def plot_heatmap(test_ref, test_cmp, tag,
                 outdir="figs",
                 max_neurons=200,
                 seed=0):
    """
    %Δ R² heatmap on a random subsample, using constrained_layout to avoid
    tight_layout warnings.
    """
    os.makedirs(outdir, exist_ok=True)
    N = test_ref.size
    if N > max_neurons:
        rng  = np.random.default_rng(seed)
        cols = np.sort(rng.choice(N, size=max_neurons, replace=False))
    else:
        cols = np.arange(N)

    # compute percent‐change on the subsample
    eps     = 1e-9
    ref_sub = test_ref[cols]
    cmp_sub = test_cmp[cols]
    pct     = 100 * (cmp_sub - ref_sub) / np.where(np.abs(ref_sub) < eps,
                                                   np.nan,
                                                   np.abs(ref_sub))

    # create figure with constrained_layout
    fig, ax = plt.subplots(figsize=(6, 1.5), constrained_layout=True)

    im = ax.imshow(pct[np.newaxis, :],
                   aspect="auto",
                   cmap="coolwarm",
                   vmin=-100, vmax=100)

    ax.set_yticks([])
    ax.set_xlabel("neuron index (subsampled)")
    ax.set_title(tag.replace("_", " → "), pad=4)

    # horizontal colorbar
    cbar = fig.colorbar(im,
                        ax=ax,
                        orientation="horizontal",
                        pad=0.2,
                        shrink=0.8)
    cbar.set_label("% Δ R²")

    # no tight_layout() call needed!
    fig.savefig(f"{outdir}/{tag}_heat_subsampled.png", dpi=150)
    plt.close(fig)

def plot_pct_imp_vs_degree(ref_vec, cmp_vec, in_deg, tag, outdir, thresh=0.5):
    # 1) Compute percent improvement
    # Avoid division by zero by setting those cases to np.inf
    with np.errstate(divide='ignore', invalid='ignore'):
        impr = (cmp_vec - ref_vec) / np.abs(ref_vec)
    impr[np.isclose(ref_vec, 0)] = np.inf

    # 2) Mask of neurons improved by ≥50%
    mask = impr >= thresh
    deg_imp = in_deg[mask]
    pct_imp = impr[mask] * 100  # convert to percent

    # 3) Scatter: percent-improvement vs in-degree
    plt.figure(figsize=(4,3))
    plt.scatter(deg_imp, pct_imp, alpha=0.7, s=20)
    plt.xlabel("In-degree")
    plt.ylabel("Percent improvement (%)")
    plt.title(f"{tag}: % impr vs in-degree")
    plt.tight_layout()
    plt.savefig(f"{outdir}/{tag}_pct_imp_vs_indeg.png", dpi=150)
    plt.close()

    # 4) Histogram: in-degree distribution of those neurons
    plt.figure(figsize=(4,3))
    # choose integer bins centered on each degree
    bins = np.arange(in_deg.min(), in_deg.max()+2) - 0.5
    plt.hist(deg_imp, bins=bins,alpha=0.7)
    plt.xlabel("In-degree")
    plt.ylabel("Count of ≥50%-improved neurons")
    plt.title(f"{tag}: in-degree histogram")
    plt.tight_layout()
    plt.savefig(f"{outdir}/{tag}_indeg_hist.png", dpi=150)
    plt.close()

rng = np.random.default_rng()        # master RNG for reproducibility
seed = int(rng.integers(100000))   # new seed each round

def run_mouse(mouse,day):
        # 1) find all mouse folders under results/
    results_root = Path("results")
    data_dir = Path("data") / mouse / day
    mouse_dir = Path("results") / mouse / day 

    # — load your spike & label files —
    spk_path   = data_dir / "cascade_spks.npy"
    trim_edges = 32
    red_path   = data_dir / "red_labels.npy"
    labels_all = np.load(data_dir / "event_labels.npy")
    starts_all = np.load(data_dir / "calcium_event_times.npy") - trim_edges

    spks_all   = np.load(spk_path)[:, trim_edges:-trim_edges]
    spks_all   = np.nan_to_num(spks_all, nan=0.0)
    red_labels = np.load(red_path).astype(bool)
    spks_all, red_labels = drop_inactive_inh(spks_all,red_labels)
    exc_idx    = np.where(~red_labels)[0]
    inh_idx    = np.where(red_labels)[0]
    spks_inh   = spks_all[inh_idx]
    spks_exc   = spks_all[exc_idx]
    spks       = spks_all
    N, T       = spks_all.shape
    Ni         = spks_inh.shape[0]
    duration   = 17
    thresh_pct = 85 

    # … all your preprocessing, reach_int, train_idx/test_idx, corr_exc, corr_inh …
    mask012    = np.isin(labels_all, [0,1,2])
    starts     = starts_all[mask012]-trim_edges
    lab_start  = labels_all[mask012]
    intervals,event_labels_int = merge_overlapping_intervals(starts,duration,lab_start)

    reach_int = intervals.T 
    reach_bool = reach_mask(T,reach_int)
    spks_exc_reach=spks_exc[:,reach_bool]
    spks_reach=spks[:,reach_bool]

    train_idx, test_idx, _ = label_balanced_time_split(reach_int, event_labels_int, T,test_size=0.30, random_state=seed)       
            
    corr=np.corrcoef(spks[:,train_idx])
    np.fill_diagonal(corr,0)
    corr = np.nan_to_num(corr, nan=0.0)

    thresh=np.percentile(np.abs(corr),85)
    corr[np.abs(corr)<thresh]=0
    corr[corr<0]=0

    corr_exc = corr[~red_labels][:, ~red_labels]      # E × E
    corr_inh = corr[~red_labels][:,  red_labels]      # E × I
    corr_inh = np.nan_to_num(corr_inh,nan=0.0)
    corr_exc = np.nan_to_num(corr_exc, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr_exc, 0.0)
    np.fill_diagonal(corr_inh, 0.0)


    # 4) load your sigma_big from the *results* tree
    sigma_big_path = mouse_dir  / "MI_variation_sigma_simultaneous_reach.npy"
    sigma_big = np.load(sigma_big_path, allow_pickle=True).astype(bool)

    # 4.5) load triadic weights, compute pearson correlation across all time points, plot histogram 
    all_CMI=np.load(os.path.join(mouse_dir,"all_CMI_simultaneous_reach/all_CMI_simultaneous_reach.npy"),allow_pickle=True)
    all_CMI=all_CMI.astype(np.float64)
    all_CMI=np.mean(all_CMI,axis=0)
    triadic=np.nan_to_num(all_CMI,nan=0.0)
    pearson        = np.corrcoef(spks_exc)
    np.fill_diagonal(pearson,0)
    pearson=np.nan_to_num(pearson,nan=0.0)
    in_degree=np.sum(pearson,axis=0)

    # 5) run your three models exactly as before:
    exc_in, inh_in = triadic_inputs_fast(spks_exc, spks_inh,
                                                 corr_exc, corr_inh, sigma_big)
    train_r2_mask, test_r2_mask = \
                linreg_triadic_io(exc_in, inh_in, spks_exc, train_idx, test_idx)
    train_r2_weight, test_r2_weight   = \
                linreg_weighted_input(spks_exc_reach, train_idx, test_idx,
                                      thresh_pct, "triadic", "pos", inh_idx,mouse,day)
    train_r2_pear_neg, test_r2_pear_neg = \
                linreg_weighted_input(spks_reach, train_idx, test_idx,
                                      0, "pearson", "neg", inh_idx,mouse,day)
    train_r2_pear_pos, test_r2_pear_pos = \
                linreg_weighted_input(spks_reach, train_idx, test_idx,
                                      0, "pearson", "pos", inh_idx,mouse,day)

    # 6) collect into your r2_sets dict
    r2_sets = {
                "pear_pos":  dict(train=train_r2_pear_pos,  test=test_r2_pear_pos),
                "pear_neg":  dict(train=train_r2_pear_neg,  test=test_r2_pear_neg),
                "tri_mask": dict(train=train_r2_mask,     test=test_r2_mask),
                "tri_weight":  dict(train=train_r2_weight,      test=test_r2_weight),
            }

    # 7) make a per‐mouse/day figs folder
    fig_dir = mouse_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 7.5) histogram of weights 
    weight_histograms(triadic,pearson,outdir=str(fig_dir))

    # 8A) single‐model histograms
    for tag, arrs in r2_sets.items():
        plot_hist(arrs["train"], arrs["test"], tag, outdir=str(fig_dir))

    # 8B) pairwise comparisons
    pairs = [
                ("pear_pos", "tri_mask"),
                ("pear_neg", "tri_mask"),
                ("pear_pos", "tri_weight"),
                ("pear_neg", "tri_weight"),
                ("pear_neg", "pear_pos"),
                ("tri_weight", "tri_mask")
            ]
    for ref_key, cmp_key in pairs:
        ref_vec = r2_sets[ref_key]["test"]
        cmp_vec = r2_sets[cmp_key]["test"]

        # if it’s pearson, restrict to excitatory neurons
        if ref_key.startswith("pear"):
            ref_vec = ref_vec[exc_idx]
        if cmp_key.startswith("pear"):
            cmp_vec = cmp_vec[exc_idx]

        tag = f"{ref_key}_vs_{cmp_key}"
        plot_scatter(ref_vec, cmp_vec, tag,      outdir=str(fig_dir))
        plot_heatmap(ref_vec,  cmp_vec, tag,      outdir=str(fig_dir))
        plot_pct_imp_vs_degree(ref_vec, cmp_vec, in_degree, tag, str(fig_dir), thresh=0.5)

        print(f" → saved all figs in {fig_dir}\n")

#run_mouse("mouse46","082524")

def run_all():
    data_root = "data"
    results_root = "results" 

    mice = [d for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root,d))]

    for mouse in mice:
        day_dirs = sorted(os.listdir(os.path.join(DATA_ROOT, mouse)))
        if not day_dirs: 
            continue
        for day in day_dirs: 
            print(f"→ {mouse} / {day}")
            run_mouse(str(mouse),str(day))

#run_all()

mouse = "mouse46"
day_dirs = sorted(os.listdir("data/mouse46"))
for day in day_dirs:
    print(f"→ {mouse} / {day}")
    run_mouse(str(mouse),str(day))