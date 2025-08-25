import os
import gc
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import pearsonr


def sigma(x_idx, y_idx, z_idx, cond_MI, mean_MI, bin_num):
    p_zm = 1 / bin_num
    return np.sqrt(np.sum([
        p_zm * (cond_MI[x_idx][y_idx][i] - mean_MI[x_idx][y_idx]) ** 2
        for i in range(bin_num)
    ]))


def max_dev(x_idx, y_idx, z_idx, cond_MI, mean_MI):
    vals = cond_MI[z_idx][x_idx][y_idx]
    return np.max(np.abs(vals - mean_MI[z_idx][x_idx][y_idx]))


def Tn(x_idx, y_idx, z_idx, cond_MI):
    vals = cond_MI[z_idx][x_idx][y_idx]
    return np.abs(vals[0] - vals[1])


def calculate_MI_cond_for_k(args):
    obj, k, mi_type = args
    save_dir = os.path.join(obj.output_dir,
                            f"MI_cond_{mi_type}_{obj.reach}")
    os.makedirs(save_dir, exist_ok=True)

    # build Ne x Ne x bin_num array
    MI_cond_zk = np.array([
        [
            [obj.calc_cond_MI(obj.exc_spks[i],
                               obj.exc_spks[j],
                               obj.inh_spks[k],
                               l,
                               mi_type)
             for l in range(obj.bin_num)]
            for j in range(obj.Ne)
        ]
        for i in tqdm(obj.sample_index,
                      desc=f"Processing i for k={k}")
    ])

    np.save(os.path.join(save_dir, f"MI_cond_z{k}.npy"), MI_cond_zk)
    del MI_cond_zk
    gc.collect()
    return k


def calculate_CMI_for_z(args):
    obj, z_idx, cond_MI, mi_type = args
    CMI_for_z = np.zeros((obj.Ne, obj.Ne))
    for x_idx in obj.sample_index:
        for y_idx in range(obj.Ne):
            CMI_for_z[x_idx, y_idx] = obj.calc_CMI_xyz(
                z_idx, x_idx, y_idx, cond_MI, mi_type
            )
    return z_idx, CMI_for_z


def calculate_variation_for_z(args):
    (z_idx, var_type, mi_type,
     Ne, sample_index, bin_num,
     reach, base) = args

    # load cond_MI and mean_MI for this z
    cond_MI = np.load(
        os.path.join(base,
                     f"MI_cond_{mi_type}_{reach}",
                     f"MI_cond_z{z_idx}.npy"),
        allow_pickle=True
    )
    mean_MI = np.load(
        os.path.join(base,
                     f"all_CMI_{mi_type}_{reach}",
                     f"all_CMI_{mi_type}_z{z_idx}_{reach}.npy"),
        allow_pickle=True
    )

    variation_z = np.zeros((Ne, Ne))
    save_dir = os.path.join(base, f"variation_{var_type}_{reach}")
    os.makedirs(save_dir, exist_ok=True)

    for x_idx in sample_index:
        for y_idx in range(Ne):
            if var_type == 'sigma':
                variation_z[x_idx, y_idx] = sigma(
                    x_idx, y_idx, z_idx,
                    cond_MI, mean_MI, bin_num
                )
            elif var_type == 'T':
                variation_z[x_idx, y_idx] = max_dev(
                    x_idx, y_idx, z_idx,
                    cond_MI, mean_MI
                )
            else:  # Tn
                variation_z[x_idx, y_idx] = Tn(
                    x_idx, y_idx, z_idx,
                    cond_MI
                )

    np.save(
        os.path.join(save_dir, f"variation_{var_type}_z{z_idx}.npy"),
        variation_z
    )
    return z_idx, variation_z


class TriadicInference:
    def __init__(
        self,
        spks,
        red_labels,
        bin_num,
        reach,
        run_MI_cond: bool = False,
        run_all_CMI: bool = False,
        run_variation: bool = False,
        output_dir: str = None
    ):
        # core data
        self.spks = spks
        self.red_labels = red_labels
        self.T = spks.shape[1]
        self.N = len(red_labels)
        self.Ni = int(red_labels.sum())
        self.Ne = self.N - self.Ni
        self.bin_num = bin_num
        self.reach = reach

        # where outputs go
        self.output_dir = output_dir or os.getcwd()
        os.makedirs(self.output_dir, exist_ok=True)

        # split spikes
        self.inh_spks = spks[red_labels]
        self.exc_spks = spks[~red_labels]
        self.sample_index = range(self.Ne)

        mi_type = 'simultaneous'

        # 1) conditional MI
        if run_MI_cond:
            self.calc_MI_cond_for_all_triplets(mi_type)

        # 2) load cond_MI if needed
        if run_all_CMI or run_variation:
            mi_cond_dir = os.path.join(
                self.output_dir,
                f"MI_cond_{mi_type}_{self.reach}"
            )
            self.cond_MI = [
                np.load(
                    os.path.join(mi_cond_dir,
                                 f"MI_cond_z{k}.npy"),
                    allow_pickle=True
                )
                for k in range(self.Ni)
            ]

        # 3) mean MI
        if run_all_CMI:
            self.mean_MI = self.calc_all_CMI(self.cond_MI, mi_type)
        elif run_variation:
            mean_dir = os.path.join(
                self.output_dir,
                f"all_CMI_{mi_type}_{self.reach}"
            )
            self.mean_MI = [
                np.load(
                    os.path.join(mean_dir,
                                 f"all_CMI_{mi_type}_z{k}_{self.reach}.npy"),
                    allow_pickle=True
                )
                for k in range(self.Ni)
            ]

        # 4) variation
        if run_variation:
            self.variation = self.calc_variation(
                var_type='sigma',
                mi_type=mi_type,
                mean_MI=self.mean_MI
            )
        else:
            var_fn = os.path.join(
                self.output_dir,
                f"MI_variation_sigma_{mi_type}_{self.reach}.npy"
            )
            self.variation = np.load(var_fn, allow_pickle=True)

    def pearson_correlation(self, x, y):
        # standard Pearson r
        if len(x) != len(y):
            raise ValueError("Arrays must match in length")
        cov = np.sum((x - x.mean()) * (y - y.mean()))
        denom = len(x) * x.std() * y.std()
        return cov / denom if denom != 0 else 0

    def sort_inh_activity(self, z):
        times = np.arange(len(z))
        data = pd.DataFrame({'time': times, 'z': z})
        try:
            data['bin'] = pd.qcut(data['z'], q=self.bin_num, labels=False)
        except ValueError:
            noise = np.random.normal(0, 1e-10, size=z.shape)
            data['z'] += noise
            data['bin'] = pd.qcut(data['z'], q=self.bin_num,
                                  labels=False, duplicates='drop')
        return data.groupby('bin')['time'].apply(list)

    def calc_cond_MI(self, x, y, z, m, mi_type):
        bins = self.sort_inh_activity(z)
        times = bins[m]
        x_c = x[times]
        y_c = y[times] if mi_type=='simultaneous' else np.roll(y, 1)[times]
        return self.pearson_correlation(x_c, y_c)

    def calc_MI_cond_for_all_triplets(self, mi_type):
        args = [(self, k, mi_type) for k in range(self.Ni)]
        with ProcessPoolExecutor() as executor:
            for _ in tqdm(executor.map(calculate_MI_cond_for_k, args),
                          total=len(args), desc="MI_cond_all_k"): pass

    def calc_CMI_xyz(self, z_idx, x_idx, y_idx, cond_MI, mi_type):
        return np.mean(cond_MI[z_idx][x_idx][y_idx])

    def calc_all_CMI(self, cond_MI, mi_type):
        save_dir = os.path.join(self.output_dir,
                                f"all_CMI_{mi_type}_{self.reach}")
        os.makedirs(save_dir, exist_ok=True)
        args = [(self, z, cond_MI, mi_type) for z in range(self.Ni)]
        all_CMI = [None]*self.Ni
        with ProcessPoolExecutor() as executor:
            for z_idx, CMI_z in executor.map(calculate_CMI_for_z, args):
                all_CMI[z_idx] = CMI_z
                np.save(
                    os.path.join(save_dir,
                                 f"all_CMI_{mi_type}_z{z_idx}_{self.reach}.npy"),
                    CMI_z
                )
        stacked = np.array(all_CMI, dtype=object)
        np.save(
            os.path.join(save_dir,
                         f"all_CMI_{mi_type}_{self.reach}.npy"),
            stacked
        )
        return stacked

    def calc_variation(self, var_type, mi_type, mean_MI=None):
        args = [
            (
                z, var_type, mi_type,
                self.Ne, list(self.sample_index),
                self.bin_num, self.reach,
                self.output_dir
            )
            for z in range(self.Ni)
        ]
        variation = [None]*self.Ni
        with ProcessPoolExecutor() as executor:
            for z_idx, var_z in executor.map(calculate_variation_for_z, args):
                variation[z_idx] = var_z
        stacked = np.array(variation, dtype=object)
        out_fn = os.path.join(
            self.output_dir,
            f"MI_variation_{var_type}_{mi_type}_{self.reach}.npy"
        )
        np.save(out_fn, stacked)
        os.makedirs(os.path.join(self.output_dir, 'triadic_inference_finished'),
                    exist_ok=True)
        return stacked

# Optional: test helper
# def trial(reach, spks, red_labels):
#     ti = TriadicInference(
#         spks, red_labels, bin_num=4, reach=reach,
#         run_MI_cond=True, run_all_CMI=True, run_variation=True,
#         output_dir=os.getcwd()
#     )
#     return ti

