# Exercises in order to perform laboratory work


# Import of modules
import numpy as np
from matplotlib.pyplot import hist, plot, show, grid, title, xlabel, ylabel, legend, axis, imshow


def tar_imp_hists(all_scores, all_labels):
    # Function to compute target and impostor histogram
    
    tar_scores = []
    imp_scores = []

    ###########################################################
    # Here is your code
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    tar_scores = all_scores[all_labels == 1]
    imp_scores = all_scores[all_labels == 0]
    ###########################################################
    
    tar_scores = np.array(tar_scores)
    imp_scores = np.array(imp_scores)
    
    return tar_scores, imp_scores

def llr(all_scores, all_labels, tar_scores, imp_scores, gauss_pdf):
    # Function to compute log-likelihood ratio
    
    tar_scores_mean = np.mean(tar_scores)
    tar_scores_std  = np.std(tar_scores)
    imp_scores_mean = np.mean(imp_scores)
    imp_scores_std  = np.std(imp_scores)
    
    all_scores_sort   = np.zeros(len(all_scores))
    ground_truth_sort = np.zeros(len(all_scores), dtype='bool')
    
    ###########################################################
    # Here is your code
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels, dtype='bool')
    
    sort_idx = np.argsort(all_scores)
    all_scores_sort   = all_scores[sort_idx]
    ground_truth_sort = all_labels[sort_idx]
    ###########################################################
    
    tar_gauss_pdf = np.zeros(len(all_scores))
    imp_gauss_pdf = np.zeros(len(all_scores))
    LLR           = np.zeros(len(all_scores))
    
    ###########################################################
    # Here is your code
    tar_gauss_pdf = gauss_pdf(all_scores_sort, tar_scores_mean, tar_scores_std)
    imp_gauss_pdf = gauss_pdf(all_scores_sort, imp_scores_mean, imp_scores_std)
    LLR           = np.log((tar_gauss_pdf + 1e-10) / (imp_gauss_pdf + 1e-10))
    ###########################################################
    
    return ground_truth_sort, all_scores_sort, tar_gauss_pdf, imp_gauss_pdf, LLR

def map_test(ground_truth_sort, LLR, tar_scores, imp_scores, P_Htar):
    # Function to perform maximum a posteriori test
    
    len_thr = len(LLR)
    fnr_thr = np.zeros(len_thr)
    fpr_thr = np.zeros(len_thr)
    P_err   = np.zeros(len_thr)
    
    for idx in range(len_thr):
        solution = LLR > LLR[idx]                                      # decision
        
        err = (solution != ground_truth_sort)                          # error vector
        
        fnr_thr[idx] = np.sum(err[ ground_truth_sort])/len(tar_scores) # prob. of Type I  error P(Dimp|Htar), false negative rate (FNR)
        fpr_thr[idx] = np.sum(err[~ground_truth_sort])/len(imp_scores) # prob. of Type II error P(Dtar|Himp), false positive rate (FPR)
        
        P_err[idx]   = fnr_thr[idx]*P_Htar + fpr_thr[idx]*(1 - P_Htar) # prob. of error
    
    # Plot error's prob.
    plot(LLR, P_err, color='blue')
    xlabel('$LLR$'); ylabel('$P_e$'); title('Probability of error'); grid(); show()
        
    P_err_idx = np.argmin(P_err) # argmin of error's prob.
    P_err_min = fnr_thr[P_err_idx]*P_Htar + fpr_thr[P_err_idx]*(1 - P_Htar)
    
    return LLR[P_err_idx], fnr_thr[P_err_idx], fpr_thr[P_err_idx], P_err_min

def neyman_pearson_test(ground_truth_sort, LLR, tar_scores, imp_scores, fnr):
    # Function to perform Neyman-Pearson test
    
    thr   = 0.0
    fpr   = 0.0
    
    ###########################################################
    # Here is your code
    len_thr = len(LLR)
    fnr_thr = np.zeros(len_thr)
    fpr_thr = np.zeros(len_thr)
    
    for idx in range(len_thr):
        solution = LLR > LLR[idx]
        err = (solution != ground_truth_sort)
        
        fnr_thr[idx] = np.sum(err[ ground_truth_sort]) / len(tar_scores)
        fpr_thr[idx] = np.sum(err[~ground_truth_sort]) / len(imp_scores)
        
    idx_np = np.argmin(np.abs(fnr_thr - fnr))
    thr = LLR[idx_np]
    fpr = fpr_thr[idx_np]
    ###########################################################
    
    return thr, fpr

def bayes_test(ground_truth_sort, LLR, tar_scores, imp_scores, P_Htar, C00, C10, C01, C11):
    # Function to perform Bayes' test
    
    thr   = 0.0
    fnr   = 0.0
    fpr   = 0.0
    AC    = 0.0
    
    ###########################################################
    # Here is your code
    len_thr = len(LLR)
    fnr_thr = np.zeros(len_thr)
    fpr_thr = np.zeros(len_thr)
    AC_thr  = np.zeros(len_thr)
    
    for idx in range(len_thr):
        solution = LLR > LLR[idx]
        err = (solution != ground_truth_sort)
        
        fnr_thr[idx] = np.sum(err[ ground_truth_sort]) / len(tar_scores)
        fpr_thr[idx] = np.sum(err[~ground_truth_sort]) / len(imp_scores)
        
        AC_thr[idx] = (C00 * (1 - fnr_thr[idx]) * P_Htar +
                       C10 * fnr_thr[idx] * P_Htar +
                       C01 * fpr_thr[idx] * (1 - P_Htar) +
                       C11 * (1 - fpr_thr[idx]) * (1 - P_Htar))
        
    plot(LLR, AC_thr, color='blue')
    xlabel('$LLR$'); ylabel('$\\overline{C}$'); title('Average cost'); grid(); show()
    
    AC_idx = np.argmin(AC_thr)
    thr = LLR[AC_idx]
    fnr = fnr_thr[AC_idx]
    fpr = fpr_thr[AC_idx]
    AC  = AC_thr[AC_idx]
    ###########################################################
    
    return thr, fnr, fpr, AC

def minmax_test(ground_truth_sort, LLR, tar_scores, imp_scores, P_Htar_thr, C00, C10, C01, C11):
    # Function to perform minimax test
    
    thr    = 0.0
    fnr    = 0.0
    fpr    = 0.0
    AC     = 0.0
    P_Htar = 0.0
    
    ###########################################################
    # Here is your code
    len_thr = len(LLR)
    fnr_thr = np.zeros(len_thr)
    fpr_thr = np.zeros(len_thr)
    
    for idx in range(len_thr):
        solution = LLR > LLR[idx]
        err = (solution != ground_truth_sort)
        
        fnr_thr[idx] = np.sum(err[ ground_truth_sort]) / len(tar_scores)
        fpr_thr[idx] = np.sum(err[~ground_truth_sort]) / len(imp_scores)
        
    AC_max = np.zeros(len(P_Htar_thr))
    idx_min_list = np.zeros(len(P_Htar_thr), dtype=int)
    
    for i, p in enumerate(P_Htar_thr):
        AC_curve = (C00 * (1 - fnr_thr) * p +
                    C10 * fnr_thr * p +
                    C01 * fpr_thr * (1 - p) +
                    C11 * (1 - fpr_thr) * (1 - p))
        
        min_idx = np.argmin(AC_curve)
        AC_max[i] = AC_curve[min_idx]
        idx_min_list[i] = min_idx
        
    plot(P_Htar_thr, AC_max, color='blue')
    xlabel('$P(H_0)$'); ylabel('$\\overline{C}_{max}$'); title('Minimax average cost'); grid(); show()
    
    minmax_idx = np.argmax(AC_max)
    best_thr_idx = idx_min_list[minmax_idx]
    
    thr    = LLR[best_thr_idx]
    fnr    = fnr_thr[best_thr_idx]
    fpr    = fpr_thr[best_thr_idx]
    AC     = AC_max[minmax_idx]
    P_Htar = P_Htar_thr[minmax_idx]
    ###########################################################
    
    return thr, fnr, fpr, AC, P_Htar