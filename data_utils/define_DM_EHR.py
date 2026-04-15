#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  3 10:28:08 2026

@author: hrashi4
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")


def thresh_no_pre_DM(lab_val, Dm_ub, noDm_lb, noDm_ub):
    is_DM = -1
    if lab_val >= Dm_ub:
        is_DM  = 1
        is_preDM = 0
    elif (noDm_lb <= lab_val) and (lab_val <= noDm_ub):
        is_DM  = 0
        is_preDM = 1
    else:
        is_DM  = 0
        is_preDM = 0    
    if is_DM == 1:
        print('Another patients with undiagnosed DM!')
    return is_DM, is_preDM



def define_DM(noDm_mrn, dirc, fname):
    ccts_df = pd.read_csv(os.path.join(dirc, fname))
    ccts_df = ccts_df[ccts_df['MRN'].isin(noDm_mrn)]
    ccts_df = ccts_df.reset_index()
    print(ccts_df["LAB_NAME"].unique())
    nans = 0
    
    for idx, row in ccts_df.iterrows():
        if (row["LAB_NAME"] == "HGB A1C") or (row["LAB_NAME"] == "Hemoglobin A1c/Hemoglobin.total in Blood"):
            noDm_flag, preDm_flag = thresh_no_pre_DM(row["VALUE"], 6.6, 5.7, 6.4)
        
            ccts_df.loc[idx, "is_DM"]  = noDm_flag
            ccts_df.loc[idx, "is_preDM"] = preDm_flag    
        elif (row["LAB_NAME"] == "GLUCOSE,FASTING!") or (row["LAB_NAME"] == "fasting plasma glucose"):
            noDm_flag, preDm_flag = thresh_no_pre_DM(row["VALUE"], 127, 100, 125)
        
            ccts_df.loc[idx, "is_DM"]  = noDm_flag
            ccts_df.loc[idx, "is_preDM"] = preDm_flag
        elif (row["LAB_NAME"] == "Glucose SerPl-mCnc") or (row["LAB_NAME"] == "GLUCOSE"):
            noDm_flag, preDm_flag = thresh_no_pre_DM(row["VALUE"], 202, 100, 199)
        
            ccts_df.loc[idx, "is_DM"]  = noDm_flag
            ccts_df.loc[idx, "is_preDM"] = preDm_flag         
        else:
            nans += 1
            print(f'{nans} You need to add another IF statement to include: {row["LAB_NAME"]}!')    
    
    len(f"Unique #patients flagged as DIABETIC= {ccts_df[ccts_df['is_DM']==0]['MRN'].unique()}")
    len(f"Unique #patients flagged as PRE-DIABETIC= {ccts_df[ccts_df['is_DM']==1]['MRN'].unique()}")    
    return ccts_df


def define_DM_pt_ex(noDm_mrn, dirc, fname):
    ccts_df = pd.read_csv(os.path.join(dirc, fname))
    ccts_df = ccts_df[ccts_df['MRN'].isin(noDm_mrn)]
    ccts_df = ccts_df.reset_index()
    print(ccts_df["LAB_NAME"].unique())
    nans = 0
    new_df  = pd.DataFrame()
    
    for (mrn, exam), group in ccts_df.groupby(["MRN", "EXAMDATE"]):
        for idx, row in group.iterrows():
        # row = one row in this group
            if (row["LAB_NAME"] == "HGB A1C") or (row["LAB_NAME"] == "Hemoglobin A1c/Hemoglobin.total in Blood"):
                noDm_flag, preDm_flag = thresh_no_pre_DM(row["VALUE"], 6.5, 5.7, 6.4)
            
                new_df.loc[idx, "MRN"]       = mrn
                new_df.loc[idx, "EXAMDATE"] = exam
                new_df.loc[idx, "LAB_NAME"]  = row["LAB_NAME"]
                new_df.loc[idx, "VALUE"]     = row["VALUE"]
                new_df.loc[idx, "DATE_DIFF"] = row["DATE_DIFF"]                
                new_df.loc[idx, "is_DM"]     = noDm_flag
                new_df.loc[idx, "is_preDM"]  = preDm_flag 
                break
            
            elif (row["LAB_NAME"] == "GLUCOSE,FASTING!") or (row["LAB_NAME"] == "fasting plasma glucose"):
                noDm_flag, preDm_flag = thresh_no_pre_DM(row["VALUE"], 126, 100, 125)
        
                new_df.loc[idx, "MRN"]       = mrn
                new_df.loc[idx, "EXAMDATE"] = exam
                new_df.loc[idx, "LAB_NAME"]  = row["LAB_NAME"]
                new_df.loc[idx, "VALUE"]     = row["VALUE"]
                new_df.loc[idx, "DATE_DIFF"] = row["DATE_DIFF"]      
                new_df.loc[idx, "is_DM"]     = noDm_flag
                new_df.loc[idx, "is_preDM"]  = preDm_flag 
                break
        
            elif (row["LAB_NAME"] == "Glucose SerPl-mCnc") or (row["LAB_NAME"] == "GLUCOSE"):
                noDm_flag, preDm_flag = thresh_no_pre_DM(row["VALUE"], 200, 100, 199)
            
                new_df.loc[idx, "MRN"]       = mrn
                new_df.loc[idx, "EXAMDATE"] = exam
                new_df.loc[idx, "LAB_NAME"]  = row["LAB_NAME"]
                new_df.loc[idx, "VALUE"]     = row["VALUE"]
                new_df.loc[idx, "DATE_DIFF"] = row["DATE_DIFF"]      
                new_df.loc[idx, "is_DM"]     = noDm_flag
                new_df.loc[idx, "is_preDM"]  = preDm_flag 
                break
            else:
                nans += 1
                # print(f'{nans}: Another (patient, exam-date) pair ({mrn}, {exam}) with a missing LAB_NAME: {row["LAB_NAME"]}!')    
    
    # len(f"Unique #patients flagged as DIABETIC= {ccts_df[ccts_df['is_DM']==0]['MRN'].unique()}")
    # len(f"Unique #patients flagged as PRE-DIABETIC= {ccts_df[ccts_df['is_DM']==1]['MRN'].unique()}")    
    return new_df


def classify_group(group):
    """
    Input: group = all rows for one (MRN, EXAMDATE)
    Output: dict with final DM and preDM flags
    """

    # --- Separate lab types ---
    hba1c = group[group["LAB_NAME"].isin([
        "HGB A1C",
        "Hemoglobin A1c/Hemoglobin.total in Blood"
    ])]["VALUE"]

    fpg = group[group["LAB_NAME"].isin([
        "GLUCOSE,FASTING!",
        "fasting plasma glucose"
    ])]["VALUE"]

    random_glucose = group[group["LAB_NAME"].isin([
        "Glucose SerPl-mCnc",
        "GLUCOSE"
    ])]["VALUE"]

    # --- DM decision (hierarchical but uses ALL data) ---
    if not hba1c.empty and (hba1c >= 6.5).any():
        return 1, 0

    if not fpg.empty and (fpg >= 126).any():
        return 1, 0

    # if not random_glucose.empty and (random_glucose >= 200).any():
    #     return 1, 0

    # --- preDM decision (only if NOT DM) ---
    if (
        (not hba1c.empty and ((hba1c >= 5.7) & (hba1c <= 6.4)).any()) or
        (not fpg.empty and ((fpg >= 100) & (fpg <= 125)).any()) #or
        # (not random_glucose.empty and ((random_glucose >= 100) & (random_glucose <= 199)).any())
    ):
        return 0, 1

    return 0, 0


def define_DM_pt_ex_best(noDm_mrn, dirc, fname, save_dir):
    ccts_df = pd.read_csv(os.path.join(dirc, fname))
    # filter patients
    ccts_df = ccts_df[ccts_df['MRN'].isin(noDm_mrn)].reset_index(drop=True)
    print(f'\nUnique number of No-DM patients having lab measurements= {len(ccts_df["MRN"].unique())} with an average+/-SD of {ccts_df["DATE_DIFF"].mean():.2f} +/- {ccts_df["DATE_DIFF"].std():.2f} days, time difference between imaging and lab exams.\n')
    
    # ===========================================================
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))

    ax[0].hist(ccts_df['DATE_DIFF'], facecolor='blue', edgecolor='w')
    ax[0].set_xlabel('(Imaging date - Lab date)', fontsize= 13)
    ax[0].set_ylabel('Patient count', fontsize= 13)

    # ===========================================================
    ccts_df = ccts_df[abs(ccts_df['DATE_DIFF']) <= 90]
    # ===========================================================
    
    ax[1].hist(ccts_df['DATE_DIFF'], facecolor='blue', edgecolor='w')
    ax[1].set_xlabel('|Imaging date - Lab date| $\leq$ 90', fontsize= 13)
    ax[1].set_ylabel('Patient count', fontsize= 13)
    plt.tight_layout(); plt.savefig(save_dir, dpi=350)
    # ===========================================================

    results = []
    for (mrn, exam), group in ccts_df.groupby(["MRN", "EXAMDATE"]):

        is_DM, is_preDM = classify_group(group)

        results.append({
            "MRN": mrn,
            "EXAMDATE": exam,
            "is_DM": is_DM,
            "DATE_DIFF" : group['DATE_DIFF'].mean(),
            "is_preDM": is_preDM
        })

    result_df = pd.DataFrame(results)

    return result_df


def get_noDM_data(dirc, fname):
    df = pd.read_csv(os.path.join(dirc, fname))
    noDm_pts = df[df['label']==0]['MRN']
    
    print(f'Unique number of No-DM patients= {len(np.unique(noDm_pts))}')
    return np.unique(noDm_pts)


def datetime_cleaner(df): 
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    return df



if __name__=="__main__":
    path       = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset/'
    savepath   = '/Volumes/Rashidisabet/Homa/DR_prediction/prediction/results/'
    noDM_fname = 'CCTS_patients_metadata.csv'
    ccts_fname = 'CCTS_lab_measurements_NoDM.csv'
    all_DM_DR  = 'ztrain_val_test_annotations_filtered.csv'
    
    noDm_pts       = get_noDM_data(path, noDM_fname)
    # no_dm_df_flag  = define_DM(noDm_pts, path, ccts_fname)
    # no_dm_df_flag  = datetime_cleaner(no_dm_df_flag)
    
    # no_dm_df_flag_nodup = no_dm_df_flag.drop_duplicates(subset=["MRN", "EXAMDATE"])
    # no_dm_df_flag_group = no_dm_df_flag.groupby(by=["MRN", "EXAMDATE"], as_index=False).agg({'LAB_NAME':'count', 'is_DM':'max', 'is_preDM': 'max'})    
    # print(f'Out of {len(no_dm_df_flag_group["MRN"].unique())} No DM patients, {no_dm_df_flag_group["is_DM"].sum()} are determined to have DM based on lab measurements!')
    ######## ================= ######## =================  WAIT WHAAAAAAATTTT???
    ###### no_dm_df_flagged.duplicated(['MRN', 'EXAMDATE']).sum()
    ######## ================= ######## ================= 
    
    # no_dm_df_flag = define_DM_pt_ex(noDm_pts, path, ccts_fname)
    # no_dm_df_flag  = datetime_cleaner(no_dm_df_flag)
    # print(f'\nOut of {len(no_dm_df_flag["MRN"].unique())} No DM patients, {no_dm_df_flag["is_DM"].sum()} are determined to have DM based on lab measurements!')

    ######## ================= ######## ================= Respects clinical hierarchy (HbA1c > FPG > random)

    no_dm_df_flag     = define_DM_pt_ex_best(noDm_pts, path, ccts_fname, os.path.join(savepath, 'hist_lab_fundus_dates.png'))
    no_dm_df_flag     = datetime_cleaner(no_dm_df_flag) 

    undiag_dm_pts     = no_dm_df_flag[no_dm_df_flag['is_DM']==1]
    verified_noDm_pts = no_dm_df_flag[no_dm_df_flag['is_DM']==0]
    print(f'\nOut of {len(verified_noDm_pts["MRN"].unique())} No-DM patients, {len(undiag_dm_pts["MRN"].unique())} are determined to have undiagnosed DM based on lab measurements!')
    ######## ================= ######## ================= 
    
    all_df             = pd.read_csv(os.path.join(path, all_DM_DR))
    all_df             = all_df.rename(columns={'ExamDate':'EXAMDATE'})
    all_df_grouped     = all_df.groupby(['MRN', 'EXAMDATE'], as_index=False).agg({'de_FileName': 'count', 'label':'first'}).reset_index()
    all_df_grouped     = datetime_cleaner(all_df_grouped)
    all_df_grouped     = all_df_grouped[all_df_grouped['label']==0]
    
    merge = no_dm_df_flag.merge(all_df_grouped, on=['MRN', 'EXAMDATE'], how='inner', validate='1:1')
    
    undiag_dm_nimg     = merge[merge['MRN'].isin(undiag_dm_pts['MRN'])]['de_FileName'].sum()
    verified_noDm_nimg = merge[merge['MRN'].isin(verified_noDm_pts['MRN'])]['de_FileName'].sum()
    
    print(f'#Images of undiagnosed DM patients labeled as No-DM= {undiag_dm_nimg}.')
    print(f'#Images of verified No-DM patients labeled as No-DM= {verified_noDm_nimg}.')
    ###### imgs=all_df[all_df['MRN'].isin(an['MRN'])]
    
    ### undiag_dm_pts.to_csv(os.path.join(path, 'undiagnosed_DM_inNoDMCohort.csv'), sep=',', index=False)
    
    ######## ================= ######## ================= 
    train_df          = pd.read_csv(os.path.join(path, 'train_annotations_filtered.csv'))
    val_df            = pd.read_csv(os.path.join(path, 'val_annotations_filtered.csv'))
    test_df           = pd.read_csv(os.path.join(path, 'test_annotations_filtered.csv'))    
    
    
    
    