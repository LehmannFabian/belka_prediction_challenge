import numpy as np
import pandas as pd
import pandas.api.types
import sklearn.metrics
from sklearn.metrics import average_precision_score


def kaggle_score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    '''
    Calculates the average of mAP score across each protein-group combination.
    This metric only applies to Leash Bio - Predict New Medicines with BELKA
    https://www.kaggle.com/competitions/leash-BELKA
    Pseudocode:
    1. Calculate mAP at each protein-group combination
    2. Return average of Step 1
    '''

    target = 'binds'

    #del solution[row_id_column_name] # commented out, because not needed
    #del submission[row_id_column_name] #commented out, because not needed
    
    # Run basic QC checks on the inputs
    if not pandas.api.types.is_numeric_dtype(submission.values):
        raise Exception('All submission values must be numeric')

    if not np.isfinite(submission.values).all():
        raise Exception('All submission values must be finite')

    if not pandas.api.types.is_numeric_dtype(submission.values):
        raise Exception('All target values must be numeric')

    if submission.min().min() < 0:
        raise Exception('All target values must be at least zero')

    if submission.max().max() > 1:
        raise Exception('All target values must be no greater than one')

    protein_names = solution['protein_name'].unique().tolist()
    split_groups = solution['split_group'].unique().tolist()

    scores = []

    for protein_name in protein_names:
        for split_group in split_groups:
            select = (solution['protein_name'] == protein_name) & (solution['split_group'] == split_group)
            if len(solution.loc[select]) > 0: # not all combinations are present in the Public split
                #score = kaggle_metric_utilities.safe_call_score(
                #    sklearn.metrics.average_precision_score,
                #    solution.loc[select, target].values,
                #    submission.loc[select].values
                #)

                score = average_precision_score(
                    solution.loc[select, target].values,
                    submission.loc[select].values
                )
                scores.append(score)

    return np.mean(scores)