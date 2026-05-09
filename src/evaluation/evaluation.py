import os
from typing import Tuple, Any, Dict

from pathlib import Path
import torch
import wandb
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from torchmetrics import ConfusionMatrix
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, balanced_accuracy_score
from torchmetrics.functional import accuracy, f1_score

from src.datasets.general import ProteinName
from src.evaluation.scores import kaggle_score


def create_evaluation_dataframe_from_multiple_predictions_per_row_dataset_model_predictions(val_df, model_predictions) -> pd.DataFrame:
    #columns["protein_name", "binds", "model_predictions", "model_prediction_probabilities"]
    predictions, probabilities = model_predictions

    brd4_dataframe = pd.DataFrame(data={
        'protein_name': ProteinName.BRD4.value,
        'binds': val_df[f'binds_{ProteinName.BRD4.value}'],
        'model_predictions': predictions['brd4'],
        "model_prediction_probabilities": probabilities['brd4']
    })

    seh_dataframe = pd.DataFrame(data={
        'protein_name': ProteinName.sEH.value,
        'binds': val_df[f'binds_{ProteinName.sEH.value}'],
        'model_predictions': predictions['seh'],
        "model_prediction_probabilities": probabilities['seh']
    })

    hsa_dataframe = pd.DataFrame(data={
        'protein_name': ProteinName.HSA.value,
        'binds': val_df[f'binds_{ProteinName.HSA.value}'],
        'model_predictions': predictions['hsa'],
        "model_prediction_probabilities": probabilities['hsa']
    })

    return pd.concat([brd4_dataframe, seh_dataframe, hsa_dataframe], axis=0)

def get_torch_confusion_matrix(
        dataframe: pd.DataFrame,
        figure_title=None,
        plot_args={}
) -> tuple[Figure, Axes]:
    preds_tensor = torch.tensor(dataframe['model_predictions'].values)
    target_tensor = torch.tensor(dataframe['binds'].values)

    confmat = ConfusionMatrix(task="binary", num_classes=2)

    confmat.update(preds_tensor, target_tensor)

    fig, ax = confmat.plot(labels=['does not bind', 'binds'], **plot_args)

    if figure_title is not None:
        fig.suptitle(figure_title, fontweight='bold', fontsize=20)

    return fig, ax


def save_wandb_confusion_matrix(dataframe: pd.DataFrame) -> None:
    wandb.log({
        "conf_mat_all_proteins": wandb.plot.confusion_matrix(
            y_true=dataframe['binds'].values,
            preds=dataframe['model_predictions'].values,
            class_names=['does not bind', 'binds']
        )
    })


def get_torch_confusion_matrices_for_each_protein(dataframe: pd.DataFrame) -> tuple[Figure, Axes]:
    hsa = dataframe[dataframe['protein_name'] == ProteinName.HSA.value]
    brd4 = dataframe[dataframe['protein_name'] == ProteinName.BRD4.value]
    seh = dataframe[dataframe['protein_name'] == ProteinName.sEH.value]

    fig, axs = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle('Separate confusion matrix for each of the 3 proteins', fontweight='bold', fontsize=20)
    fig_hsa, ax_hsa = get_torch_confusion_matrix(hsa, plot_args={"ax": axs[0]})
    fig_brd4, ax_brd4 = get_torch_confusion_matrix(brd4, plot_args={"ax": axs[1]})
    fig_seh, ax_seh = get_torch_confusion_matrix(seh, plot_args={"ax": axs[2]})

    ax_hsa.set_title('ALB (HSA)')
    ax_brd4.set_title('BRD4')
    ax_seh.set_title('EPHX2 (sEH)')

    fig.tight_layout()
    return fig, axs


def save_wandb_confusion_matrices_for_each_protein() -> None:
    pass


def get_roc_auc(dataframe: pd.DataFrame) -> float:
    fpr, tpr, thresholds = roc_curve(dataframe["binds"], dataframe["model_prediction_probabilities"])
    return auc(fpr, tpr)


def get_skit_learn_roc_curve(dataframe: pd.DataFrame) -> tuple[Figure, Axes]:
    fpr, tpr, thresholds = roc_curve(dataframe["binds"], dataframe["model_prediction_probabilities"])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')  # Diagonal line
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic')
    ax.legend(loc="lower right")
    ax.grid()
    fig.tight_layout()
    return fig, ax


def save_wandb_roc_curve(dataframe: pd.DataFrame) -> None:
    both_classes_prediction_probas = list(map(lambda x: (1 - x, x), dataframe['model_prediction_probabilities']))

    wandb.log({
        "roc": wandb.plot.roc_curve(
            y_true=dataframe['binds'],
            y_probas=both_classes_prediction_probas,
            labels=['does not bind', 'binds']
        )
    })


def get_pr_auc(dataframe: pd.DataFrame) -> float:
    precision, recall, thresholds = precision_recall_curve(dataframe["binds"],
                                                           dataframe["model_prediction_probabilities"])
    return auc(recall, precision)


def get_skit_learn_pr_curve(dataframe: pd.DataFrame) -> tuple[Figure, Axes]:
    precision, recall, thresholds = precision_recall_curve(dataframe["binds"],
                                                           dataframe["model_prediction_probabilities"])
    auc_precision_recall = auc(recall, precision)

    fig, ax = plt.subplots()
    ax.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {auc_precision_recall:.2f})')
    # ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')  # Diagonal line
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall')
    ax.legend(loc="lower right")
    ax.grid()
    fig.tight_layout()
    return fig, ax


def save_wandb_pr_curve(dataframe: pd.DataFrame) -> None:
    both_classes_prediction_probas = list(map(lambda x: (1 - x, x), dataframe['model_prediction_probabilities']))

    wandb.log({
        "pr": wandb.plot.pr_curve(
            y_true=dataframe['binds'],
            y_probas=both_classes_prediction_probas,
            labels=['does not bind', 'binds']
        )
    })


def get_kaggle_score(dataframe: pd.DataFrame) -> float:
    solution = pd.DataFrame(data={
        "binds": dataframe['binds'].values,
        "protein_name": dataframe['protein_name'].values
    })

    submission = pd.DataFrame(data={
        "binds": dataframe['model_prediction_probabilities'].values
    })

    solution["split_group"] = 'validation'  # needed for implementation from kaggle

    return kaggle_score(solution, submission, 'id')


def get_single_scalar_metrics(dataframe: pd.DataFrame, dict_key_prefix='') -> Dict[str, float]:
    targets = dataframe['binds'].values
    predictions = dataframe['model_predictions'].values
    prediction_tensor = torch.tensor(predictions)
    target_tensors = torch.tensor(dataframe['binds'].values)

    return {
        f"{dict_key_prefix}kaggle_score": get_kaggle_score(dataframe),
        f"{dict_key_prefix}pr_acu": get_pr_auc(dataframe),
        f"{dict_key_prefix}roc_auc": get_roc_auc(dataframe),
        f"{dict_key_prefix}accuracy": accuracy(
            preds=prediction_tensor,
            target=target_tensors,
            task='binary'
        ).item(),
        f"{dict_key_prefix}f1_score_binds": f1_score(
            preds=prediction_tensor,
            target=target_tensors,
            task='binary'
        ).item(),
        f"{dict_key_prefix}f1_score_does_not_bind": f1_score(
            preds=1 - prediction_tensor,
            target=1 - target_tensors,
            task='binary'
        ).item(),
        f"{dict_key_prefix}balanced_accuracy": balanced_accuracy_score(
            y_true=targets,
            y_pred=predictions
        )
    }


def evaluate(dataframe: pd.DataFrame, save_to_path=None, log_to_wandb=False, wandb_run_subfolder_path=None)->dict:
    """
    Evaluates predictions against ground truth labels and logs results to wandb.

    Parameters:
    -------------
    data: Pandas Dataframe
        columns ["protein_name","binds", "model_predictions", "model_prediction_probabilities"]

    -------------
    Returns: dict
    """

    fig_all_proteins_confusion_matrix, _ = get_torch_confusion_matrix(
        dataframe,
        figure_title="Confusion matrix all 3 proteins"
    )
    fig_confusion_matrix_for_each_protein, _ = get_torch_confusion_matrices_for_each_protein(dataframe)
    fig_roc_curve, _ = get_skit_learn_roc_curve(dataframe)
    fig_pr_curve, _ = get_skit_learn_pr_curve(dataframe)

    scalar_metrics = get_single_scalar_metrics(dataframe)

    write_to_paths = []

    if save_to_path is not None:
        write_to_paths.append(save_to_path)

    if log_to_wandb:
        if wandb_run_subfolder_path is None:
            wand_db_write_folder_root = wandb.run.dir
        else:
            wand_db_write_folder_root = f'{wandb.run.dir}/{wandb_run_subfolder_path}'

        write_to_paths.append(wand_db_write_folder_root)

    for save_path in write_to_paths:
        Path(save_path).mkdir(parents=True, exist_ok=True)
        for format in ('svg', 'png'):
            fig_all_proteins_confusion_matrix.savefig(save_path + f'/all_proteins_confusion_matrix.{format}')
            fig_confusion_matrix_for_each_protein.savefig(save_path + f'/confusion_matrices_all_proteins.{format}')
            fig_roc_curve.savefig(save_path + f'/roc_curve.{format}')
            fig_pr_curve.savefig(save_path + f'/pr_curve.{format}')

    if log_to_wandb:
        for file in os.listdir(wand_db_write_folder_root):
            if file.endswith(".png"):
                file_path = os.path.join(wand_db_write_folder_root, file)
                log_key_name = file.removesuffix(".png")
                wandb.log({log_key_name: wandb.Image(file_path)})
                os.remove(file_path)

        save_wandb_pr_curve(dataframe)
        save_wandb_roc_curve(dataframe)
        save_wandb_confusion_matrix(dataframe)

        wandb.log(scalar_metrics)
        wandb.save(f'{wand_db_write_folder_root}/*', base_path=wandb.run.dir)

    return scalar_metrics
