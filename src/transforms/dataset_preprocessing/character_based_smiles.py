import pandas as pd
from src.models.transformer.byCharacter.tokenizer import CharacterBasedSmilesProteinBindingClassifierTokenizer
from datasets import Dataset
from src.datasets.general import ProteinName
from src.utils.utils import is_empty


def dataset_mapping(row, tokenizer, has_target=False):
    model_input, n_removed_tokens = tokenizer(row['molecule_smiles'])

    add_to_datapoint = {}
    if has_target:
        brd4_binds = row[f'binds_{ProteinName.BRD4.value}']
        hsa_binds = row[f'binds_{ProteinName.HSA.value}']
        seh_binds = row[f'binds_{ProteinName.sEH.value}']

        model_target = [
            float(brd4_binds) if not is_empty(brd4_binds) else None,
            float(hsa_binds) if not is_empty(hsa_binds) else None,
            float(seh_binds) if not is_empty(seh_binds) else None
        ]

        if (
                (f'loss_binds_{ProteinName.BRD4.value}' in row) and
                (f'loss_binds_{ProteinName.HSA.value}' in row) and
                (f'loss_binds_{ProteinName.sEH.value}' in row)
        ):
            model_loss_target = [
                float(row[f'loss_binds_{ProteinName.BRD4.value}']),
                float(row[f'loss_binds_{ProteinName.HSA.value}']),
                float(row[f'loss_binds_{ProteinName.sEH.value}'])
            ]
            add_to_datapoint['model_loss_target'] = model_loss_target

        add_to_datapoint['model_target'] = model_target
    else:  # when it is the test set
        add_to_datapoint[ProteinName.BRD4.value] = row[ProteinName.BRD4.value]
        add_to_datapoint[ProteinName.HSA.value] = row[ProteinName.HSA.value]
        add_to_datapoint[ProteinName.sEH.value] = row[ProteinName.sEH.value]

    return {
        "model_input_sequence_length": model_input.shape[0],
        "number_of_removed_tokens_by_tokenizer": n_removed_tokens,
        "model_input": model_input,
        **add_to_datapoint
    }


def preprocess_dataset_character_based_smiles(dataset, tokenizer, has_target=False):
    dataset = dataset.map(lambda row: dataset_mapping(row=row, tokenizer=tokenizer, has_target=has_target))

    columns_to_add = []
    if 'model_loss_target' in dataset.features.keys():
        columns_to_add.append('model_loss_target')

    if 'model_target' in dataset.features.keys():
        columns_to_add.append('model_target')

    dataset = dataset.with_format(
        "torch", columns=[
            'model_input',
            'model_input_sequence_length',
            *columns_to_add],
        output_all_columns=True
    )

    return dataset


def get_preprocessed_dataset_character_based_smiles(dataset_df: pd.DataFrame,
                                                    tokenizer: CharacterBasedSmilesProteinBindingClassifierTokenizer,
                                                    has_target=False) -> Dataset:
    dataset = Dataset.from_pandas(dataset_df)
    dataset = preprocess_dataset_character_based_smiles(dataset, tokenizer, has_target=has_target)

    return dataset
