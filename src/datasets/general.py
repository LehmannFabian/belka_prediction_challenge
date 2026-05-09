from enum import Enum


class ProteinName(Enum):
    BRD4 = 'BRD4'
    HSA = 'HSA'
    sEH = 'sEH'


class DatasetVersion(Enum):
    undersampled_lagacy = "undersampled_legacy"
    undersampled = "undersampled"
    undersampled_enhanced = "undersampled_enhanced"


class DatasetType(Enum):
    fingerprint = 1
    character_smiles = 2
    chem_bert = 3


dataset_has_separate_rows_for_each_protein_name_lookup = {
    DatasetVersion.undersampled_lagacy: True,
    DatasetVersion.undersampled: False
}
