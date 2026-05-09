import joblib
import torch


class CharacterBasedSmilesProteinBindingClassifierTokenizer:

    def __init__(self):
        self._vocabulary = {
            '[PAD]': 0,  # to reserve index for padding
            '[CLS]': 1
        }

        self._build_reverse_lookup_for_vocabulary()
        self._new_vocab_index = len(self._vocabulary)

    @property
    def vocabulary_size(self):
        return len(self._vocabulary)

    @property
    def cls_token_id(self):
        return self._vocabulary['[CLS]']

    @property
    def pad_token_id(self):
        return self._vocabulary['[PAD]']

    def _build_reverse_lookup_for_vocabulary(self):
        self._reverse_lookup = {
            index: word for word, index in self._vocabulary.items()
        }

    def __call__(self, smiles_string: str):
        id_tensor = torch.LongTensor([
            self._vocabulary['[CLS]'],
            *[self._vocabulary[smiles_character] for smiles_character in smiles_string if
              self._vocabulary.get(smiles_character) is not None]
        ])

        number_of_removed_tokens = len(smiles_string) - (id_tensor.shape[0] - 1)

        return id_tensor, number_of_removed_tokens


    def add_from_smiles_if_not_already_exists(self, smiles_string):
        for token in smiles_string:
            if self._vocabulary.get(token) is None:
                self._vocabulary[token] = self._new_vocab_index
                self._reverse_lookup[self._new_vocab_index] = token
                self._new_vocab_index += 1

    def get_text_tokens_from_token_ids(self, token_ids):
        output_text_list = []

        for token_id in token_ids:
            token = self._reverse_lookup[token_id.item()]
            output_text_list.append(token)

        return output_text_list

    @staticmethod
    def create_from_vocabulary(path):
        tokenizer = CharacterBasedSmilesProteinBindingClassifierTokenizer()
        tokenizer._vocabulary = joblib.load(path)
        tokenizer._build_reverse_lookup_for_vocabulary()
        return tokenizer

    def save(self, path):
        joblib.dump(self._vocabulary, path)

    def __repr__(self):
        return f"CharacterBasedSmilesProteinBindingClassifierTokenizer(vocabulary_size: {len(self._vocabulary)})"