import torch
from torch.nn.utils.rnn import pad_sequence


def get_collate_functions(max_sequence_length_appearing_in_training_proccess):
    def collate_fn(batch, for_batchsize_tuning=False):
        collated_dict = {}

        model_inputs = []
        model_targets = []
        model_loss_targets = []

        for item in batch:
            model_inputs.append(item['model_input'])  # Collect model_input separately
            model_targets.append(item['model_target'])
            if 'model_loss_target' in item:
                model_loss_targets.append(item['model_loss_target'])

            for key in item:
                if (key != 'model_input') and (key != 'model_target'):
                    if key not in collated_dict:
                        collated_dict[key] = []  # Initialize list if key doesn't exist
                    collated_dict[key].append(item[key])  # Append other keys

        if for_batchsize_tuning:
            model_inputs.append(torch.ones(max_sequence_length_appearing_in_training_proccess))

        # Pad model_inputs
        padded_model_input = pad_sequence(
            model_inputs,
            batch_first=True,  # Shape: (batch_size, seq_len, feature_dim)
            padding_value=0
        )

        if for_batchsize_tuning:
            collated_dict['model_input'] = padded_model_input[
                                           :-1]  # remove added tensor, to simulate padding to longest sequence length => restores oringinal batch size
        else:
            collated_dict['model_input'] = padded_model_input

        collated_dict['model_target'] = torch.stack(
            model_targets
        )

        if 'model_loss_target' in collated_dict:
            collated_dict['model_loss_target'] = torch.stack(
                model_loss_targets
            )

        return collated_dict

    def collate_fn_for_batchsize_tuning(
            batch):  # wrap function call with parameter for_batchsize_tuning=True, so that i can pass reference of the function to the dataloader
        return collate_fn(batch, True)

    return collate_fn, collate_fn_for_batchsize_tuning


def submission_prediction_collate_fn(batch):
    return pad_sequence(
        [datapoint['model_input'] for datapoint in batch],
        batch_first=True,  # Shape: (batch_size, seq_len, feature_dim)
        padding_value=0
    )
