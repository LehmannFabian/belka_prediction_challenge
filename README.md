# AI Competition - NeurIPS 2024 - Predict New Medicines with BELKA
**Kaggle Competition:** [NeurIPS 2024 - Predict New Medicines with BELKA](https://www.kaggle.com/competitions/leash-BELKA)
## Structure

- `notebooks` Jupyter Notebooks go in here, try to use notebooks only for analysis and prototyping, the real training should be done via scripts
- `scripts` Python/Bash/PowerShell scripts go in here, that can be downloading the dataset, transforming the data, training a model etc.
- `src` The source code (heart) of your project
    * `datasets`: Write your [`torch.utils.data.Dataset`](https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset) in here
    * `evaluation`: Write tasks used to evaluate your model(s) in this module
    * `models`: Custom model implementation go in here
    * `optimizers`: Custom optimizers are written in here
    * `schedulers`: Custom implementation of schedulers
    * `trainers`: Your model trainer(s) live here
    * `transforms`: If you need specific transformations you will create them in here
    * `utils`: Utility functions and modules

  
## Steps after cloning the repository

1. Request an AWS credentials file, by writing an email to roman.zberg@stud.hslu.ch, otherwise you will not have access to the preprocessed datasets with dvc.

2. ```bash
   cd <project-root> 
   ``` 
   
3. ```bash
    ./setup.sh
    ```
   **Note** You will be prompted for your ```AWS_KEY_ID``` and the ```AWS_SECRET_ACCESS_KE```, you find both of those values, in jour AWS credential file.
   
## Training

### Morgan Fingerprint seperate backbone models
```bash
./scripts/train-morgan-fingerprint-separate-backbone-models-model
```

### Character based smiles model (transformer)
```bash
./scripts/train-character-based-smiles-model
```

### ChemBERTa based model (transformer)
```bash
./scripts/train-pretrained-transformer
```

## Creating kaggle submission
```bash
./scripts/generate-submission --from-wandb
```

**Note** To be able to submit files directly from the command line, download a ```kaggle.json```, which can be done from the [settings page or your kaggle account](https://www.kaggle.com/settings) in the section "API". Put the file in the folder ```~/.config/kaggle```. After that you can execute the submit command provided by the submission generation script.



## Training on Google Colabs
Add the following Secrets to your Colabs account:

### Set Credentials
- ```AWS_KEY_ID``` your AWS key id
- ```AWS_SECRET_ACCESS_KE``` your AWS secret access key
- ```GIT_USER``` your gitlab username
- ```GIT_PASSWORD``` an [access token](https://gitlab.switch.ch/-/user_settings/personal_access_tokens) of your gitlab account (add required permissions to clone a repository).  
**Do not** use your **account password!!!**
- ```WANDB_KEY``` the apikey of your wandb account

### Setup environment on Colabs


1. Upload the jupiter notebook ```setup_colabs.ipynb``` (located in the project root) to Google Colabs
2. Execute code cell in the uploaded notebook, and accept any access requests to your credentials

After executing those steps, the project is configured and located under the path ```/content/code```.   

You can now use the scripts located in ```/content/code/scripts``` as usual. 








## Code and test conventions
- `black` for code style
- `isort` for import sorting
- `darglint` for docstring checking
- docstring style: `sphinx`
- `pytest` for running tests
- `nbclean` cleans up your Jupyter notebooks before committing
- main/master branch is protected and needs merge request with approval

