import dask.dataframe as dd
import numpy as np
import pathlib

folder_path = pathlib.Path(__file__).parent.resolve()
project_root_path = f'{folder_path}/../..'

class MajorityBaseline:

    def __init__(self):
        self._majority_probability = None
        self._threshold = 0.5

    def fit(self, df):
        ddf = dd.read_parquet(f'{project_root_path}/data/kaggle/leash-BELKA/train.parquet')
        value_counts = ddf['binds'].value_counts(normalize=True).compute()
        print(value_counts)
        self._majority_probability = value_counts[1]

    def predict(self, df):
        probabilities = self.predict_proba(df)

        return (probabilities > self._threshold).astype(int), probabilities

    def predict_proba(self, df):
        return np.tile(self._majority_probability, df.shape[0])

    def save(self, path):
        open(path, 'w').close()

    def load(self, path):
        self.fit()
