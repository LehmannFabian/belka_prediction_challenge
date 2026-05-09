from abc import ABC
import pandas as pd
import numpy as np
from pandas import DataFrame


def bytes_to_array(byte_str):
    return np.frombuffer(byte_str, dtype=np.uint8)


class FingerprintPandasDataframeLoader(ABC):
    @staticmethod
    def from_parquet_file(file_path) -> DataFrame:
        df = pd.read_parquet(file_path, engine='pyarrow')
        df['molecule_fp'] = df['molecule_fp'].apply(
            lambda x: x.encode('utf-8') if isinstance(x, str) else x
        )
        df['molecule_fp'] = df['molecule_fp'].apply(bytes_to_array)

        return df
