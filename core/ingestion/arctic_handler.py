import arcticdb as adb
import pandas as pd
import logging

class ArcticHandler:
    def __init__(self, uri="lmdb://./arctic_db"):
        self.ac = adb.preprocess(uri) if hasattr(adb, 'preprocess') else adb.Arctic(uri)
        self.library_name = "catalyst.tick_data"
        if self.library_name not in self.ac.list_libraries():
            self.ac.create_library(self.library_name)
        self.lib = self.ac.get_library(self.library_name)
        logging.info(f"ArcticDB initialized at {uri}")

    def write_tick(self, symbol: str, data: pd.DataFrame):
        """Write tick data to ArcticDB."""
        self.lib.append(symbol, data)

    def read_tick(self, symbol: str, start_time=None, end_time=None):
        """Read tick data from ArcticDB."""
        return self.lib.read(symbol, date_range=(start_time, end_time)).data
