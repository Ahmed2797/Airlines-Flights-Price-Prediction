import numpy as np
import pandas as pd

def preprocess(df:pd.DataFrame):

    # stops
    df["stops"] = df["stops"].map({"zero":0,"one":1,"two_or_more":2})

    # duration split
    df['duration_hours'] = df['duration'].astype(int)
    df['duration_minutes'] = ((df['duration']-df['duration_hours'])*60).round().astype(int)

    # class
    df["class"] = df["class"].map({"Economy":0,"Business":1})

    # route feature (NEW)
    # df["route"] = df["source_city"] + "_" + df["destination_city"]

    # urgency feature (NEW)
    # df["urgency"] = 1 / df["days_left"]

    # flight frequency
    df['flight'] = df['flight'].str.extract(r'([A-Za-z]+)')
    freq = df["flight"].value_counts(normalize=True)
    df["flight_freq"] = df["flight"].map(freq)

    # one hot
    cat_cols = [
        "destination_city",
        "source_city",
        "departure_time",
        "arrival_time",
        "airline",
        "route"
    ]

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # drop unused
    df.drop(columns=["flight","index","duration"], inplace=True)

    # log target
    df["price"] = np.log(df["price"])

    return df