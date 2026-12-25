from src.data_preprocessing import BILL_COLS, PAMT_COLS, PAY_COLS, TARGET, clean, load_raw, split

def add_features(d):
    d = d.copy()
    d["n_late_months"] = (d[PAY_COLS] > 0).sum(axis=1)
    d["max_delay"]     = d[PAY_COLS].max(axis=1)
    d["utilization"]   = d["BILL_AMT1"] / d["LIMIT_BAL"]
    d["pay_ratio"]     = d[PAMT_COLS].sum(axis=1) / (d[BILL_COLS].clip(lower=0).sum(axis=1) + 1)
    d["avg_bill"]      = d[BILL_COLS].mean(axis=1)
    d["avg_pay_amt"]   = d[PAMT_COLS].mean(axis=1)
    return d


def prepare():
    """Data latih dan uji siap pakai: muat, bersihkan, bagi, tambah fitur."""
    train, test = split(clean(load_raw()))
    train, test = add_features(train), add_features(test)
    return (train.drop(columns=TARGET), test.drop(columns=TARGET),
            train[TARGET].values, test[TARGET].values)
