import numpy as np
import pandas as pd
import pytest
from letf.rate_sensitive_financing import RateSensitiveSpread, replay_published_style


def test_rate_sensitive_piecewise_floor_cap():
    idx=pd.date_range("2020-01-01",periods=4)
    rates=pd.Series([-.01,0.,.06,.10],index=idx)
    spread=RateSensitiveSpread(.8,.001)
    np.testing.assert_allclose(spread.annual_spread(rates),[0.,.001,.049,.066144])
    with pytest.raises(ValueError,match="Nonfinite"):
        spread.annual_spread(rates*float("nan"))


def test_rate_sensitive_exact_return_and_extinction():
    idx=pd.date_range("2020-01-01",periods=4)
    returns=pd.Series([.01,-.4,.1,.1],index=idx)
    rates=pd.Series(.05,index=idx)
    model=RateSensitiveSpread(.8,.001)
    path=replay_published_style(returns,rates,leverage=3,annual_fee=.0095,spread=model)
    assert path.iloc[0]==pytest.approx(.03-.0095/252-2*(.05+.041)/360)
    assert path.iloc[1:].tolist()==[-1.,0.,0.]
    with pytest.raises(ValueError,match="aligned"):
        replay_published_style(returns,rates.iloc[1:],leverage=3,annual_fee=.0095,spread=model)
