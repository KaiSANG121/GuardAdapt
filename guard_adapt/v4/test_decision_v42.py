"""Regression coverage for the amended paired low-shift inference."""
from .decision_v42 import paired_vectors,test_pairs as summarize
from .runtime import configure


def test_low_shift_combines_discordances():
    configure()
    for healthy in (False,True):
        a=paired_vectors("sanity_light",healthy)
        b=paired_vectors("sanity_background",healthy)
        assert (summarize(a)["p_exact"],summarize(b)["p_exact"])==(.0625,.5)
        pooled=summarize(a+b)
        assert (pooled["n_pairs"],pooled["timely_positive"],pooled["v42_positive"])==(20,7,0)
        assert pooled["discordant"]==7 and pooled["p_exact"]==.015625
        assert summarize([(True,True),(False,False)])["p_exact"]==1.
