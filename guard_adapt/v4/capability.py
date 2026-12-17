"""Compute attainable early-channel scores from public variable support and frozen CDFs."""
from .runtime import OUT,read,write
from .monitor import cdf, MODELS


def support(cfg):
    result={}
    for m in MODELS:
        bounds=[]
        for t in range(25,151,5):
            if m!="M2" and t<cfg.get("window",25):
                bounds.append(0.)
                continue
            q=cfg["progress_q20"][min(t//5,len(cfg["progress_q20"])-1)]
            maxima={"flat":1.0,"velocity":cfg["v_ref"],"lag":max(0.,q)}
            sub={"M1":["flat"],"M2":["lag"],"M3":["flat","velocity"]}[m]
            inner=min(float(cdf(maxima[k],cfg[k])) for k in sub)
            bounds.append(float(cdf(inner,cfg[m]["early_peaks"])))
        result[m]=dict(tau=cfg[m]["tau"],early_ceiling=max(bounds),eligible_ticks=sum(x>cfg[m]["tau"] for x in bounds))
    return result

if __name__=="__main__":
    result=support(read(OUT/"b0_calibration.json"))
    print(result)
    write(OUT/"b0_capability.json",result)
