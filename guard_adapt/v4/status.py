"""Read the compact Dev receipts without loading the model or opening a rollout."""
from .runtime import OUT,read,configure
import json


def main():
    guard=configure()
    cells=list((OUT/"streams").glob("*/*/seed-*/k*/cell.json"))
    streams=list((OUT/"streams").glob("*/*/seed-*/stream.json"))
    p=read(OUT/"progress.json")
    print(json.dumps(dict(sealed_hits=guard.sealed_hits,completed_streams=len(streams),completed_cells=len(cells),
                          progress=p,disk=read(OUT/"disk_samples.json") if (OUT/"disk_samples.json").exists() else None,
                          temp_samples=sum(1 for _ in (OUT/"streams").rglob("samples-*.pkl.gz")),
                          final=(OUT/"guardadapt_v4_dev_lock.json").is_file()),ensure_ascii=False))

if __name__=="__main__":
    main()
