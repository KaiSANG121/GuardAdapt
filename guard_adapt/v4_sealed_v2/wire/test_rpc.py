"""Exercise actual transport serialization, including the shape-zero NumPy string on shared opens."""
import json
import socket
from unittest.mock import patch
from ..runtime import OUT,read
from ..registration import PROTOCOL
from ..seal import SealedV2Seal,LeakageError
from . import simulator


def test_wire_roles():
    from libero_probe.transport import send,receive
    p=read(PROTOCOL);gate=SealedV2Seal(p)
    role="evaluate"
    for paired,channel,row,ok in [(False,"episode",p["clean"][0],True),(True,"episode",p["clean"][0],False),
               (False,"renderer",p["clean"][0],False),(False,"episode",p["folds"][p["fold_order"][0]]["stream"][0],False)]:
        with _sockets() as (a,b):
            send(a,dict(command="open",row=json.dumps(row),paired=paired))
            packet=receive(b)
        try:
            gate.require(json.loads(str(packet["row"])),role,channel,bool(packet["paired"]))
        except LeakageError:
            assert not ok
        else:
            assert ok
    assert gate.sealed_hits==3


from contextlib import contextmanager
@contextmanager
def _sockets():
    left,right=socket.socketpair()
    with left,right,left.makefile("rwb") as a,right.makefile("rwb") as b:yield a,b
