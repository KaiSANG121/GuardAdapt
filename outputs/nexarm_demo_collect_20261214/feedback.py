"""NexArm OOD client only. Filter complete follower replies before the vendor observation cache."""
from __future__ import annotations
import json
import struct
import time
from pathlib import Path
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus, build_frame
from lerobot.robots.nexarm_follower import NexArmFollower

VERSION = 'cmd96-20261214-r2'
QUERY = build_frame(255,96)
HEADER = b'\xff\xff\xff\x0e\x60'

class FeedbackFault(RuntimeError):
    pass

def parse_position(packet):
    if len(packet) != 18 or packet[:5] != HEADER:
        raise ValueError("missing or malformed CMD96 reply")
    if (~sum(packet[2:-1]) & 255) != packet[-1]:
        raise ValueError("full checksum failed")
    return struct.unpack('<6h',packet[5:17])

def near(a,b,arm,grip):
    return all(abs(x-y) <= (arm if j<5 else grip) for j,(x,y) in enumerate(zip(a,b,strict=True)))

class FeedbackBus(NexArmMotorsBus):
    def __init__(self,config,out,minimum,maximum):
        super().__init__(port=config.port,baudrate=config.baudrate)
        self.lo=tuple(map(int,minimum))
        self.hi=tuple(map(int,maximum))
        self.out=Path(out)
        self.log=(self.out/'feedback.jsonl').open('x',buffering=1)
        self.tripped=False
        self.last=None
        self.phase='setup'
        self.trial=None
        self.step=None
        self.recoveries=0
        self.raw=b''
        self.query_id=0

    def connect(self):
        super().connect()
        # CH341 opening can be followed by an ESP32 boot banner. Allow it to settle before CMD68.
        time.sleep(1.4)

    def set_torque(self, enable):
        super().set_torque(enable)
        if enable:
            # AT32F421 needs >65 ms after CMD 98 torque-enable before CMD 96 is clean;
            # querying at +20 ms stalls ~24 ms and returns corrupt J4=16385/J5=544/J6=8192.
            time.sleep(0.15)

    def event(self,kind,**fields):
        try:
            self.log.write(json.dumps(dict(ns=time.monotonic_ns(),event=kind,trial=self.trial,
                    phase=self.phase,step=self.step,query_id=self.query_id,**fields))+'\n')
        except OSError as e:
            self.tripped=True
            raise FeedbackFault('无法保存从臂反馈，停止下发') from e

    def fault(self,reason):
        self.tripped=True
        print('\n[反馈异常] 已停止下发，禁止自动回位。上次指令和扭矩状态仍可能有效。按现场急停流程处理，勿靠近或直接重启。',flush=True)
        self.event('stop',reason=reason)
        raise FeedbackFault(reason)

    def _send(self,frame,*args,**kw):
        if self.tripped:
            raise FeedbackFault('从臂反馈异常已锁存')
        if frame!=QUERY:
            self.event('tx',frame=frame.hex())
        try:
            return super()._send(frame,*args,**kw)
        except Exception as e:
            self.fault('串口通信异常 '+str(e))

    def _read_reply(self,timeout):
        # The follower is on its own serial port. Reject extra bytes, wrong IDs, wrong command
        # and short-only checksums. Never clamp payloads and never substitute previous values.
        ser=self._serial
        self.raw=ser.read(18)
        if ser.in_waiting:
            self.raw+=ser.read(min(256,ser.in_waiting))
        return None

    def sample(self,purpose):
        self.query_id+=1
        self.raw=b''
        start=time.monotonic_ns()
        self._send(QUERY)
        ms=(time.monotonic_ns()-start)/1e6
        q=None
        reason=''
        try:
            q=parse_position(self.raw)
            if not all(a<=x<=b for a,x,b in zip(self.lo,q,self.hi,strict=True)):
                reason='outside configured workspace'
            elif self.last is not None and not near(q,self.last,300,600):
                reason='discontinuous joint feedback'
        except ValueError as e:
            reason=str(e)
        self.event('rx',purpose=purpose,packet=self.raw.hex(),q=q,ms=round(ms,3),reason=reason)
        return None if reason else q

    def read_positions(self,retries=3,*,confirm=False):
        if self.tripped:
            raise FeedbackFault('从臂反馈异常已锁存')
        q=self.sample('read')
        if q is None:
            if self.last is None or self.recoveries:
                self.fault('初始或重复异常，无法确认连续位置')
            # No motion writes between samples. Validate two actual new positions against the
            # last good measurement as well as each other. A persistent jump is not a glitch.
            time.sleep(.006)
            a=self.sample('retry1')
            time.sleep(.006)
            b=self.sample('retry2')
            if (a is None or b is None or not near(a,self.last,60,120) or
                    not near(b,self.last,60,120) or not near(a,b,30,60)):
                self.fault('异常后两次独立复读未通过一致性检查')
            self.recoveries+=1
            q=b
            self.event('confirmed_fresh',q=q)
            print('[反馈] 一帧被拒，两次新读数一致，已保存原始回包。',flush=True)
        elif self.last is None or confirm:
            time.sleep(.006)
            b=self.sample('confirm')
            if b is None or not near(q,b,30,60):
                self.fault('双读不一致')
            q=b
        self.last=q
        return list(q)

    def before_first_action(self,expected):
        self.phase='pre_action'
        q=self.read_positions(confirm=True)
        if not near(q,expected,40,60):
            self.fault('倒计时前后姿态不一致，取消执行')
        self.phase='policy'

    def disconnect(self):
        try:
            super().disconnect()
        finally:
            self.log.close()

class FeedbackFollower(NexArmFollower):
    def __init__(self,config,out,minimum,maximum):
        super().__init__(config)
        self.bus=FeedbackBus(config,out,minimum,maximum)

    def configure(self):
        # Called after entering the bridge but before the driver's normal initial torque command.
        self.bus.phase='before_configure'
        self.bus.read_positions(confirm=True)
        super().configure()
        self.bus.phase='connected'
        self.bus.read_positions(confirm=True)

    def disconnect(self):
        if self.bus.tripped or not self.is_connected:
            # Do not write a guessed position, change torque or change modes on unknown feedback.
            # This is a communication stop, not a physical emergency stop.
            for cam in self.cameras.values():
                if cam.is_connected:
                    try: cam.disconnect()
                    except Exception: pass
            self.bus.disconnect()
            return
        self.bus.phase='disconnect'
        super().disconnect()
        if self.bus.tripped:
            raise FeedbackFault('退出时反馈异常，按现场流程处理')

