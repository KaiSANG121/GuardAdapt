"""End-of-episode feedback and admission for net-gain GuardAdapt."""
from guard_adapt.v3.monitor_v3 import OnlineACI


class FeedbackV42(OnlineACI):
    def finish(self, called, success, reason=None, *, confirmed_false_alarm=None):
        if confirmed_false_alarm is not None and (type(confirmed_false_alarm) is not bool or not called):
            raise ValueError("Explicit human feedback requires a call")
        if not success:
            self.alpha += .025
            bit = None
        else:
            verified = called and (reason == "moving_agreement" if confirmed_false_alarm is None else confirmed_false_alarm)
            bit = self.observe(alarmed=called, autonomous_success=not called,
                               human_confirmed_false_alarm=verified, rescued=called and not verified)
        self.alpha = max(.05, min(.35, self.alpha))
        return bit


def admit_v42(rec, human, streak, k):
    if not rec["called"]:
        return [],streak,"no_call"
    if not human:
        raise ValueError("A billed rescue must supply actions")
    released=rec["release_reason"]
    regular = not rec["late_fragment"] or released=="success"
    if regular and (released in ("recovered","success") or rec["ema_delta"]>=.03):
        return human,0,"accepted"
    rejected=streak+1
    rec["rejection_reason"]="late_fragment" if not regular else "no_progress"
    if k != 0 or rejected < 3:
        return [],rejected,"no_progress"
    trace=rec["rescue_ema"]
    low_t, low=trace[0]
    best_gain, start, stop = 0.,0,0
    for t, ema in trace[1:]:
        gain=ema-low
        if (gain,t-low_t) > (best_gain,stop-start):
            best_gain,start,stop=gain,low_t,t
        if ema<low:
            low_t,low=t,ema
    if best_gain<.02 or stop-start<10:
        return [],rejected,"no_progress"
    assert 0 <= start < stop <= len(human)
    rec.update(fallback_interval=[start,stop],fallback_gain=best_gain,prior_effective_updates=k)
    retained=[(human[i][0],human[i][1][:stop-i].copy()) for i in range(start,stop)]
    return retained,0,"cold_start_fallback"
