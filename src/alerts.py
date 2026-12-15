"""Tiered alert engine: who gets told, when, and how urgently.

Levels
  info      - logged only (e.g. fall suspected, waiting for the person to respond)
  checkin   - "Are you okay?" prompt sent to the person
  caregiver - local caregiver notified
  urgent    - caregiver and family member notified at once

Rules
  * Suspected fall: the person has `fall_cancel_s` seconds to press "I'm okay".
    No response -> urgent.
  * Activity well below normal: check-in first. No response within
    `checkin_timeout_min` -> caregiver.
  * One inactivity episode escalates to the caregiver once; the episode ends when
    activity is back to normal.
  * Same kind of alert is not repeated within `cooldown_min` (urgent is never held back).
"""
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta

LEVEL_ORDER = {"info": 0, "checkin": 1, "caregiver": 2, "urgent": 3}
RECIPIENTS = {
    "info": [],
    "checkin": ["person"],
    "caregiver": ["caregiver"],
    "urgent": ["caregiver", "family"],
}


@dataclass
class Alert:
    time: datetime
    level: str
    kind: str
    message: str
    recipients: list = field(default_factory=list)

    def as_dict(self):
        return {"time": self.time, "level": self.level, "kind": self.kind,
                "message": self.message, "recipients": ", ".join(self.recipients)}


class ConsoleNotifier:
    def send(self, alert):
        who = ", ".join(alert.recipients) or "log only"
        print(f"[{alert.time:%H:%M:%S}] {alert.level.upper():9s} -> {who}: {alert.message}")


class TelegramNotifier:
    """Sends alerts to a Telegram chat. Needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID set.

    A failed send is reported and never stops the alert engine.
    """

    def __init__(self, token=None, chat_id=None, min_level="checkin"):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        self.min_level = min_level

    @property
    def enabled(self):
        return bool(self.token and self.chat_id)

    def send(self, alert):
        if not self.enabled or LEVEL_ORDER[alert.level] < LEVEL_ORDER[self.min_level]:
            return
        try:
            import requests

            requests.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                data={"chat_id": self.chat_id,
                      "text": f"[{alert.level.upper()}] {alert.time:%H:%M} {alert.message}"},
                timeout=10,
            )
        except Exception as err:  # network problems must not break monitoring
            print(f"Telegram send failed: {err}")


class AlertEngine:
    def __init__(self, notifiers=None, fall_cancel_s=60, checkin_timeout_min=30, cooldown_min=60):
        self.notifiers = notifiers if notifiers is not None else [ConsoleNotifier()]
        self.fall_cancel = timedelta(seconds=fall_cancel_s)
        self.checkin_timeout = timedelta(minutes=checkin_timeout_min)
        self.cooldown = timedelta(minutes=cooldown_min)
        self.pending_fall = None
        self.pending_checkin = None
        self.inactivity_escalated = False
        self.last_sent = {}
        self.log = []

    # ---- events coming in ----
    def on_fall(self, time, probability):
        if self.pending_fall is not None:
            return
        self.pending_fall = time
        self._emit(Alert(time, "info", "fall",
                         f"Possible fall (model confidence {probability:.0%}). "
                         f"Waiting {int(self.fall_cancel.total_seconds())} s for 'I'm okay'."))

    def on_activity(self, time, assessment):
        level = assessment.get("level", "ok")
        reason = assessment.get("reason", "")
        if level == "ok":
            self.inactivity_escalated = False  # episode over
            return
        if self.inactivity_escalated:
            return  # caregiver already told about this episode
        if level == "checkin" and self.pending_checkin is None:
            if self._emit(Alert(time, "checkin", "inactivity", f"Are you okay? ({reason})")):
                self.pending_checkin = time
        elif level == "caregiver":
            if self._emit(Alert(time, "caregiver", "inactivity", f"Please check on them: {reason}")):
                self.inactivity_escalated = True
                self.pending_checkin = None

    def user_ok(self, time):
        if self.pending_fall is not None or self.pending_checkin is not None:
            self._emit(Alert(time, "info", "response", "Person responded 'I'm okay'. Alert cancelled."))
        self.pending_fall = None
        self.pending_checkin = None

    # ---- time passing ----
    def tick(self, time):
        if self.pending_fall is not None and time - self.pending_fall >= self.fall_cancel:
            self._emit(Alert(time, "urgent", "fall",
                             "Fall detected and no response. Contact them or send help now."))
            self.pending_fall = None
        if self.pending_checkin is not None and time - self.pending_checkin >= self.checkin_timeout:
            if self._emit(Alert(time, "caregiver", "inactivity",
                                "No response to check-in. Please check on them.")):
                self.inactivity_escalated = True
            self.pending_checkin = None

    # ---- output ----
    def _emit(self, alert):
        key = (alert.kind, alert.level)
        if alert.level not in ("info", "urgent"):
            last = self.last_sent.get(key)
            if last is not None and alert.time - last < self.cooldown:
                return False
            self.last_sent[key] = alert.time
        alert.recipients = RECIPIENTS[alert.level]
        self.log.append(alert)
        for n in self.notifiers:
            n.send(alert)
        return True
