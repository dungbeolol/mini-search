"""Per-visitor workspaces. Each browser gets its own documents and settings (cookie `sid`), so one visitor
cannot see or delete another's files. State lives in process memory: run a single worker."""
import secrets
import threading
import time
from collections import OrderedDict

from .simple_engine import MiniSearchEngine

MAX_SESSIONS = 200
IDLE_TTL = 2 * 3600          # seconds


class Session:
    def __init__(self, sample_docs: dict):
        self.engine = MiniSearchEngine()
        self.engine.add_documents(dict(sample_docs))
        self.sensitive: set = set()      # names of documents never sent to a remote LLM
        self.retriever = None            # advanced engine, built lazily and only when a bonus feature is used
        self.lock = threading.RLock()
        self.touched = time.monotonic()


class SessionStore:
    def __init__(self, sample_docs: dict, max_sessions: int = MAX_SESSIONS, ttl: float = IDLE_TTL):
        self.sample_docs, self.max, self.ttl = sample_docs, max_sessions, ttl
        self._s: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._s)

    def __contains__(self, sid):
        return sid in self._s

    def get(self, sid):
        return self._s.get(sid)

    def acquire(self, sid):
        """Return (sid, session, created). Unknown or expired ids get a fresh workspace with the sample docs."""
        now = time.monotonic()
        with self._lock:
            for k in [k for k, v in self._s.items() if now - v.touched > self.ttl]:
                del self._s[k]
            s = self._s.get(sid) if sid else None
            created = s is None
            if created:
                sid, s = secrets.token_urlsafe(24), Session(self.sample_docs)
                self._s[sid] = s
                while len(self._s) > self.max:          # evict the least recently used
                    self._s.popitem(last=False)
            s.touched = now
            self._s.move_to_end(sid)
            return sid, s, created
