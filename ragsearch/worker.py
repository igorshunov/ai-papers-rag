import logging
import threading


class RefreshWorker:
    def __init__(self, callback, minutes):
        self.callback = callback
        self.interval = minutes * 60
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.callback()
            except Exception:
                logging.exception("Scheduled refresh failed")

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
