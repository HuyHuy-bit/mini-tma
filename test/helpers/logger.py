import datetime
import os


class Logger:
    def __init__(self, level="debug"):
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
        self.filename = os.environ.get("GPU_TRACE", f"test/logs/log_{timestamp}.txt")
        self.level = level

    def debug(self, *messages):
        if self.level == "debug":
            self.info(*messages)

    def info(self, *messages):
        full_message = " ".join(str(message) for message in messages)
        with open(self.filename, "a") as log_file:
            log_file.write(full_message + "\n")


logger = Logger(level="debug")
